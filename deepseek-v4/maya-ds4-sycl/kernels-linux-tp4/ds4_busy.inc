// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_busy.inc - the busy experts of a prompt chunk in one launch a role (DS4_BUSY1=1; included after ds4_xdn.inc)
// For this model on four cards: gate / up 768 (512) x 5120 as kIQ1_ST tiles, down 5120 x 768 (512) as IQ1_S.
// An entry is up to 64 (down: 128) sorted rows of one expert.  A thread owns 16 outputs: it unpacks each 32 weights of
// them once to FP16 and multiplies all the entry's rows by them; the sums stay in registers over the whole row (256 GRF).
namespace xb {
namespace es = sycl::ext::intel::esimd;
namespace xm = sycl::ext::intel::esimd::xmx;
constexpr int kTH = 16;
struct Codes { uint32_t v[4096]; };
inline const uint32_t* code_table(const sycl::queue& q) {   // entry j: 8 int8 values 8 t, t in {-1, 0, 1} (tern_table's order)
    static uint32_t host[4096];
    static const bool made = [] {
        for (int j = 0; j < 2048; ++j) {
            const uint32_t g = iq1s_grid_gpu[j]; uint32_t w[2] = {0, 0};
            for (int i = 0; i < 8; ++i) {
                const int nib = i < 4 ? 2 * i : 2 * (i - 4) + 1;
                w[i >> 2] |= (uint32_t) (uint8_t) (int8_t) (8 * ((int) ((g >> (4 * nib)) & 15u) - 1)) << (8 * (i & 3));
            }
            host[2 * j] = w[0]; host[2 * j + 1] = w[1];
        }
        return true;
    }();
    (void) made;
    return ds4_dev_table(host, q);
}
SYCL_ESIMD_FUNCTION inline void load_codes(const uint32_t* t, int id) {
    constexpr int SH = 4096 / kTH;
    for (int j = id * SH; j < (id + 1) * SH; j += 64) es::slm_block_store<uint32_t, 64>(j * 4, es::block_load<uint32_t, 64>(t + j));
    es::barrier();
}
// 32 weights of 16 outputs (q4: the four low index bytes, h1: the high bits, scale and sign; d8: d / 8) as two FP16 tiles
SYCL_ESIMD_FUNCTION inline void unpack(es::simd<uint32_t, 16> q4, es::simd<uint32_t, 16> h1, es::simd<float, 16> d8,
                                       es::simd_view<es::simd<sycl::half, 512>, es::region1d_t<sycl::half, 512, 1>> B) {
    es::simd<float, 16> scf = d8 * es::simd<float, 16>(((h1 >> 11) & 14u) + 1u);
    es::simd<sycl::half, 16> sch = scf;
    es::simd<short, 16> sg1 = 1 - es::simd<short, 16>((h1 >> 15) << 1);
    es::simd<sycl::half, 32> sc; es::simd<short, 32> sg;
    sc.template select<16, 2>(0) = sch; sc.template select<16, 2>(1) = sch;
    sg.template select<16, 2>(0) = sg1; sg.template select<16, 2>(1) = sg1;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        es::simd<uint32_t, 16> ix = (((q4 >> (8 * l)) & 255u) | (((h1 >> (3 * l)) & 7u) << 8)) << 3;
        es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32, 2>(ix);
        auto g16 = g.template bit_cast_view<uint16_t>();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            es::simd<uint16_t, 16> pr = g16.template select<16, 2>((p >> 1) * 32 + (p & 1));
            es::simd<short, 32> c = es::simd<short, 32>(pr.template bit_cast_view<int8_t>()) + sg;
            B.template select<32, 1>((l * 4 + p) * 32) = es::simd<sycl::half, 32>(c) * sc;
        }
    }
}
struct Surf { const sycl::half* p; unsigned w, h, pitch; int x0; };
inline Surf surf(const uint16_t* x, int cols, int rows) {   // (a 2D read's base is a multiple of 64 bytes)
    const uintptr_t a = (uintptr_t) x, b = a & ~(uintptr_t) 63;
    Surf f; f.p = (const sycl::half*) b; f.x0 = (int) ((a - b) / 2); f.pitch = (unsigned) cols * 2 - 1;
    f.w = (unsigned) cols * 2 - 1; f.h = (unsigned) rows - 1;
    return f;
}
using Acc = es::simd<float, 128>;
SYCL_ESIMD_FUNCTION inline Acc mad(Acc c, es::simd<sycl::half, 256> B, es::simd<sycl::half, 128> A) {
    return xm::dpas<8, 8, float, float, sycl::half, sycl::half>(c, B, A);
}
void gate_up(const BusyEnt* ents, int n_ent, const uint16_t* x, int rows, int D, int FF, size_t t0, size_t t1, float limit,
             uint16_t* h, dpct::queue_ptr s) {
    const uint32_t* tab = code_table(*s);
    const Surf f = surf(x, D, rows);
    const int NG = FF / 16 / kTH, rb = D / 256 * 50, NT = D / 1024;
    s->parallel_for(sycl::nd_range<1>((size_t) n_ent * NG * kTH, kTH),
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<16384>();
        const int gi = (int) it.get_group(0), id = (int) it.get_local_id(0), tl = (gi % NG) * kTH + id;
        load_codes(tab, id);
        es::simd<uint32_t, 4> ev = es::block_load<uint32_t, 4>((const uint32_t*) (ents + gi / NG), es::properties{es::alignment<4>});
        const uint8_t* blob = (const uint8_t*) (((unsigned long long) (uint32_t) ev[1] << 32) | (uint32_t) ev[0]);
        const int row = (int) (uint32_t) ev[2], np = (int) (uint32_t) ev[3];
        const uint8_t* wr[2] = {blob + t0 + (size_t) (tl * 16) * rb, blob + t1 + (size_t) (tl * 16) * rb};
        Acc acc[2][8];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int m = 0; m < 8; ++m) acc[r][m] = 0.f;
        for (int ct = 0; ct < NT; ++ct) {
            es::simd<uint32_t, 32> dw[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) dw[r] = xg::rows16<2>(wr[r] + ct * 200 + 192, rb);
            for (int b = 0; b < 4; ++b) {
                es::simd<uint32_t, 128> qs[2]; es::simd<uint32_t, 64> qh[2]; es::simd<float, 16> d8[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    qs[r] = xg::rows16<8>(wr[r] + ct * 200 + b * 32, rb);
                    qh[r] = xg::rows16<4>(wr[r] + ct * 200 + 128 + b * 16, rb);
                    es::simd<uint16_t, 16> d16 = (dw[r].template select<16, 1>((b >> 1) * 16) >> (16 * (b & 1))) & 0xffffu;
                    es::simd<sycl::half, 16> dhf = d16.template bit_cast_view<sycl::half>();
                    d8[r] = es::simd<float, 16>(dhf) * 0.125f;
                }
                for (int k = 0; k < 8; ++k) {
                    es::simd<sycl::half, 512> B[2];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        es::simd<uint32_t, 16> q4 = qs[r].template select<16, 1>(k * 16);
                        es::simd<uint32_t, 16> h1 = (qh[r].template select<16, 1>((k >> 1) * 16) >> (16 * (k & 1))) & 0xffffu;
                        unpack(q4, h1, d8[r], B[r].template select<512, 1>(0));
                    }
                    const int kx = ((ct * 4 + b) * 8 + k) * 32;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (8 * m < np) {
                            es::simd<sycl::half, 256> A = es::load_2d<sycl::half, 16, 8, 2>(f.p, f.w, f.h, f.pitch, f.x0 + kx, row + 8 * m);
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                acc[r][m] = mad(acc[r][m], B[r].template select<256, 1>(0), A.template select<128, 1>(0));
                                acc[r][m] = mad(acc[r][m], B[r].template select<256, 1>(256), A.template select<128, 1>(128));
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (8 * m < np) {
                es::simd<float, 128> g = acc[0][m], u = acc[1][m];
                if (limit > 0.f) {
                    g = es::min<float>(g, limit);
                    u = es::min<float>(es::max<float>(u, -limit), limit);
                }
                es::simd<sycl::half, 128> o = g / (1.f + es::exp(-g)) * u;
                for (int i = 0; i < 8 && 8 * m + i < np; ++i)
                    es::block_store<sycl::half, 16>((sycl::half*) h + (size_t) (row + 8 * m + i) * FF + tl * 16, o.template select<16, 1>(i * 16),
                                                    es::properties{es::alignment<4>});
            }
        }
    });
}
template <int NB, int T, int M>
void down2(const BusyEnt* ents, int n_ent, const uint16_t* hx, int rows, size_t t2, float* y, dpct::queue_ptr s) {
    constexpr int D = 5120, FF = NB * 256, BU = 25, RU = NB * BU, NG = D / 16 / T / kTH;
    static_assert(NG * T * kTH * 16 == D);
    const uint32_t* tab = code_table(*s);
    const Surf f = surf(hx, FF, rows);
    s->parallel_for(sycl::nd_range<1>((size_t) n_ent * NG * kTH, kTH),
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<16384>();
        const int gi = (int) it.get_group(0), id = (int) it.get_local_id(0), tl = ((gi % NG) * kTH + id) * T;
        load_codes(tab, id);
        es::simd<uint32_t, 4> ev = es::block_load<uint32_t, 4>((const uint32_t*) (ents + gi / NG), es::properties{es::alignment<4>});
        const uint8_t* blob = (const uint8_t*) (((unsigned long long) (uint32_t) ev[1] << 32) | (uint32_t) ev[0]);
        const int row = (int) (uint32_t) ev[2], np = (int) (uint32_t) ev[3];
        Acc acc[T * M];
#pragma unroll
        for (int m = 0; m < T * M; ++m) acc[m] = 0.f;
        for (int b = 0; b < NB; ++b) {
            es::simd<uint16_t, 16 * 26> w[T];   // [word of the block][16 outputs]
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uintptr_t a = (uintptr_t) (blob + t2 + (size_t) ((tl + t) * 16 + r) * RU * 2 + b * BU * 2);
                    es::simd<uint32_t, 16> v; const uint32_t* wp = (const uint32_t*) (a & ~(uintptr_t) 3);   // (13 words: never past the row's last one)
                    v.template select<8, 1>(5) = es::block_load<uint32_t, 8>(wp + 5, es::properties{es::alignment<4>});
                    v.template select<8, 1>(0) = es::block_load<uint32_t, 8>(wp, es::properties{es::alignment<4>});
                    es::simd<uint16_t, 32> u = v.template bit_cast_view<uint16_t>();
                    if (a & 2) { es::simd<uint16_t, 25> z = u.template select<25, 1>(1); w[t].template select<25, 16>(r) = z; }
                    else w[t].template select<25, 16>(r) = u.template select<25, 1>(0);
                }
            for (int k = 0; k < 8; ++k) {
                es::simd<sycl::half, 256> A[M];
#pragma unroll
                for (int m = 0; m < M; ++m)
                    if (8 * m < np) A[m] = es::load_2d<sycl::half, 16, 8, 2>(f.p, f.w, f.h, f.pitch, f.x0 + (b * 8 + k) * 32, row + 8 * m);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    es::simd<uint16_t, 16> d16 = w[t].template select<16, 1>(0);
                    es::simd<sycl::half, 16> dhf = d16.template bit_cast_view<sycl::half>();
                    es::simd<float, 16> d8 = es::simd<float, 16>(dhf) * 0.125f;
                    es::simd<uint32_t, 16> lo = w[t].template select<16, 1>((1 + 2 * k) * 16), hi = w[t].template select<16, 1>((2 + 2 * k) * 16),
                                           h1 = w[t].template select<16, 1>((17 + k) * 16);
                    es::simd<sycl::half, 512> B;
                    unpack(lo | (hi << 16), h1, d8, B.template select<512, 1>(0));
#pragma unroll
                    for (int m = 0; m < M; ++m)
                        if (8 * m < np) {
                            acc[t * M + m] = mad(acc[t * M + m], B.template select<256, 1>(0), A[m].template select<128, 1>(0));
                            acc[t * M + m] = mad(acc[t * M + m], B.template select<256, 1>(256), A[m].template select<128, 1>(128));
                        }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int m = 0; m < M; ++m)
                for (int i = 0; i < 8 && 8 * m + i < np; ++i)
                    es::block_store<float, 16>(y + (size_t) (row + 8 * m + i) * D + (tl + t) * 16, acc[t * M + m].template select<16, 1>(i * 16));
    });
}
// the entries on the card: a ring of slots in host memory, copied over in order (the host waits for the routing at every
// layer, so far fewer than a ring's launches are ever behind)
const BusyEnt* put_ents(const std::vector<BusyEnt>& v, dpct::queue_ptr s) {
    constexpr int kSlots = 64, kCap = 4096;
    struct Ring { BusyEnt *h = nullptr, *d = nullptr; int at = 0; };
    static std::mutex mu; static std::map<const void*, Ring> all;
    std::lock_guard<std::mutex> lk(mu);
    Ring& r = all[(const void*) s];
    if (r.h == nullptr) {
        r.h = sycl::malloc_host<BusyEnt>(kSlots * kCap, *s);
        r.d = sycl::aligned_alloc_device<BusyEnt>(64, kCap * 4, *s);
        if (r.h == nullptr || r.d == nullptr) { std::fprintf(stderr, "ds4: DS4_BUSY1: out of memory%c", 10); std::exit(1); }
    }
    if (v.empty() || v.size() > (size_t) kCap) return nullptr;
    BusyEnt* h = r.h + (size_t) (r.at % kSlots) * kCap; BusyEnt* d = r.d + (size_t) (r.at % 4) * kCap;   // (in order: 4 are plenty)
    ++r.at;
    std::memcpy(h, v.data(), v.size() * sizeof(BusyEnt));
    s->memcpy(d, h, v.size() * sizeof(BusyEnt));
    return d;
}
}  // namespace xb

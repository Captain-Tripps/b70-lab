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
// (own53) entry s * 2048 + j: the eight 8 t + (s ? -1 : 1) of code j, FP16
inline int tab16() { static const int v = [] { const char* e = std::getenv("DS4_BUSY_TAB"); return e != nullptr ? std::atoi(e) : 0; }(); return v; }
inline const uint32_t* half_table(const sycl::queue& q) {
    static uint32_t host[4096 * 4];
    static const bool made = [] {
        for (int sg = 0; sg < 2; ++sg) for (int j = 0; j < 2048; ++j) for (int i = 0; i < 8; i += 2) {
            uint32_t w = 0;
            for (int o = 0; o < 2; ++o) {
                const int c = i + o, nib = c < 4 ? 2 * c : 2 * (c - 4) + 1;
                const sycl::half v = (sycl::half) (float) (8 * ((int) ((iq1s_grid_gpu[j] >> (4 * nib)) & 15u) - 1) + (sg ? -1 : 1));
                w |= (uint32_t) sycl::bit_cast<uint16_t>(v) << (16 * o);
            }
            host[(sg * 2048 + j) * 4 + i / 2] = w;
        }
        return true;
    }();
    (void) made;
    return ds4_dev_table(host, q);
}
SYCL_ESIMD_FUNCTION inline void load_half(const uint32_t* t, int id) {
    constexpr int SH = 16384 / kTH;
    for (int j = id * SH; j < (id + 1) * SH; j += 64) es::slm_block_store<uint32_t, 64>(j * 4, es::block_load<uint32_t, 64>(t + j));
    es::barrier();
}
SYCL_ESIMD_FUNCTION inline void unpack16(es::simd<uint32_t, 16> q4, es::simd<uint32_t, 16> h1, es::simd<float, 16> d8,
                                         es::simd_view<es::simd<sycl::half, 512>, es::region1d_t<sycl::half, 512, 1>> B) {
    es::simd<float, 16> scf = d8 * es::simd<float, 16>(((h1 >> 11) & 14u) + 1u);
    es::simd<sycl::half, 16> sch = scf;
    es::simd<sycl::half, 32> sc;
    sc.template select<16, 2>(0) = sch; sc.template select<16, 2>(1) = sch;
    const es::simd<uint32_t, 16> sg = (h1 >> 15) << 15;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        es::simd<uint32_t, 16> ix = (((q4 >> (8 * l)) & 255u) << 4) | (((h1 >> (3 * l)) & 7u) << 12) | sg;
        es::simd<uint32_t, 64> g = es::slm_gather<uint32_t, 64, 4>(ix);
        auto gh = g.template bit_cast_view<sycl::half>();
#pragma unroll
        for (int p = 0; p < 4; ++p) B.template select<32, 1>((l * 4 + p) * 32) = gh.template select<32, 1>(p * 32) * sc;
    }
}
// (own54) entry j: the eight 8 t of code j, FP16; and the rows of a block, one read a team
inline const uint32_t* eight_table(const sycl::queue& q) {
    static uint32_t host[2048 * 4];
    static const bool made = [] {
        for (int j = 0; j < 2048; ++j) for (int i = 0; i < 8; i += 2) {
            uint32_t w = 0;
            for (int o = 0; o < 2; ++o) {
                const int c = i + o, nib = c < 4 ? 2 * c : 2 * (c - 4) + 1;
                w |= (uint32_t) sycl::bit_cast<uint16_t>((sycl::half) (float) (8 * ((int) ((iq1s_grid_gpu[j] >> (4 * nib)) & 15u) - 1))) << (16 * o);
            }
            host[j * 4 + i / 2] = w;
        }
        return true;
    }();
    (void) made;
    return ds4_dev_table(host, q);
}
constexpr int oRows = 32768;
template <int TM> SYCL_ESIMD_FUNCTION inline void load_eight(const uint32_t* t, int id) {
    for (int j = id * 64; j < 8192; j += 64 * TM) es::slm_block_store<uint32_t, 64>(j * 4, es::block_load<uint32_t, 64>(t + j));
    es::barrier();
}
SYCL_ESIMD_FUNCTION inline void unpack8(es::simd<uint32_t, 16> q4, es::simd<uint32_t, 16> h1, es::simd<float, 16> d8,
                                        es::simd_view<es::simd<sycl::half, 512>, es::region1d_t<sycl::half, 512, 1>> B) {
    es::simd<float, 16> scf = d8 * es::simd<float, 16>(((h1 >> 11) & 14u) + 1u);
    es::simd<sycl::half, 16> sch = scf;
    es::simd<uint16_t, 16> sg = (h1 >> 15) << 15, nb = sch.template bit_cast_view<uint16_t>();
    nb ^= sg;
    es::simd<sycl::half, 16> nsh = nb.template bit_cast_view<sycl::half>();
    es::simd<sycl::half, 32> sc, ns;
    sc.template select<16, 2>(0) = sch; sc.template select<16, 2>(1) = sch;
    ns.template select<16, 2>(0) = nsh; ns.template select<16, 2>(1) = nsh;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        es::simd<uint32_t, 16> ix = (((q4 >> (8 * l)) & 255u) << 4) | (((h1 >> (3 * l)) & 7u) << 12);
        es::simd<uint32_t, 64> g = es::slm_gather<uint32_t, 64, 4>(ix);
        auto gh = g.template bit_cast_view<sycl::half>();
#pragma unroll
        for (int p = 0; p < 4; ++p) B.template select<32, 1>((l * 4 + p) * 32) = gh.template select<32, 1>(p * 32) * sc + ns;
    }
}
// (own43) IQ2_XXS: the grid (256 x 8 bytes) at 0, the signs (128 x 8 bytes) at 2048
SYCL_ESIMD_FUNCTION inline void load_xxs(const uint32_t* grid, const uint32_t* sign, int id) {
    if (id < 8) es::slm_block_store<uint32_t, 64>(id * 256, es::block_load<uint32_t, 64>(grid + id * 64));
    else if (id < 12) es::slm_block_store<uint32_t, 64>(2048 + (id - 8) * 256, es::block_load<uint32_t, 64>(sign + (id - 8) * 64));
    es::barrier();
}
// 32 weights of 16 outputs (q4: the four grid indices, sg: 4 x 7 sign bits and the scale) as two FP16 tiles
SYCL_ESIMD_FUNCTION inline void unpack_xxs(es::simd<uint32_t, 16> q4, es::simd<uint32_t, 16> sg, es::simd<float, 16> d8,
                                           es::simd_view<es::simd<sycl::half, 512>, es::region1d_t<sycl::half, 512, 1>> B) {
    es::simd<float, 16> scf = d8 * es::simd<float, 16>(((sg >> 28) << 1) + 1u);
    es::simd<sycl::half, 16> sch = scf;
    es::simd<sycl::half, 32> sc;
    sc.template select<16, 2>(0) = sch; sc.template select<16, 2>(1) = sch;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        es::simd<uint32_t, 16> gx = ((q4 >> (8 * l)) & 255u) << 3, sx = (((sg >> (7 * l)) & 127u) << 3) + 2048u;
        es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32, 2>(gx), m = es::slm_gather<uint32_t, 32, 2>(sx);
        auto g16 = g.template bit_cast_view<uint16_t>(); auto m16 = m.template bit_cast_view<uint16_t>();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            es::simd<uint16_t, 16> pr = g16.template select<16, 2>((p >> 1) * 32 + (p & 1)), mr = m16.template select<16, 2>((p >> 1) * 32 + (p & 1));
            es::simd<short, 32> v = pr.template bit_cast_view<int8_t>(), n = mr.template bit_cast_view<int8_t>();   // (n: -1 where negative)
            es::simd<short, 32> c = (v ^ n) - n;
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
// a block's rows (KN tiles of 32 columns from column x) for np rows into SLM: the team's threads a tile each, in turn
template <int TM> SYCL_ESIMD_FUNCTION inline void share_rows(const Surf& f, int x, int row, int np, int KN, int id) {
    es::barrier();   // (everybody done with the last block's)
    const int nm = (np + 7) / 8;
    for (int j = id; j < KN * nm; j += TM) {
        const int m = j / KN, k = j % KN;
        es::simd<sycl::half, 256> A = es::load_2d<sycl::half, 16, 8, 2>(f.p, f.w, f.h, f.pitch, f.x0 + x + k * 32, row + 8 * m);
        auto u = A.template bit_cast_view<uint32_t>(); const int at = oRows + (m * 8 + k) * 512;
        es::slm_block_store<uint32_t, 64>(at, u.template select<64, 1>(0)); es::slm_block_store<uint32_t, 64>(at + 256, u.template select<64, 1>(64));
    }
    es::barrier();
}
SYCL_ESIMD_FUNCTION inline es::simd<sycl::half, 256> shared_row(int m, int k) {
    es::simd<sycl::half, 256> A; auto u = A.template bit_cast_view<uint32_t>(); const int at = oRows + (m * 8 + k) * 512;
    u.template select<64, 1>(0) = es::slm_block_load<uint32_t, 64>(at); u.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(at + 256);
    return A;
}
SYCL_ESIMD_FUNCTION inline Acc mad(Acc c, es::simd<sycl::half, 256> B, es::simd<sycl::half, 128> A) {
    return xm::dpas<8, 8, float, float, sycl::half, sycl::half>(c, B, A);
}
template <int H>
void gate_up_t(const BusyEnt* ents, int n_ent, const uint16_t* x, int rows, int D, int FF, size_t t0, size_t t1, float limit,
             uint16_t* h, dpct::queue_ptr s) {
    const uint32_t* tab = H == 2 ? eight_table(*s) : H ? half_table(*s) : code_table(*s); constexpr int TM = H == 2 ? 12 : kTH;
    const Surf f = surf(x, D, rows);
    const int NW = FF / 16, rb = D / 256 * 50, NT = D / 1024, all = n_ent * NW;   // (own42)
    s->parallel_for(sycl::nd_range<1>((size_t) (all + TM - 1) / TM * TM, TM),
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<H ? 65536 : 16384>();
        const int id = (int) it.get_local_id(0), gl = (int) it.get_global_id(0), en = gl / NW, tl = gl % NW;
        if constexpr (H == 2) load_eight<TM>(tab, id); else if constexpr (H) load_half(tab, id); else load_codes(tab, id);
        if (gl >= all) return;
        es::simd<uint32_t, 4> ev = es::block_load<uint32_t, 4>((const uint32_t*) (ents + en), es::properties{es::alignment<4>});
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
                if constexpr (H == 2) share_rows<TM>(f, (ct * 4 + b) * 256, row, np, 8, id);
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
                        if constexpr (H == 2) unpack8(q4, h1, d8[r], B[r].template select<512, 1>(0)); else if constexpr (H) unpack16(q4, h1, d8[r], B[r].template select<512, 1>(0)); else unpack(q4, h1, d8[r], B[r].template select<512, 1>(0));
                    }
                    const int kx = ((ct * 4 + b) * 8 + k) * 32;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (8 * m < np) {
                            es::simd<sycl::half, 256> A;
                            if constexpr (H == 2) A = shared_row(m, k); else A = es::load_2d<sycl::half, 16, 8, 2>(f.p, f.w, f.h, f.pitch, f.x0 + kx, row + 8 * m);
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
void gate_up(const BusyEnt* ents, int n_ent, const uint16_t* x, int rows, int D, int FF, size_t t0, size_t t1, float limit, uint16_t* h, dpct::queue_ptr s) {
    if (tab16() >= 2 && FF / 16 % 12 == 0) gate_up_t<2>(ents, n_ent, x, rows, D, FF, t0, t1, limit, h, s);   // (a team: one expert)
    else if (tab16()) gate_up_t<1>(ents, n_ent, x, rows, D, FF, t0, t1, limit, h, s); else gate_up_t<0>(ents, n_ent, x, rows, D, FF, t0, t1, limit, h, s);
}
template <int NB, int T, int M, bool TL, bool X2, int H>   // (own42: TL a quarter block after the NB)
void down2_t(const BusyEnt* ents, int n_ent, const uint16_t* hx, int rows, size_t t2, float* y, dpct::queue_ptr s) {
    constexpr int D = 5120, FF = NB * 256 + (TL ? 64 : 0), BU = X2 ? 33 : 25, RU = NB * BU + (TL ? (X2 ? 9 : 7) : 0), NG = D / 16 / T / kTH;
    static_assert(NG * T * kTH * 16 == D);
    const uint32_t* tab = X2 ? nullptr : H == 2 ? eight_table(*s) : H ? half_table(*s) : code_table(*s);
    const uint32_t* grid = X2 ? (const uint32_t*) ds4_dev_table(iq2xxs_grid, *s) : nullptr;
    const uint32_t* sign = X2 ? xd::sign_table(*s) : nullptr;
    const Surf f = surf(hx, FF, rows);
    s->parallel_for(sycl::nd_range<1>((size_t) n_ent * NG * kTH, kTH),
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<H ? 65536 : 16384>();
        const int gi = (int) it.get_group(0), id = (int) it.get_local_id(0), tl = ((gi % NG) * kTH + id) * T;
        if constexpr (X2) load_xxs(grid, sign, id); else if constexpr (H == 2) load_eight<kTH>(tab, id); else if constexpr (H) load_half(tab, id); else load_codes(tab, id);
        es::simd<uint32_t, 4> ev = es::block_load<uint32_t, 4>((const uint32_t*) (ents + gi / NG), es::properties{es::alignment<4>});
        const uint8_t* blob = (const uint8_t*) (((unsigned long long) (uint32_t) ev[1] << 32) | (uint32_t) ev[0]);
        const int row = (int) (uint32_t) ev[2], np = (int) (uint32_t) ev[3];
        Acc acc[T * M];
#pragma unroll
        for (int m = 0; m < T * M; ++m) acc[m] = 0.f;
        for (int b = 0; b < NB + (TL ? 1 : 0); ++b) {
            const bool tb = TL && b == NB; const int H1 = tb ? 5 : 17;
            es::simd<uint16_t, 16 * 34> w[T];   // [word of the block][16 outputs]
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if constexpr (X2) {
                        const uintptr_t a = (uintptr_t) (blob + t2 + (size_t) ((tl + t) * 16 + r) * RU * 2 + b * BU * 2);
                        const uint32_t* wp = (const uint32_t*) (a & ~(uintptr_t) 3); es::simd<uint32_t, 18> v = 0u;   // (17 words: the last row's last block is 2 mod 4)
                        if (tb) { v.template select<4, 1>(0) = es::block_load<uint32_t, 4>(wp, es::properties{es::alignment<4>}); v.template select<1, 1>(4) = es::block_load<uint32_t, 1>(wp + 4, es::properties{es::alignment<4>}); }
                        else { v.template select<16, 1>(0) = es::block_load<uint32_t, 16>(wp, es::properties{es::alignment<4>}); v.template select<1, 1>(16) = es::block_load<uint32_t, 1>(wp + 16, es::properties{es::alignment<4>}); }
                        es::simd<uint16_t, 36> u = v.template bit_cast_view<uint16_t>();
                        if (a & 2) { es::simd<uint16_t, 33> z = u.template select<33, 1>(1); w[t].template select<33, 16>(r) = z; }
                        else w[t].template select<33, 16>(r) = u.template select<33, 1>(0);
                    } else {
                    const uintptr_t a = (uintptr_t) (blob + t2 + (size_t) ((tl + t) * 16 + r) * RU * 2 + b * BU * 2);
                    es::simd<uint32_t, 16> v; const uint32_t* wp = (const uint32_t*) (a & ~(uintptr_t) 3);   // (13 words: never past the row's last one)
                    if (tb) v.template select<4, 1>(0) = es::block_load<uint32_t, 4>(wp, es::properties{es::alignment<4>});   // (never past the last row: 114 x 5120 - 14 is 2 mod 4)
                    else {
                    v.template select<8, 1>(5) = es::block_load<uint32_t, 8>(wp + 5, es::properties{es::alignment<4>});
                    v.template select<8, 1>(0) = es::block_load<uint32_t, 8>(wp, es::properties{es::alignment<4>});
                    }
                    es::simd<uint16_t, 32> u = v.template bit_cast_view<uint16_t>();
                    if (a & 2) { es::simd<uint16_t, 25> z = u.template select<25, 1>(1); w[t].template select<25, 16>(r) = z; }
                    else w[t].template select<25, 16>(r) = u.template select<25, 1>(0);
                    }
                }
            if constexpr (H == 2) share_rows<kTH>(f, b * 256, row, np, tb ? 2 : 8, id);
            for (int k = 0; k < (tb ? 2 : 8); ++k) {
                es::simd<sycl::half, 256> A[M];
#pragma unroll
                for (int m = 0; m < M; ++m)
                    if (8 * m < np) { if constexpr (H == 2) A[m] = shared_row(m, k); else A[m] = es::load_2d<sycl::half, 16, 8, 2>(f.p, f.w, f.h, f.pitch, f.x0 + (b * 8 + k) * 32, row + 8 * m); }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    es::simd<uint16_t, 16> d16 = w[t].template select<16, 1>(0);
                    es::simd<sycl::half, 16> dhf = d16.template bit_cast_view<sycl::half>();
                    es::simd<float, 16> d8 = es::simd<float, 16>(dhf) * 0.125f;
                    es::simd<sycl::half, 512> B;
                    if constexpr (X2) {
                        es::simd<uint32_t, 16> i0 = w[t].template select<16, 1>((1 + 4 * k) * 16), i1 = w[t].template select<16, 1>((2 + 4 * k) * 16),
                                               s0 = w[t].template select<16, 1>((3 + 4 * k) * 16), s1 = w[t].template select<16, 1>((4 + 4 * k) * 16);
                        unpack_xxs(i0 | (i1 << 16), s0 | (s1 << 16), d8, B.template select<512, 1>(0));
                    } else {
                    es::simd<uint32_t, 16> lo = w[t].template select<16, 1>((1 + 2 * k) * 16), hi = w[t].template select<16, 1>((2 + 2 * k) * 16),
                                           h1 = w[t].template select<16, 1>((H1 + k) * 16);
                    if constexpr (H == 2) unpack8(lo | (hi << 16), h1, d8, B.template select<512, 1>(0)); else if constexpr (H) unpack16(lo | (hi << 16), h1, d8, B.template select<512, 1>(0)); else unpack(lo | (hi << 16), h1, d8, B.template select<512, 1>(0));
                    }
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
template <int NB, int T, int M, bool TL = false, bool X2 = false>
void down2(const BusyEnt* ents, int n_ent, const uint16_t* hx, int rows, size_t t2, float* y, dpct::queue_ptr s) {
    if constexpr (M == 8) if (tab16() == 2) { down2_t<NB, T, M, TL, X2, 2>(ents, n_ent, hx, rows, t2, y, s); return; }
    if constexpr (!X2) if (tab16()) { down2_t<NB, T, M, TL, X2, 1>(ents, n_ent, hx, rows, t2, y, s); return; }
    down2_t<NB, T, M, TL, X2, 0>(ents, n_ent, hx, rows, t2, y, s);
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

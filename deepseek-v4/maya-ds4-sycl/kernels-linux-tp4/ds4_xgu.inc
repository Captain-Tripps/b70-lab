// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_xgu.inc - the token / window gate and up of IQ1_S experts on the matrix units (DS4_XGU=1; included by ds4_iq.dp.cpp)
// The codebook gives 2-bit ternary weights: one dpas takes 16 rows x 32 weights x NE tokens.  A weight's code is 8 t +- 1
// with t in {-1, 0, 1}, so a sub-block's sum = 8 dot(t, x) +- sum(x).  The stored rows are kIQ1_ST's as they lie (tiles of
// 4 blocks: qs [32] u32, qh [32] u16, d [4] F16), 16 rows at once by transposed 2D block loads.
namespace xg {
namespace es = sycl::ext::intel::esimd;
namespace xm = sycl::ext::intel::esimd::xmx;
struct Tern { uint32_t v[2048]; };
inline const uint32_t* tern_table(const sycl::queue& q) {   // entry j: the 8 weights of iq1s_grid_gpu[j], 2 bits each
    static uint32_t host[2048];
    static const bool made = [] {
        for (int j = 0; j < 2048; ++j) {
            const uint32_t g = iq1s_grid_gpu[j]; uint32_t y = 0;
            for (int i = 0; i < 8; ++i) {
                const int nib = i < 4 ? 2 * i : 2 * (i - 4) + 1;
                y |= (uint32_t) (((int) ((g >> (4 * nib)) & 15u) - 1) & 3) << (2 * i);
            }
            host[j] = y;
        }
        return true;
    }();
    (void) made;
    return ds4_dev_table(host, q);
}
template <int W>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, W * 16> rows16(const uint8_t* p, int rb) {   // [W columns][16 rows] of u32
    // (2D reads need a pitch of whole 16 bytes; a row is 1000: the even rows and the odd rows, 2000 apart)
    es::simd<uint32_t, W * 16> o;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uintptr_t a = (uintptr_t) (p + r * rb), b = a & ~(uintptr_t) 63;
        es::simd<uint32_t, W * 8> v = es::load_2d<uint32_t, W, 8, 1, true, false>((const uint32_t*) b, 2 * rb - 1, 7, 2 * rb - 1, (int) ((a - b) >> 2), 0);
#pragma unroll
        for (int c = 0; c < W; ++c) o.template select<8, 2>(c * 16 + r) = v.template select<8, 1>(c * 8);
    }
    return o;
}
// a work-group: RT tiles of 16 rows x (gate, up) x CP column parts
template <int NE, int CP, int RT>
void launch(const Args a, int groups, dpct::queue_ptr s) {
    constexpr int TH = 2 * CP * RT, SUMS = 8192, SH = 2048 / TH;
    static_assert(SH % 64 == 0);
    const int NG = a.n_ff / 16 / RT;
    const uint32_t* tern = tern_table(*s);
    s->parallel_for(sycl::nd_range<1>((size_t) groups * NG * TH, TH), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SUMS + TH * NE * 64>();
        const int gi = (int) it.get_group(0), grp = gi / NG, id = (int) it.get_local_id(0), role = id & 1, cp = (id >> 1) % CP, rt = (id >> 1) / CP;
        const uint8_t* blob; int m0, m1;
        if (a.grp_ptr == nullptr) {
            const unsigned long long p = a.plan_ptr[grp];
            if (p == 0ull) return;
            blob = (const uint8_t*) p; m0 = grp; m1 = grp + 1;
        } else {
            if (grp >= *a.n_groups) return;
            blob = (const uint8_t*) a.grp_ptr[grp]; m0 = a.grp_start[grp]; m1 = a.grp_start[grp + 1];
        }
        const int D = a.n_embd, nsb = D / 32, NT = D / 1024, rb = D / 256 * 50, tl = (gi % NG) * RT + rt;
        for (int j = id * SH; j < (id + 1) * SH; j += 64) es::slm_block_store<uint32_t, 64>(j * 4, es::block_load<uint32_t, 64>(tern + j));
        es::barrier();
        const uint8_t* w0 = blob + a.tr[role] + (size_t) (tl * 16) * rb;
        for (int mm = m0; mm < m1; mm += NE) {
            const int ne = m1 - mm < NE ? m1 - mm : NE;
            int en[NE], xr[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                en[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : 0;
                xr[i] = i < ne && a.grp_ptr != nullptr ? en[i] >> 3 : 0;
            }
            es::simd<float, 16 * NE> acc = 0.f;
            for (int ct = cp * NT / CP; ct < (cp + 1) * NT / CP; ++ct) {
                const uint8_t* w = w0 + ct * 200;
                es::simd<uint32_t, 256> qhw;
                qhw.template select<128, 1>(0) = rows16<8>(w + 128, rb);
                qhw.template select<128, 1>(128) = rows16<8>(w + 160, rb);
                es::simd<uint32_t, 32> dw = rows16<2>(w + 192, rb);
                for (int b = 0; b < 4; ++b) {
                    es::simd<uint32_t, 128> qs = rows16<8>(w + b * 32, rb);
                    es::simd<uint16_t, 16> d16 = (dw.template select<16, 1>((b >> 1) * 16) >> (16 * (b & 1))) & 0xffffu;
                    es::simd<sycl::half, 16> dhf = d16.template bit_cast_view<sycl::half>();
                    es::simd<float, 16> d8 = es::simd<float, 16>(dhf) * 0.125f;
                    const int kb0 = (ct * 4 + b) * 8;
                    es::simd<int8_t, 256 * NE> x; es::simd<float, 8 * NE> dx; es::simd<int, 8 * NE> sx;
#pragma unroll
                    for (int i = 0; i < NE; ++i) {
                        es::simd<int8_t, 256> xi = es::block_load<int8_t, 256>(a.xq + (size_t) xr[i] * D + kb0 * 32, es::properties{es::alignment<4>});
                        x.template select<256, 1>(i * 256) = xi;
                        dx.template select<8, 1>(i * 8) = es::block_load<float, 8>(a.xd + (size_t) xr[i] * nsb + kb0);
                        es::simd<short, 128> s1 = es::simd<short, 128>(xi.template select<128, 2>(0)) + es::simd<short, 128>(xi.template select<128, 2>(1));
                        es::simd<short, 64> s2 = s1.template select<64, 2>(0) + s1.template select<64, 2>(1);
                        es::simd<short, 32> s3 = s2.template select<32, 2>(0) + s2.template select<32, 2>(1);
                        es::simd<short, 16> s4 = s3.template select<16, 2>(0) + s3.template select<16, 2>(1);
                        sx.template select<8, 1>(i * 8) = es::simd<int, 8>(s4.template select<8, 2>(0)) + es::simd<int, 8>(s4.template select<8, 2>(1));
                    }
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        es::simd<uint32_t, 16> q4 = qs.template select<16, 1>(k * 16);
                        es::simd<uint32_t, 16> h1 = (qhw.template select<16, 1>((b * 4 + (k >> 1)) * 16) >> (16 * (k & 1))) & 0xffffu;
                        es::simd<uint32_t, 64> ix;
                        ix.template select<16, 1>(0) = ((q4 & 255u) | ((h1 & 7u) << 8)) << 2;
                        ix.template select<16, 1>(16) = (((q4 >> 8) & 255u) | (((h1 >> 3) & 7u) << 8)) << 2;
                        ix.template select<16, 1>(32) = (((q4 >> 16) & 255u) | (((h1 >> 6) & 7u) << 8)) << 2;
                        ix.template select<16, 1>(48) = ((q4 >> 24) | (((h1 >> 9) & 7u) << 8)) << 2;
                        es::simd<uint32_t, 32> t0 = es::slm_gather<uint32_t, 32>(ix.template select<32, 1>(0)), t1 = es::slm_gather<uint32_t, 32>(ix.template select<32, 1>(32));
                        es::simd<uint32_t, 32> wt;   // depths 0..3 of the 16 rows, then 4..7
                        wt.template select<16, 1>(0) = t0.template select<16, 1>(0) | (t0.template select<16, 1>(16) << 16);
                        wt.template select<16, 1>(16) = t1.template select<16, 1>(0) | (t1.template select<16, 1>(16) << 16);
                        es::simd<int8_t, 32 * NE> xa;
#pragma unroll
                        for (int i = 0; i < NE; ++i) xa.template select<32, 1>(i * 32) = x.template select<32, 1>(i * 256 + k * 32);
                        es::simd<int, 16 * NE> dot = xm::dpas<8, NE, int, int, int, int, xm::dpas_argument_type::s2, xm::dpas_argument_type::s8>(
                            es::simd<int, 16 * NE>(0), es::simd<int, 32>(wt.template bit_cast_view<int>()), es::simd<int, 8 * NE>(xa.template bit_cast_view<int>()));
                        es::simd<float, 16> sc = d8 * es::simd<float, 16>(((h1 >> 11) & 14u) + 1u);
                        es::simd<int, 16> sgn = 1 - es::simd<int, 16>((h1 >> 15) << 1);   // +1, or -1 with the top bit
#pragma unroll
                        for (int i = 0; i < NE; ++i) {
                            es::simd<int, 16> v = (dot.template select<16, 1>(i * 16) << 3) + sgn * (int) sx[i * 8 + k];
                            acc.template select<16, 1>(i * 16) += es::simd<float, 16>(v) * sc * (float) dx[i * 8 + k];
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < NE; ++i) es::slm_block_store<float, 16>(SUMS + (id * NE + i) * 64, acc.template select<16, 1>(i * 16));
            es::barrier();
            if (role == 0 && cp == 0)
                for (int i = 0; i < ne; ++i) {
                    es::simd<float, 16> g = 0.f, u = 0.f;
#pragma unroll
                    for (int c = 0; c < CP; ++c) {
                        g += es::slm_block_load<float, 16>(SUMS + ((id + 2 * c) * NE + i) * 64);
                        u += es::slm_block_load<float, 16>(SUMS + ((id + 2 * c + 1) * NE + i) * 64);
                    }
                    if (a.limit > 0.f) {
                        g = es::min<float>(g, a.limit);
                        u = es::min<float>(es::max<float>(u, -a.limit), a.limit);
                    }
                    es::simd<float, 16> o = g / (1.f + es::exp(-g)) * u;
                    es::block_store<float, 16>(a.h + (size_t) en[i] * a.n_ff + tl * 16, o);
                }
            es::barrier();
        }
    });
}
inline int mode() {   // DS4_XGU: 0 off (default), 1 one column part, 2 two
    static const int m = std::getenv("DS4_XGU") ? std::atoi(std::getenv("DS4_XGU")) : 0;
    return m;
}
template <int NE> void go(const Args& a, int groups, dpct::queue_ptr s) {
    if (mode() == 2) launch<NE, 2, 2>(a, groups, s);
    else launch<NE, 1, 4>(a, groups, s);
}
inline bool fits(const Args& a) { return mode() != 0 && a.n_embd % 1024 == 0 && a.n_ff % 64 == 0; }
// DS4_XGU_CHECK=n: the first n launches run both ways and print how far the outputs are apart
template <typename F, typename G> void check(const Args& a, int groups, dpct::queue_ptr s, F ref, G got) {
    static std::atomic<int> left{std::getenv("DS4_XGU_CHECK") ? std::atoi(std::getenv("DS4_XGU_CHECK")) : 0};
    if (left.load() <= 0 || left.fetch_sub(1) <= 0) { got(); return; }
    const size_t n = (size_t) groups * a.n_ff;   // (the entries: T x 8 with 8 picks a token)
    std::vector<float> o(n), p(n);
    s->memset(a.h, 0, n * 4); ref(); s->memcpy(o.data(), a.h, n * 4).wait();
    s->memset(a.h, 0, n * 4); got(); s->memcpy(p.data(), a.h, n * 4).wait();
    s->wait();
    auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double us[2]; int live = groups, ents = groups;
    if (a.grp_ptr != nullptr) {
        s->memcpy(&live, a.n_groups, 4).wait();
        if (live > 0) s->memcpy(&ents, a.grp_start + live, 4).wait();
    }
    for (int w = 0; w < 2; ++w) {   // (10 launches back to back)
        const double t0 = now();
        for (int r = 0; r < 10; ++r) { if (w == 0) ref(); else got(); }
        s->wait(); us[w] = (now() - t0) / 10;
    }
    std::fprintf(stderr, "ds4: XGU time: groups %d (live %d, entries %d) n_ff %d: %.1f us old, %.1f us new\n", groups, live, ents, a.n_ff, us[0], us[1]);
    double num = 0, den = 0; size_t nz = 0;
    for (size_t i = 0; i < n; ++i) { num += (double) (o[i] - p[i]) * (o[i] - p[i]); den += (double) o[i] * o[i]; nz += o[i] != 0.f; }
    std::fprintf(stderr, "ds4: XGU check: groups %d n_ff %d, %zu of %zu values set, relative difference %.2e %s\n", groups, a.n_ff, nz, n,
                 std::sqrt(num / std::max(den, 1e-30)), num <= 1e-10 * den ? "OK" : "WRONG");
}
}  // namespace xg

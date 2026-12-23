// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_xdn.inc - the token / window down step of the experts on the matrix units (DS4_XDN=1; included after ds4_xgu.inc)
// For this model on four cards: 5120 rows of 512 or 768 inputs, IQ1_S (100 / 150 B a row) or IQ2_XXS (132 / 198 B).
// 16 rows lie side by side: one plain read a tile, one dpas a sub-block (16 rows x 32 weights x NE tokens).
namespace xd {
namespace es = sycl::ext::intel::esimd;
namespace xm = sycl::ext::intel::esimd::xmx;
using at = xm::dpas_argument_type;
struct Signs { uint32_t v[256]; };
inline const uint32_t* sign_table(const sycl::queue& q) {   // entry j: 8 bytes, 0xff where the weight is negative
    static uint32_t host[256];
    static const bool made = [] {
        for (int j = 0; j < 128; ++j) {
            const int s = j | ((__builtin_popcount(j) & 1) << 7);
            for (int w = 0; w < 2; ++w) {
                uint32_t m = 0;
                for (int i = 0; i < 4; ++i) if (s >> (4 * w + i) & 1) m |= 0xffu << (8 * i);
                host[2 * j + w] = m;
            }
        }
        return true;
    }();
    (void) made;
    return ds4_dev_table(host, q);
}
// a work-group: TH threads of RT tiles of 16 rows
template <bool ONE, int NB, int NE, bool TL = false, int TH = 16, int RT = 2>   // (own42: TL a quarter block after the NB)
void launch(const Args a, int groups, dpct::queue_ptr s) {
    constexpr int D = 5120, FF = NB * 256 + (TL ? 64 : 0), NQ = FF / 32, BU = ONE ? 25 : 33, RU = NB * BU + (TL ? 7 : 0);
    static_assert(ONE || !TL);   // (u16 words of a block, of a row)
    constexpr int NG = D / 16 / (TH * RT), SLM = ONE ? 8192 : 3072, SH = 2048 / TH;
    static_assert(NG * TH * RT * 16 == D);
    const uint32_t* tern = ONE ? xg::tern_table(*s) : nullptr;
    const uint32_t* grid = ONE ? nullptr : (const uint32_t*) ds4_dev_table(iq2xxs_grid, *s);
    const uint32_t* sign = ONE ? nullptr : sign_table(*s);
    s->parallel_for(sycl::nd_range<1>((size_t) groups * NG * TH, TH), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int gi = (int) it.get_group(0), grp = gi / NG, id = (int) it.get_local_id(0);
        const uint8_t* blob; int m0, m1;
        if (a.grp_ptr == nullptr) {
            const unsigned long long p = a.plan_ptr[grp];
            if (p == 0ull) return;
            blob = (const uint8_t*) p; m0 = grp; m1 = grp + 1;
        } else {
            if (grp >= *a.n_groups) return;
            blob = (const uint8_t*) a.grp_ptr[grp]; m0 = a.grp_start[grp]; m1 = a.grp_start[grp + 1];
        }
        if constexpr (ONE) {
            for (int j = id * SH; j < (id + 1) * SH; j += 64) es::slm_block_store<uint32_t, 64>(j * 4, es::block_load<uint32_t, 64>(tern + j));
        } else {
            if (id < 8) es::slm_block_store<uint32_t, 64>(id * 256, es::block_load<uint32_t, 64>(grid + id * 64));
            else if (id < 12) es::slm_block_store<uint32_t, 64>(2048 + (id - 8) * 256, es::block_load<uint32_t, 64>(sign + (id - 8) * 64));
        }
        es::barrier();
        const int tl0 = ((gi % NG) * TH + id) * RT;
        for (int mm = m0; mm < m1; mm += NE) {
            const int ne = m1 - mm < NE ? m1 - mm : NE;
            int en[NE];
            es::simd<int8_t, FF * NE> x; es::simd<float, NQ * NE> dx; es::simd<int, NQ * NE> sx;
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                en[i] = i < ne ? (a.grp_ptr != nullptr ? a.grp_ent[mm + i] : mm + i) : (a.grp_ptr != nullptr ? a.grp_ent[mm] : mm);
                x.template select<NB * 256, 1>(i * FF) = es::block_load<int8_t, NB * 256>(a.hq + (size_t) en[i] * FF, es::properties{es::alignment<4>});
                dx.template select<NB * 8, 1>(i * NQ) = es::block_load<float, NB * 8>(a.hd + (size_t) en[i] * NQ);
                if constexpr (TL) {
                    es::simd<int8_t, 64> xt = es::block_load<int8_t, 64>(a.hq + (size_t) en[i] * FF + NB * 256, es::properties{es::alignment<4>});
                    x.template select<64, 1>(i * FF + NB * 256) = xt;
                    dx.template select<2, 1>(i * NQ + NB * 8) = es::block_load<float, 2>(a.hd + (size_t) en[i] * NQ + NB * 8, es::properties{es::alignment<4>});
                    es::simd<int, 64> xi = xt;
                    sx.template select<1, 1>(i * NQ + NB * 8) = es::reduce<int>(es::simd<int, 32>(xi.template select<32, 1>(0)), std::plus<>());
                    sx.template select<1, 1>(i * NQ + NB * 8 + 1) = es::reduce<int>(es::simd<int, 32>(xi.template select<32, 1>(32)), std::plus<>());
                }
                if constexpr (ONE)
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        es::simd<int8_t, 256> xi = x.template select<256, 1>(i * FF + b * 256);
                        es::simd<short, 128> s1 = es::simd<short, 128>(xi.template select<128, 2>(0)) + es::simd<short, 128>(xi.template select<128, 2>(1));
                        es::simd<short, 64> s2 = s1.template select<64, 2>(0) + s1.template select<64, 2>(1);
                        es::simd<short, 32> s3 = s2.template select<32, 2>(0) + s2.template select<32, 2>(1);
                        es::simd<short, 16> s4 = s3.template select<16, 2>(0) + s3.template select<16, 2>(1);
                        sx.template select<8, 1>(i * NQ + b * 8) = es::simd<int, 8>(s4.template select<8, 2>(0)) + es::simd<int, 8>(s4.template select<8, 2>(1));
                    }
            }
            for (int r = 0; r < RT; ++r) {
                const int row = (tl0 + r) * 16;
                es::simd<uint32_t, RU * 8> raw = es::block_load<uint32_t, RU * 8>((const uint32_t*) (blob + a.tr[2] + (size_t) row * RU * 2), es::properties{es::alignment<4>});
                auto w = raw.template bit_cast_view<uint16_t>();
                es::simd<float, 16 * NE> acc = 0.f;
#pragma unroll
                for (int b = 0; b < NB + (TL ? 1 : 0); ++b) {
                    const int H1 = b < NB ? 17 : 5;
                    es::simd<uint16_t, 16> d16 = w.template select<16, RU>(b * BU);
                    es::simd<sycl::half, 16> dhf = d16.template bit_cast_view<sycl::half>();
                    es::simd<float, 16> d8 = es::simd<float, 16>(dhf) * 0.125f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (b >= NB && k >= 2) break;
                        es::simd<int8_t, 32 * NE> xa;
#pragma unroll
                        for (int i = 0; i < NE; ++i) xa.template select<32, 1>(i * 32) = x.template select<32, 1>(i * FF + (b * 8 + k) * 32);
                        es::simd<int, 16 * NE> v;
                        es::simd<float, 16> sc;
                        if constexpr (ONE) {
                            es::simd<uint32_t, 16> lo = w.template select<16, RU>(b * BU + 1 + 2 * k), hi = w.template select<16, RU>(b * BU + 2 + 2 * k),
                                                   h1 = w.template select<16, RU>(b * BU + H1 + k);
                            es::simd<uint32_t, 64> ix;
                            ix.template select<16, 1>(0) = ((lo & 255u) | ((h1 & 7u) << 8)) << 2;
                            ix.template select<16, 1>(16) = ((lo >> 8) | (((h1 >> 3) & 7u) << 8)) << 2;
                            ix.template select<16, 1>(32) = ((hi & 255u) | (((h1 >> 6) & 7u) << 8)) << 2;
                            ix.template select<16, 1>(48) = ((hi >> 8) | (((h1 >> 9) & 7u) << 8)) << 2;
                            es::simd<uint32_t, 32> t0 = es::slm_gather<uint32_t, 32>(ix.template select<32, 1>(0)), t1 = es::slm_gather<uint32_t, 32>(ix.template select<32, 1>(32));
                            es::simd<uint32_t, 32> wt;
                            wt.template select<16, 1>(0) = t0.template select<16, 1>(0) | (t0.template select<16, 1>(16) << 16);
                            wt.template select<16, 1>(16) = t1.template select<16, 1>(0) | (t1.template select<16, 1>(16) << 16);
                            es::simd<int, 16 * NE> dot = xm::dpas<8, NE, int, int, int, int, at::s2, at::s8>(
                                es::simd<int, 16 * NE>(0), es::simd<int, 32>(wt.template bit_cast_view<int>()), es::simd<int, 8 * NE>(xa.template bit_cast_view<int>()));
                            es::simd<int, 16> sgn = 1 - es::simd<int, 16>((h1 >> 15) << 1);
#pragma unroll
                            for (int i = 0; i < NE; ++i)
                                v.template select<16, 1>(i * 16) = (dot.template select<16, 1>(i * 16) << 3) + sgn * (int) sx[i * NQ + b * 8 + k];
                            sc = d8 * es::simd<float, 16>(((h1 >> 11) & 14u) + 1u);
                        } else {
                            es::simd<uint32_t, 16> lo = w.template select<16, RU>(b * BU + 1 + 4 * k), hi = w.template select<16, RU>(b * BU + 2 + 4 * k),
                                                   a0 = w.template select<16, RU>(b * BU + 3 + 4 * k), a1 = w.template select<16, RU>(b * BU + 4 + 4 * k);
                            a1 = a0 | (a1 << 16);
                            es::simd<uint32_t, 128> wt;   // depth 2 l: weights 8 l .. 8 l + 3 of the 16 rows, 2 l + 1: the next 4
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                es::simd<uint32_t, 16> gx = l == 0 ? es::simd<uint32_t, 16>(lo & 255u) : l == 1 ? es::simd<uint32_t, 16>(lo >> 8) : l == 2 ? es::simd<uint32_t, 16>(hi & 255u) : es::simd<uint32_t, 16>(hi >> 8);
                                es::simd<uint32_t, 16> sg = (a1 >> (7 * l)) & 127u;
                                gx = gx << 3; sg = (sg << 3) + 2048u;
                                es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32, 2>(gx), m = es::slm_gather<uint32_t, 32, 2>(sg);
                                g ^= m;
                                es::simd<int8_t, 128> gb = g.template bit_cast_view<int8_t>(), mb = m.template bit_cast_view<int8_t>();
                                gb = gb - mb;
                                wt.template select<32, 1>(l * 32) = gb.template bit_cast_view<uint32_t>();
                            }
                            v = xm::dpas<8, NE, int, int, int, int, at::s8, at::s8>(
                                es::simd<int, 16 * NE>(0), es::simd<int, 128>(wt.template bit_cast_view<int>()), es::simd<int, 8 * NE>(xa.template bit_cast_view<int>()));
                            sc = d8 * es::simd<float, 16>(((a1 >> 28) << 1) + 1u);
                        }
#pragma unroll
                        for (int i = 0; i < NE; ++i)
                            acc.template select<16, 1>(i * 16) += es::simd<float, 16>(v.template select<16, 1>(i * 16)) * sc * (float) dx[i * NQ + b * 8 + k];
                    }
                }
                for (int i = 0; i < ne; ++i) es::block_store<float, 16>(a.part + (size_t) en[i] * D + row, acc.template select<16, 1>(i * 16));
            }
        }
    });
}
inline bool fits(const Args& a) {
    static const bool v = std::getenv("DS4_XDN") && std::atoi(std::getenv("DS4_XDN")) != 0;
    if (v && a.td == kIQ1_SE) return a.n_embd == 5120 && a.n_ff == kSeCols;
    return v && a.n_embd == 5120 && (a.n_ff == 512 || a.n_ff == 768) && (a.td == kIQ1_S || a.td == kIQ2_XXS);
}
inline void go(const Args& a, int groups, int ne_max, dpct::queue_ptr s) {
    const bool one = a.td == kIQ1_S || a.td == kIQ1_SE;
    auto run = [&](auto ne) {
        constexpr int NE = decltype(ne)::value;
        if (a.td == kIQ1_SE) launch<true, 2, NE, true>(a, groups, s);
        else if (one) { if (a.n_ff == 512) launch<true, 2, NE>(a, groups, s); else launch<true, 3, NE>(a, groups, s); }
        else { if (a.n_ff == 512) launch<false, 2, NE>(a, groups, s); else launch<false, 3, NE>(a, groups, s); }
    };
    // (IQ1_S with NE 1 came out wrong in the engine's check, NE 4 right with the same code: one token takes the NE 2 build)
    if (ne_max > 2) run(std::integral_constant<int, 4>{});
    else if (one || ne_max == 2) run(std::integral_constant<int, 2>{});
    else run(std::integral_constant<int, 1>{});
}
// DS4_XDN_CHECK=n: the first n launches both ways
template <typename F, typename G> void check(const Args& a, int groups, dpct::queue_ptr s, F ref, G got) {
    static std::atomic<int> left{std::getenv("DS4_XDN_CHECK") ? std::atoi(std::getenv("DS4_XDN_CHECK")) : 0};
    if (left.load() <= 0 || left.fetch_sub(1) <= 0) { got(); return; }
    const size_t n = (size_t) groups * a.n_embd;
    std::vector<float> o(n), p(n);
    s->memset(a.part, 0, n * 4); ref(); s->memcpy(o.data(), a.part, n * 4).wait();
    s->memset(a.part, 0, n * 4); got(); s->memcpy(p.data(), a.part, n * 4).wait();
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
    std::fprintf(stderr, "ds4: XDN time: groups %d (live %d, entries %d) n_ff %d: %.1f us old, %.1f us new\n", groups, live, ents, a.n_ff, us[0], us[1]);
    double num = 0, den = 0; size_t nz = 0;
    for (size_t i = 0; i < n; ++i) { num += (double) (o[i] - p[i]) * (o[i] - p[i]); den += (double) o[i] * o[i]; nz += o[i] != 0.f; }
    std::fprintf(stderr, "ds4: XDN check: type %d groups %d n_ff %d, %zu of %zu set, relative difference %.2e %s\n", a.td, groups, a.n_ff, nz, n,
                 std::sqrt(num / std::max(den, 1e-30)), num <= 1e-10 * den ? "OK" : "WRONG");
}
}  // namespace xd

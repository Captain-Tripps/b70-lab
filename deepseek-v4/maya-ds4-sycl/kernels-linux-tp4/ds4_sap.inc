// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_sap.inc - a prompt chunk's sparse attention on the matrix units, one job a query (DS4_SA_PF=1): 16 heads of 512, up to
// 128 window rows (BF16, on the FP8 grid: exact in FP16) and 512 picked rows (kKvFp4, 288 bytes).
// A group of 16 threads a query, two groups a core.  Each thread: 8 window rows and 32 picked rows scored, one softmax over
// all of them, then 32 columns of the sums.  Q and the probabilities as a high and a low FP16 half (sax's way).
namespace sap {
namespace es = sycl::ext::intel::esimd;
using hf = sycl::half;
constexpr int kTh = 16, NH = 16, D = 512, RB = 288;
constexpr int oQ = 0, oP = 32768, oL = oP + 40 * 1024, oM = oL + 1024, oS = oM + kTh * 64, kSlm = oS + kTh * 64;
template <int N> SYCL_ESIMD_FUNCTION inline es::simd<hf, N> b2h(es::simd<uint16_t, N> v) {   // BF16 bits -> FP16
    es::simd<uint32_t, N> u = es::simd<uint32_t, N>(v) << 16;
    return es::simd<hf, N>(u.template bit_cast_view<float>());
}
inline void run(const float* q, const uint16_t* win, const uint8_t* ckv, const int* sel, int sel_stride, AttnRows a_,
                const float* sink, float scale, float* out, int T, dpct::queue_ptr s) {
    const long long gp0 = a_.p0; const int gt0 = a_.t0, gwin = a_.win, gR = a_.R, gk = a_.kcap;
    s->parallel_for(sycl::nd_range<1>((size_t) T * kTh, kTh),
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const int t = (int) it.get_group(0), id = (int) it.get_local_id(0);
        const long long ta = (long long) gt0 + t, pa = gp0 + ta, f0 = (long long) gwin - gp0, first = f0 > ta + 1 ? f0 : ta + 1;
        const int w0 = (int) first, nw = (int) (gwin + ta - first + 1);
        const long long cr = gR > 0 ? (pa + 1) / gR : 0;
        const int ns = cr < gk ? (int) cr : gk;
        const uint16_t* wb = win + (size_t) w0 * D;
        const int* sl = sel + (size_t) t * sel_stride;
        const float* qt = q + (size_t) t * NH * D;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int x = id + k * kTh;
            es::simd<float, 256> v;
#pragma unroll
            for (int h = 0; h < 16; ++h) v.template select<16, 1>(h * 16) = es::block_load<float, 16>(qt + h * D + x * 16, es::properties{es::alignment<4>});
            sax::put_q<hf>(v, oQ + x * 1024);
        }
        {   // the table: a code byte -> its two values
            es::simd<uint32_t, 16> b(id * 16, 1), o = 0u;
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                es::simd<uint32_t, 16> c = (b >> (4 * x)) & 15u, m = (c & 7u) << 2;
                es::simd<uint32_t, 16> v2 = (es::simd<uint32_t, 16>(0xC8643210u) >> m) & 15u;
                es::simd<float, 16> fl = es::simd<float, 16>(v2) * 0.5f;
                es::simd<hf, 16> f = fl;
                es::simd<uint32_t, 16> fb = es::simd<uint32_t, 16>(f.template bit_cast_view<uint16_t>()) | ((c & 8u) << 12);
                o |= fb << (16 * x);
            }
            es::slm_block_store<uint32_t, 16>(oL + id * 64, o);
        }
        es::barrier();
        // the scores: S[0..3] the picks' 32 rows, S[4] the window's 8
        const int rp = id * 32, rw = id * 8;
        es::simd<float, 128> S[5];
#pragma unroll
        for (int m = 0; m < 5; ++m) S[m] = 0.f;
        if (rw < nw) {
            for (int x = 0; x < 32; x += 2) {
                es::simd<uint16_t, 256> A = es::load_2d<uint16_t, 16, 8, 2>(wb, 2 * D - 1, nw - 1, 2 * D - 1, x * 16, rw);
                es::simd<hf, 256> Ah = b2h<256>(A);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    es::simd<hf, 256> Bh = sax::slmx<hf>(oQ + (x + k) * 1024), Bl = sax::slmx<hf>(oQ + (x + k) * 1024 + 512);
                    es::simd<hf, 128> a = Ah.template select<128, 1>(k * 128);
                    S[4] = sax::mad<hf>(S[4], Bh, a);
                    S[4] = sax::mad<hf>(S[4], Bl, a);
                }
            }
        }
        if (rp < ns) {
            es::simd<int, 32> row(rp, 1);
            es::simd<int, 32> ps = es::block_load<int, 32>(sl + rp, es::properties{es::alignment<4>});
            ps.merge(es::simd<int, 32>(0), row >= ns);
            es::simd<uint8_t, 1024> sb;
            auto sb32 = sb.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int p = ps[r];
                sb32.template select<8, 1>(r * 8) = es::block_load<uint32_t, 8>((const uint32_t*) (ckv + (size_t) p * RB + 256), es::properties{es::alignment<16>});
            }
            for (int x0 = 0; x0 < 32; x0 += 8) {
                es::simd<uint8_t, 2048> cb;
                auto cb32 = cb.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int r = 0; r < 32; ++r) {
                    const int p = ps[r];
                    cb32.template select<16, 1>(r * 16) = es::block_load<uint32_t, 16>((const uint32_t*) (ckv + (size_t) p * RB + x0 * 8), es::properties{es::alignment<16>});
                }
                for (int k = 0; k < 8; ++k) {
                    es::simd<hf, 256> Bh = sax::slmx<hf>(oQ + (x0 + k) * 1024), Bl = sax::slmx<hf>(oQ + (x0 + k) * 1024 + 512);
                    es::simd<uint16_t, 32> s8 = sb.template select<32, 32>(x0 + k);
                    es::simd<hf, 32> sc = sax::e4m3<32>(s8);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        es::simd<hf, 128> A;
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            es::simd<uint32_t, 32> ix;
#pragma unroll
                            for (int r = 0; r < 4; ++r) ix.template select<8, 1>(r * 8) = cb.template select<8, 1>((m * 8 + u * 4 + r) * 64 + k * 8);
                            es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32>(ix * 4u + (uint32_t) oL);
                            auto gh = g.template bit_cast_view<hf>();
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const hf sr = sc[m * 8 + u * 4 + r];
                                A.template select<16, 1>((u * 4 + r) * 16) = gh.template select<16, 1>(r * 16) * sr;
                            }
                        }
                        S[m] = sax::mad<hf>(S[m], Bh, A);
                        S[m] = sax::mad<hf>(S[m], Bl, A);
                    }
                }
            }
        }
        // one softmax a head over all the rows
        constexpr float kLow = -1e30f;
        es::simd<float, 16> mx = kLow;
#pragma unroll
        for (int m = 0; m < 5; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                es::simd<float, 16> v = S[m].template select<16, 1>(i * 16) * scale;
                const int at = m < 4 ? rp + m * 8 + i : rw + i, lim = m < 4 ? ns : nw;
                v.merge(es::simd<float, 16>(kLow), es::simd<int, 16>(at) >= lim);
                S[m].template select<16, 1>(i * 16) = v;
                mx = es::max<float>(mx, v);
            }
        es::slm_block_store<float, 16>(oM + id * 64, mx);
        es::barrier();
        mx = es::slm_block_load<float, 16>(oM);
#pragma unroll
        for (int k = 1; k < kTh; ++k) mx = es::max<float>(mx, es::slm_block_load<float, 16>(oM + k * 64));
        es::simd<float, 16> sum = 0.f;
        es::simd<float, 256> R[2], P[2]; es::simd<float, 128> W;   // [row][head] -> [head][row]
#pragma unroll
        for (int m = 0; m < 5; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                es::simd<float, 16> v = S[m].template select<16, 1>(i * 16), e = es::exp(v - mx);
                e.merge(es::simd<float, 16>(0.f), v <= kLow);
                sum += e;
                if (m < 4) R[(m >> 1) & 1].template select<16, 1>(((m & 1) * 8 + i) * 16) = e;
                else W.template select<16, 8>(i) = e;
            }
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int h = 0; h < 16; ++h) P[k].template select<16, 1>(h * 16) = R[k].template select<16, 16>(h);
        es::slm_block_store<float, 16>(oS + id * 64, sum);
#pragma unroll
        for (int k = 0; k < 2; ++k) sax::put_p<hf>(P[k], oP + (8 + id * 2 + k) * 1024);
#pragma unroll
        for (int x = 0; x < 2; ++x) {   // the window's 8 rows: half of every head's 16
            es::simd<uint16_t, 128> p = sax::split<hf, 128>(W);
            auto p4 = p.template bit_cast_view<uint32_t>();
            const int at = oP + (id >> 1) * 1024 + x * 512 + (id & 1) * 16;
#pragma unroll
            for (int h = 0; h < 16; ++h) es::slm_block_store<uint32_t, 4>(at + h * 32, p4.template select<4, 1>(h * 4), es::properties{es::alignment<16>});
        }
        es::barrier();
        // the sums: 32 columns of every head
        const int c0 = id * 32;
        es::simd<float, 128> O[2][2];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int c = 0; c < 2; ++c) O[a][c] = 0.f;
        for (int b = 0; b * 16 < nw; ++b) {
            es::simd<uint16_t, 512> L = es::load_2d<uint16_t, 16, 16, 2, false, true>(wb, 2 * D - 1, nw - 1, 2 * D - 1, c0, b * 16);
            es::simd<hf, 512> Lh;
#pragma unroll
            for (int c = 0; c < 2; ++c) Lh.template select<256, 1>(c * 256) = b2h<256>(L.template select<256, 1>(c * 256));
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                es::simd<hf, 256> p = sax::slmx<hf>(oP + b * 1024 + x * 512);
#pragma unroll
                for (int c = 0; c < 2; ++c)
#pragma unroll
                    for (int a = 0; a < 2; ++a) O[a][c] = sax::mad<hf>(O[a][c], Lh.template select<256, 1>(c * 256), p.template select<128, 1>(a * 128));
            }
        }
        for (int b = 0; b * 16 < ns; b += 4) {
            es::simd<uint32_t, 64> cw[4]; es::simd<uint32_t, 16> sw[4];
            es::simd<int, 64> pa = es::block_load<int, 64>(sl + b * 16, es::properties{es::alignment<4>});
            pa.merge(es::simd<int, 64>(0), es::simd<int, 64>(b * 16, 1) >= ns);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                es::simd<uint64_t, 16> at = es::simd<uint64_t, 16>(pa.template select<16, 1>(k * 16)) * (uint64_t) RB;
                es::simd<uint64_t, 16> a1 = at + (uint64_t) (id * 16), a2 = at + (uint64_t) (256 + ((id * 2) & ~3));
                cw[k] = es::gather<uint32_t, 64, 4>((const uint32_t*) ckv, a1);
                sw[k] = es::gather<uint32_t, 16>((const uint32_t*) ckv, a2);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                es::simd<uint32_t, 64> aos;
#pragma unroll
                for (int r = 0; r < 16; ++r) aos.template select<4, 1>(r * 4) = cw[k].template select<4, 16>(r);
                auto by = aos.template bit_cast_view<uint8_t>();
                es::simd<uint16_t, 32> s8;
                es::simd<uint32_t, 16> sv = sw[k] >> (8 * ((id * 2) & 3));
                s8.template select<16, 1>(0) = es::simd<uint16_t, 16>(sv & 255u);
                s8.template select<16, 1>(16) = es::simd<uint16_t, 16>((sv >> 8) & 255u);
                es::simd<hf, 32> sc = sax::e4m3<32>(s8);
                es::simd<hf, 256> B[2];
#pragma unroll
                for (int c = 0; c < 2; ++c)
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        es::simd<uint32_t, 32> ix;
#pragma unroll
                        for (int r = 0; r < 4; ++r) ix.template select<8, 1>(r * 8) = by.template select<8, 1>((u * 4 + r) * 16 + c * 8);
                        es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32>(ix * 4u + (uint32_t) oL);
                        auto gh = g.template bit_cast_view<hf>();
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int rr = u * 4 + r;
                            const hf sr = sc[c * 16 + rr];
                            B[c].template select<16, 2>((rr >> 1) * 32 + (rr & 1)) = gh.template select<16, 1>(r * 16) * sr;
                        }
                    }
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    es::simd<hf, 256> p = sax::slmx<hf>(oP + (8 + b + k) * 1024 + x * 512);
#pragma unroll
                    for (int c = 0; c < 2; ++c)
#pragma unroll
                        for (int a = 0; a < 2; ++a) O[a][c] = sax::mad<hf>(O[a][c], B[c], p.template select<128, 1>(a * 128));
                }
            }
        }
        es::simd<float, 16> den = es::exp(es::block_load<float, 16>(sink, es::properties{es::alignment<4>}) - mx);
#pragma unroll
        for (int k = 0; k < kTh; ++k) den += es::slm_block_load<float, 16>(oS + k * 64);
        const es::simd<float, 16> inv = 1.f / den;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float iv = inv[h];
            es::simd<float, 32> o;
            o.template select<16, 1>(0) = O[h >> 3][0].template select<16, 1>((h & 7) * 16) * iv;
            o.template select<16, 1>(16) = O[h >> 3][1].template select<16, 1>((h & 7) * 16) * iv;
            es::block_store<float, 32>(out + ((size_t) t * NH + h) * D + c0, o, es::properties{es::alignment<4>});
        }
    });
}
}  // namespace sap

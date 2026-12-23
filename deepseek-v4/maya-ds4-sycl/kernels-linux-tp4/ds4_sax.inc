// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_sax.inc - a writing step's sparse attention on the matrix units in one job (DS4_SA_X=1): 16 heads of 512, up to 128
// window rows (BF16) and 512 picked rows (kKvFp4, 288 bytes).  A group of 20 threads a query: the scores (32 rows a thread:
// 4 threads the window's, 16 the picks'), one softmax over all of them, the sums (16 threads, 32 columns each).
// Q and the probabilities go in as a high and a low half (FP16 beside the picked rows, BF16 beside the window's); the rows'
// own few-bit values are exact in both.
namespace sax {
namespace es = sycl::ext::intel::esimd;
namespace xm = sycl::ext::intel::esimd::xmx;
using bf = sycl::ext::oneapi::bfloat16;
using hf = sycl::half;
constexpr int kTh = 20, NH = 16, D = 512, RB = 288, NW = 128, NS = 512;
constexpr int oQh = 0, oQb = 32768, oP = 65536, oL = oP + 40 * 1024, oM = oL + 1024, oS = oM + kTh * 64, kSlm = oS + kTh * 64;
template <typename X> SYCL_ESIMD_FUNCTION inline es::simd<float, 128> mad(es::simd<float, 128> c, es::simd<X, 256> B, es::simd<X, 128> A) {
    return xm::dpas<8, 8, float, float, X, X>(c, B, A);
}
template <int N> SYCL_ESIMD_FUNCTION inline es::simd<hf, N> e4m3(es::simd<uint16_t, N> b) {   // a scale byte's value (exact)
    es::simd<uint16_t, N> n = ((b & 127) << 7) + 0x2000, z = b & 7;
    es::simd<hf, N> v = n.template bit_cast_view<hf>(), s = es::simd<hf, N>(z) * (hf) 0.001953125f;
    v.merge(s, (b & 0x78) == 0);
    return v;
}
// v's nearest X, its bits (BF16: ties to even, on the bits), and what is left of v
template <typename X, int N> SYCL_ESIMD_FUNCTION inline es::simd<uint16_t, N> split(es::simd<float, N>& v) {
    if constexpr (std::is_same_v<X, hf>) {
        es::simd<hf, N> h = v; v -= es::simd<float, N>(h);
        return h.template bit_cast_view<uint16_t>();
    } else {
        es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
        u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
        es::simd<uint32_t, N> w = u << 16; v -= es::simd<float, N>(w.template bit_cast_view<float>());
        return es::simd<uint16_t, N>(u);
    }
}
template <typename X> SYCL_ESIMD_FUNCTION inline void put_q(es::simd<float, 256> v, int at) {   // 16 heads x 16 values -> dpas's B, high then low
    es::simd<uint16_t, 256> p[2];
    p[0] = split<X, 256>(v);
    p[1] = split<X, 256>(v);
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        auto w = p[x].template bit_cast_view<uint32_t>();
        es::simd<uint32_t, 128> B;
#pragma unroll
        for (int d = 0; d < 8; ++d) B.template select<16, 1>(d * 16) = w.template select<16, 8>(d);
        es::slm_block_store<uint32_t, 128>(at + x * 512, B);
    }
}
template <typename X> SYCL_ESIMD_FUNCTION inline es::simd<X, 256> slmx(int at) {
    es::simd<X, 256> v; v.template bit_cast_view<uint32_t>() = es::slm_block_load<uint32_t, 128>(at); return v;
}
template <typename X> SYCL_ESIMD_FUNCTION inline void put_p(es::simd<float, 256> v, int at) {   // [head][row]: high, low
    es::simd<uint16_t, 256> p = split<X, 256>(v), l = split<X, 256>(v);
    es::slm_block_store<uint32_t, 128>(at, es::simd<uint32_t, 128>(p.template bit_cast_view<uint32_t>()));
    es::slm_block_store<uint32_t, 128>(at + 512, es::simd<uint32_t, 128>(l.template bit_cast_view<uint32_t>()));
}
inline void run(const float* q, const uint16_t* win, const AttnCkv& ck, const int* sel, int sel_stride, AttnRows ar,
                const float* sink, float scale, float* out, int T, dpct::queue_ptr s) {
    const AttnCkv cks = ck;
    s->parallel_for(sycl::nd_range<1>((size_t) T * kTh, kTh),
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const int t = (int) it.get_group(0), id = (int) it.get_local_id(0);
        int nw = ar.nwin[t], ns = ar.nsel[t], w0 = ar.win0[t];
        if (ar.dw != nullptr && ar.dw->act != 0) {
            if (t >= ar.dw->T) return;
            const int p = ar.dw->p0;
            w0 = ar.win - p > t + 1 ? ar.win - p : t + 1;
            nw = ar.win + t - w0 + 1;
            if (ar.dw_il >= 0) ns = (p + t + 1) / ar.dw_R > 0 ? dw_topk(ar.dw)[ar.dw_il * kWin + t] : 0;
        }
        const uint8_t* ckv = (const uint8_t*) cks.ckv[t];
        const uint16_t* wb = win + (size_t) w0 * D;
        const int* sl = sel + (size_t) t * sel_stride;
        const float* qt = q + (size_t) t * NH * D;
#pragma unroll
        for (int k = 0; k < 2; ++k) {   // the query, 16 values of every head at a time
            const int x = id + k * kTh;
            if (x < 32) {
                es::simd<float, 256> v;
#pragma unroll
                for (int h = 0; h < 16; ++h) v.template select<16, 1>(h * 16) = es::block_load<float, 16>(qt + h * D + x * 16, es::properties{es::alignment<4>});
                put_q<hf>(v, oQh + x * 1024);
                put_q<bf>(v, oQb + x * 1024);
            }
        }
        if (id < 16) {   // the table: a code byte -> its two values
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
        // the scores of this thread's 32 rows
        const bool wn = id < 4;
        const int r0 = wn ? id * 32 : (id - 4) * 32, nr = wn ? nw : ns;
        es::simd<float, 128> S[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) S[m] = 0.f;
        es::simd<int, 32> row(r0, 1);
        if (r0 < nr) {
            if (wn) {
                for (int x = 0; x < 32; x += 2) {
                    es::simd<bf, 256> Bh[2], Bl[2];
#pragma unroll
                    for (int k = 0; k < 2; ++k) { Bh[k] = slmx<bf>(oQb + (x + k) * 1024); Bl[k] = slmx<bf>(oQb + (x + k) * 1024 + 512); }
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        es::simd<uint16_t, 256> A = es::load_2d<uint16_t, 16, 8, 2>(wb, 2 * D - 1, nw - 1, 2 * D - 1, x * 16, r0 + 8 * m);
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            es::simd<uint16_t, 128> a = A.template select<128, 1>(k * 128);
                            es::simd<bf, 128> ab = a.template bit_cast_view<bf>();
                            S[m] = mad<bf>(S[m], Bh[k], ab);
                            S[m] = mad<bf>(S[m], Bl[k], ab);
                        }
                    }
                }
            } else {
                es::simd<int, 32> ps = es::block_load<int, 32>(sl + r0, es::properties{es::alignment<4>});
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
                        es::simd<hf, 256> Bh = slmx<hf>(oQh + (x0 + k) * 1024), Bl = slmx<hf>(oQh + (x0 + k) * 1024 + 512);
                        es::simd<uint16_t, 32> s8 = sb.template select<32, 32>(x0 + k);
                        es::simd<hf, 32> sc = e4m3<32>(s8);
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
                            S[m] = mad<hf>(S[m], Bh, A);
                            S[m] = mad<hf>(S[m], Bl, A);
                        }
                    }
                }
            }
        }
        // one softmax a head over all the rows
        constexpr float kLow = -1e30f;
        es::simd<float, 16> mx = kLow;
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                es::simd<float, 16> v = S[m].template select<16, 1>(i * 16) * scale;
                v.merge(es::simd<float, 16>(kLow), es::simd<int, 16>(r0 + m * 8 + i) >= nr);   // (a plain if here blanks lanes 1-15 of every row: compiler)
                S[m].template select<16, 1>(i * 16) = v;
                mx = es::max<float>(mx, v);
            }
        es::slm_block_store<float, 16>(oM + id * 64, mx);
        es::barrier();
        mx = es::slm_block_load<float, 16>(oM);
#pragma unroll
        for (int k = 1; k < kTh; ++k) mx = es::max<float>(mx, es::slm_block_load<float, 16>(oM + k * 64));
        es::simd<float, 16> sum = 0.f;
        es::simd<float, 256> R[2], P[2];   // the two 16-row blocks, [row][head] and [head][row]
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                es::simd<float, 16> v = S[m].template select<16, 1>(i * 16), e = es::exp(v - mx);
                e.merge(es::simd<float, 16>(0.f), v <= kLow);
                sum += e;
                R[m >> 1].template select<16, 1>(((m & 1) * 8 + i) * 16) = e;
            }
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int h = 0; h < 16; ++h) P[k].template select<16, 1>(h * 16) = R[k].template select<16, 16>(h);
        es::slm_block_store<float, 16>(oS + id * 64, sum);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int at = oP + (wn ? id * 2 + k : 8 + (id - 4) * 2 + k) * 1024;
            if (wn) put_p<bf>(P[k], at); else put_p<hf>(P[k], at);
        }
        es::barrier();
        if (id >= 16) return;
        // the sums: 32 columns of every head
        const int c0 = id * 32;
        es::simd<float, 128> O[2][2];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int c = 0; c < 2; ++c) O[a][c] = 0.f;
        for (int b = 0; b * 16 < nw; b += 2) {
            es::simd<uint16_t, 512> L[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) L[k] = es::load_2d<uint16_t, 16, 16, 2, false, true>(wb, 2 * D - 1, nw - 1, 2 * D - 1, c0, (b + k) * 16);
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    es::simd<bf, 256> p = slmx<bf>(oP + (b + k) * 1024 + x * 512);
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        es::simd<uint16_t, 256> l = L[k].template select<256, 1>(c * 256);
                        es::simd<bf, 256> lb = l.template bit_cast_view<bf>();
#pragma unroll
                        for (int a = 0; a < 2; ++a) O[a][c] = mad<bf>(O[a][c], lb, p.template select<128, 1>(a * 128));
                    }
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
                es::simd<uint32_t, 64> aos;   // row r's four words side by side
#pragma unroll
                for (int r = 0; r < 16; ++r) aos.template select<4, 1>(r * 4) = cw[k].template select<4, 16>(r);
                auto by = aos.template bit_cast_view<uint8_t>();
                es::simd<uint16_t, 32> s8;
                es::simd<uint32_t, 16> sv = sw[k] >> (8 * ((id * 2) & 3));
                s8.template select<16, 1>(0) = es::simd<uint16_t, 16>(sv & 255u);
                s8.template select<16, 1>(16) = es::simd<uint16_t, 16>((sv >> 8) & 255u);
                es::simd<hf, 32> sc = e4m3<32>(s8);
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
                    es::simd<hf, 256> p = slmx<hf>(oP + (8 + b + k) * 1024 + x * 512);
#pragma unroll
                    for (int c = 0; c < 2; ++c)
#pragma unroll
                        for (int a = 0; a < 2; ++a) O[a][c] = mad<hf>(O[a][c], B[c], p.template select<128, 1>(a * 128));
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
}  // namespace sax

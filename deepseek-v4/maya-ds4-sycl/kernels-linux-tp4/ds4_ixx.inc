// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_ixx.inc - the index search's scores on the matrix units (DS4_IX_X=1): 32 heads of 128, packed E2M1 keys (80 bytes a row)
// A group holds one query's 32 heads in shared memory as FP16 (ready for dpas) and a table byte -> two FP16 values.
// A thread takes 32 keys at a time: unpacks 16 values of each once, multiplies them by all 32 heads (FP32 sums, exact for
// these few-bit values), then relu and the heads' weighted sum in the order index_score_kernel adds them.
namespace ixx {
namespace es = sycl::ext::intel::esimd;
namespace xm = sycl::ext::intel::esimd::xmx;
constexpr int kRB = 80, kTh = 16, kKeys = 32;
inline int lesser(int a, int b) { return a < b ? a : b; }
inline void rows_e(const Rows& r, int t, int& n, int& k) {   // rows_at without sycl::min (an ESIMD kernel cannot call it)
    if (r.dwm != 0 && r.dw != nullptr && r.dw->act != 0) {
        const int nn = (int) (((long long) r.dw->p0 + t + 1) / r.R), c = dw_cand(r.dw)[r.dw_il * kWin + t];
        switch (r.dwm) {
        case 1: n = nn, k = lesser(r.kcap, nn); break;
        case 2: n = nn, k = c; break;
        case 3: n = c * r.blk, k = lesser(r.kcap, nn); break;
        case 4: n = nn, k = r.ccap; break;
        default: n = (nn + r.blk - 1) / r.blk, k = r.ccap; break;
        }
        return;
    }
    if (r.gen == 0) { n = r.n[t]; k = r.k[t]; return; }
    const int nn = (int) ((r.p0 + t + 1) / r.R), cb = lesser(r.ccap, (nn + r.blk - 1) / r.blk);
    switch (r.gen) {
    case 1: n = nn, k = lesser(r.kcap, nn); break;
    case 2: n = nn, k = cb; break;
    case 3: n = cb * r.blk, k = lesser(r.kcap, nn); break;
    default: n = (nn + r.blk - 1) / r.blk, k = r.kcap; break;
    }
}
inline void score(const float* q, const float* w, const uint8_t* k, int T, int n, const int* cand, int cand_stride,
                  Rows lim, float* out, long long out_stride, dpct::queue_ptr s) {
    const int nt = (n + kKeys - 1) / kKeys, C = nt > 1024 ? 4 : 1, G = (nt + kTh * C - 1) / (kTh * C);
    s->parallel_for(sycl::nd_range<1>((size_t) T * G * kTh, kTh),
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<8192 + 1024>();
        const int gi = (int) it.get_group(0), id = (int) it.get_local_id(0), t = gi / G;
        {   // the query: slice id / 2 (16 values), heads (id & 1) * 16 ..
            const float* qp = q + ((size_t) t * 32 + (id & 1) * 16) * 128 + (id >> 1) * 16;
            es::simd<sycl::half, 256> Q;
#pragma unroll
            for (int h = 0; h < 16; ++h)
                Q.template select<16, 1>(h * 16) = es::simd<sycl::half, 16>(es::block_load<float, 16>(qp + h * 128, es::properties{es::alignment<4>}));
            auto Q32 = Q.template bit_cast_view<uint32_t>();
            es::simd<uint32_t, 128> B;
#pragma unroll
            for (int d = 0; d < 8; ++d) B.template select<16, 1>(d * 16) = Q32.template select<16, 8>(d);
            es::slm_block_store<uint32_t, 128>(id * 512, B);
            // the table: 16 bytes' two values
            es::simd<uint32_t, 16> b(id * 16, 1), o = 0u;
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                es::simd<uint32_t, 16> c = (b >> (4 * x)) & 15u, m = (c & 7u) << 2;
                es::simd<uint32_t, 16> v2 = (es::simd<uint32_t, 16>(0xC8643210u) >> m) & 15u;   // twice the value
                es::simd<sycl::half, 16> f = es::simd<float, 16>(v2) * 0.5f;
                es::simd<uint32_t, 16> fb = es::simd<uint32_t, 16>(f.template bit_cast_view<uint16_t>()) | ((c & 8u) << 12);
                o |= fb << (16 * x);
            }
            es::slm_block_store<uint32_t, 16>(8192 + id * 64, o);
        }
        es::barrier();
        int ln, lk;
        rows_e(lim, t, ln, lk);
        const es::simd<float, 32> W = es::block_load<float, 32>(w + (size_t) t * 64, es::properties{es::alignment<4>});
        float* o = out + (long long) t * out_stride;
        for (int c = 0; c < C; ++c) {
            const int tile = ((gi % G) * C + c) * kTh + id;
            if (tile >= nt) break;
            es::simd<uint8_t, kKeys * kRB> raw = (uint8_t) 0;
            es::simd<int, 4> bp;   // the four runs of 8 keys: their first position, or past the end
            if (cand != nullptr) {
                bp = es::block_load<int, 4>(cand + (size_t) t * cand_stride + tile * 4, es::properties{es::alignment<4>}) * 8;
                bp.merge(es::simd<int, 4>(0x7ffffff0), es::simd<int, 4>(tile * 4, 1) >= lk);
            } else
                bp = es::simd<int, 4>(tile * kKeys, 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = bp[j];
                if (p < ln) {
                    es::simd<uint32_t, 160> rr;
#pragma unroll
                    for (int u = 0; u < 5; ++u)
                        rr.template select<32, 1>(u * 32) = es::block_load<uint32_t, 32>((const uint32_t*) (k + (size_t) p * kRB) + u * 32, es::properties{es::alignment<16>});
                    raw.template select<640, 1>(j * 640) = rr.template bit_cast_view<uint8_t>();
                }
            }
            es::simd<float, 128> acc[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int m = 0; m < 4; ++m) acc[h][m] = 0.f;
            for (int x = 0; x < 8; ++x) {   // 16 values of each key
                es::simd<sycl::half, 256> B[2];
                B[0].template bit_cast_view<uint32_t>() = es::slm_block_load<uint32_t, 128>(x * 1024);
                B[1].template bit_cast_view<uint32_t>() = es::slm_block_load<uint32_t, 128>(x * 1024 + 512);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    es::simd<sycl::half, 128> A;
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        es::simd<uint32_t, 32> ix; es::simd<uint32_t, 4> sb;
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int at = (m * 8 + u * 4 + r) * kRB;
                            ix.template select<8, 1>(r * 8) = raw.template select<8, 1>(at + x * 8);
                            sb[r] = raw[at + 64 + (x >> 1)];
                        }
                        es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32>(ix * 4u + 8192u);
                        es::simd<uint32_t, 4> sbs = sb << 23;
                        es::simd<sycl::half, 4> sc = es::simd<float, 4>(sbs.template bit_cast_view<float>());
                        auto gh = g.template bit_cast_view<sycl::half>();
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const sycl::half sr = sc[r];
                            A.template select<16, 1>((u * 4 + r) * 16) = gh.template select<16, 1>(r * 16) * sr;
                        }
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) acc[h][m] = xm::dpas<8, 8, float, float, sycl::half, sycl::half>(acc[h][m], B[h], A);
                }
            }
            es::simd<float, kKeys> S = 0.f;
#pragma unroll
            for (int h = 0; h < 32; ++h) {
                es::simd<float, kKeys> a;
#pragma unroll
                for (int m = 0; m < 4; ++m) a.template select<8, 1>(m * 8) = acc[h >> 4][m].template select<8, 16>(h & 15);
                a = es::max<float>(a, 0.f);
                const float wh = W[h];
                S = IXX_ADD(S, a, wh);
            }
            es::simd<int, kKeys> pos(0, 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) { const int p = bp[j]; pos.template select<8, 1>(j * 8) = es::simd<int, 8>(p, 1); }
            S.merge(es::simd<float, kKeys>(-INFINITY), pos >= ln);
            es::block_store<float, kKeys>(o + tile * kKeys, S, es::properties{es::alignment<4>});
        }
    });
}
}  // namespace ixx

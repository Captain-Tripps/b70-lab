// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_ixp.inc - the top k of a long row in one job (DS4_IX_P=1): topk_kernel's picks in its order (those above the k-th
// value in position order, then the first of its ties in position order).  A group a row, a thread a stretch of the row:
// range, 2048 even bins, the k-th's bin collected and ranked, counts, picks - five passes, a barrier or two each.
namespace ixp {
namespace es = sycl::ext::intel::esimd;
constexpr int kTh = 64, kBins = 2048, kCap = 2048;
constexpr int oHist = 0, oList = kBins * 4, oA = oList + (kCap + 64) * 4, oB = oA + kTh * 4, oS = oB + kTh * 4, kSlm = oS + 64;
SYCL_ESIMD_FUNCTION inline void put1(int at, float v) { es::slm_scalar_store<float>(at, v); }
SYCL_ESIMD_FUNCTION inline void puti(int at, int v) { es::slm_scalar_store<int>(at, v); }
inline void pick(const float* vals, long long stride, int T, Rows r, const int* cand, int cand_stride, int blk, int* out,
                 int out_stride, dpct::queue_ptr s) {
    s->parallel_for(sycl::nd_range<1>((size_t) T * kTh, kTh), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const int t = (int) it.get_group(0), id = (int) it.get_local_id(0);
        int n, k;
        ixx::rows_e(r, t, n, k);
        if (n <= 0) return;
        const float* v = vals + (long long) t * stride;
        int* o = out + (size_t) t * out_stride;
        const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
        auto pos_of = [=](int i) SYCL_ESIMD_FUNCTION { return cd != nullptr ? cd[i / blk] * blk + i % blk : i; };
        const int S = ((n + kTh - 1) / kTh + 63) / 64 * 64, lo = ixx::lesser(id * S, n), hi = ixx::lesser(lo + S, n);
        if (k >= n) {
            for (int i = lo; i < hi; ++i) o[i] = pos_of(i);
            return;
        }
        const es::simd<int, 64> iota(0, 1);
        constexpr float kBig = 3.0e38f;
        auto range = [&](float bl, float bh, float& mn, float& mx) SYCL_ESIMD_FUNCTION {   // the finite values in [bl, bh]: their least and largest
            es::simd<float, 64> a = kBig, b = -kBig;
            for (int i = lo; i < hi; i += 64) {
                es::simd<float, 64> x = es::block_load<float, 64>(v + i, es::properties{es::alignment<4>});
                es::simd_mask<64> m = (iota < hi - i) & (x >= bl) & (x <= bh);
                a.merge(es::min<float>(a, x), m);
                b.merge(es::max<float>(b, x), m);
            }
            put1(oA + id * 4, es::hmin<float>(a)); put1(oB + id * 4, es::hmax<float>(b));
            es::barrier();
            es::simd<float, 64> p = es::slm_block_load<float, 64>(oA), q = es::slm_block_load<float, 64>(oB);
            mn = es::hmin<float>(p); mx = es::hmax<float>(q);
            es::barrier();
        };
        float bl = -kBig, bh = kBig, mn, mx, thr = 0.f;
        int above = 0;      // values above the range
        bool done = false;
        for (int round = 0; round < 8 && !done; ++round) {
            range(bl, bh, mn, mx);
            if (!(mx > mn)) { thr = mx; done = true; break; }
            if (round == 0) {   // (values past every finite one: a pinned block's +inf)
                int c = 0;
                for (int i = lo; i < hi; i += 64) {
                    es::simd<float, 64> x = es::block_load<float, 64>(v + i, es::properties{es::alignment<4>});
                    es::simd_mask<64> m = (iota < hi - i) & (x > mx);
                    if (m.any()) c += es::reduce<int>(es::simd<int, 64>(m), std::plus<>());
                }
                puti(oA + id * 4, c);
                es::barrier();
                above = es::reduce<int>(es::simd<int, 64>(es::slm_block_load<int, 64>(oA)), std::plus<>());
                es::barrier();
            }
            const float sc = (float) (kBins - 1) / (mx - mn);
            auto bin = [&](es::simd<float, 64> x) SYCL_ESIMD_FUNCTION {   // (never falls as x falls: rounding keeps the order)
                es::simd<float, 64> f = es::min<float>((mx - x) * sc, (float) (kBins - 1));
                return es::simd<uint32_t, 64>(es::max<float>(f, 0.f));
            };
            es::slm_block_store<uint32_t, 32>(oHist + id * 128, es::simd<uint32_t, 32>(0u));
            es::barrier();
            for (int i = lo; i < hi; i += 64) {
                es::simd<float, 64> x = es::block_load<float, 64>(v + i, es::properties{es::alignment<4>});
                es::simd<uint32_t, 64> b = bin(x) * 4u;
                es::simd_mask<64> m = (iota < hi - i) & (x >= mn) & (x <= mx);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    es::simd_mask<16> mu = m.template select<16, 1>(u * 16);
                    es::slm_atomic_update<es::atomic_op::inc, uint32_t, 16>(b.template select<16, 1>(u * 16), mu);
                }
            }
            es::barrier();
            puti(oA + id * 4, (int) es::reduce<uint32_t>(es::simd<uint32_t, 32>(es::slm_block_load<uint32_t, 32>(oHist + id * 128)), std::plus<>()));
            es::barrier();
            es::simd<int, 64> part = es::slm_block_load<int, 64>(oA);
            int c = above, g = 0;
            while (g < 63 && c + part[g] < k) c += part[g], ++g;
            es::simd<uint32_t, 32> hb = es::slm_block_load<uint32_t, 32>(oHist + g * 128);
            int e = 0;
            while (e < 31 && c + (int) hb[e] < k) c += (int) hb[e], ++e;
            const uint32_t B = (uint32_t) (g * 32 + e);
            const int h = (int) hb[e];
            above = c;
            if (h > kCap) {   // (too many in one bin: again, over that bin's own range)
                float a = kBig, z = -kBig;
                es::simd<float, 64> av = kBig, zv = -kBig;
                for (int i = lo; i < hi; i += 64) {
                    es::simd<float, 64> x = es::block_load<float, 64>(v + i, es::properties{es::alignment<4>});
                    es::simd_mask<64> m = (iota < hi - i) & (x >= mn) & (x <= mx) & (bin(x) == B);
                    av.merge(es::min<float>(av, x), m);
                    zv.merge(es::max<float>(zv, x), m);
                }
                es::barrier();
                put1(oA + id * 4, es::hmin<float>(av)); put1(oB + id * 4, es::hmax<float>(zv));
                es::barrier();
                a = es::hmin<float>(es::simd<float, 64>(es::slm_block_load<float, 64>(oA)));
                z = es::hmax<float>(es::simd<float, 64>(es::slm_block_load<float, 64>(oB)));
                es::barrier();
                bl = a; bh = z;
                continue;
            }
            // the bin's values into the list, in any order; then each one's rank
            if (id == 0) puti(oS, 0);
            es::barrier();
            for (int i = lo; i < hi; i += 64) {
                es::simd<float, 64> x = es::block_load<float, 64>(v + i, es::properties{es::alignment<4>});
                es::simd_mask<64> m = (iota < hi - i) & (x >= mn) & (x <= mx) & (bin(x) == B);
                if (m.any()) {
                    const int cm = es::reduce<int>(es::simd<int, 64>(m), std::plus<>());
                    es::simd<uint32_t, 1> at = es::slm_atomic_update<es::atomic_op::add, uint32_t, 1>(es::simd<uint32_t, 1>(oS), es::simd<uint32_t, 1>(cm));
                    int w = (int) at[0];
                    for (int j = 0; j < 64; ++j) if (m[j]) put1(oList + w++ * 4, x[j]);
                }
            }
            es::barrier();
            const int need = k - above;   // the bin's need-th largest
            for (int j = id; j < h; j += kTh) {
                const float y = es::slm_scalar_load<float>(oList + j * 4);
                int gt = 0, eq = 0;
                for (int i = 0; i < h; i += 64) {
                    es::simd<float, 64> x = es::slm_block_load<float, 64>(oList + i * 4);
                    es::simd_mask<64> in = iota < h - i;
                    gt += es::reduce<int>(es::simd<int, 64>((x > y) & in), std::plus<>());
                    eq += es::reduce<int>(es::simd<int, 64>((x == y) & in), std::plus<>());
                }
                if (gt < need && gt + eq >= need) { put1(oS + 4, y); puti(oS + 8, gt); }   // (its ties write the same)
            }
            es::barrier();
            thr = es::slm_scalar_load<float>(oS + 4);
            above += es::slm_scalar_load<int>(oS + 8);
            es::barrier();
            done = true;
        }
        // counts a thread, then the picks to their places
        int cg = 0, ce = 0;
        for (int i = lo; i < hi; i += 64) {
            es::simd<float, 64> x = es::block_load<float, 64>(v + i, es::properties{es::alignment<4>});
            es::simd_mask<64> in = iota < hi - i, a = (x >= thr) & in;
            if (a.any()) {
                cg += es::reduce<int>(es::simd<int, 64>((x > thr) & in), std::plus<>());
                ce += es::reduce<int>(es::simd<int, 64>((x == thr) & in), std::plus<>());
            }
        }
        puti(oA + id * 4, cg); puti(oB + id * 4, ce);
        es::barrier();
        es::simd<int, 64> ga = es::slm_block_load<int, 64>(oA), ea = es::slm_block_load<int, 64>(oB);
        const es::simd<int, 64> bf = es::simd<int, 64>(iota < id);
        int pg = es::reduce<int>(ga * bf, std::plus<>());
        int pe = es::reduce<int>(ga, std::plus<>()) + es::reduce<int>(ea * bf, std::plus<>());
        if (cg == 0 && (ce == 0 || pe >= k)) return;
        for (int i = lo; i < hi; i += 64) {
            es::simd<float, 64> x = es::block_load<float, 64>(v + i, es::properties{es::alignment<4>});
            es::simd_mask<64> a = (x >= thr) & (iota < hi - i);
            if (a.any())
                for (int j = 0; j < 64; ++j)
                    if (a[j]) {
                        const float y = x[j];
                        if (y > thr) o[pg++] = pos_of(i + j);
                        else if (pe < k) o[pe++] = pos_of(i + j);
                    }
        }
    });
}
}  // namespace ixp

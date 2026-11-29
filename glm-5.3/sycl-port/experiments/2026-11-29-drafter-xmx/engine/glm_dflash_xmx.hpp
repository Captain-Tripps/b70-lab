// src/core/glm_dflash_xmx.hpp - the DFlash2 drafter's Q8_0 products on Xe2's int8 matrix engine
// (STRATA_GLM_DFLASH_XMX=1, GlmDflash only).
//
// The drafter multiplies dense Q8_0 matrices by up to 8 activation columns (a draft block) or 16 (an injection's
// chunk).  On the B70 the dp4a kernel reads those at ~300-350 GB/s; an int8 joint_matrix (8 x 16 x 32) per Q8_0
// block reads them at ~540-580 (b70-lab glm-5.3/sycl-port/experiments/2026-11-29-drafter-xmx).  The matrix loads
// need their own layouts, so:
//   - weights: each Q8_0 matrix is repacked once at load into 32 x 16 VNNI tiles (tile (g, kb) = rows g*16 .. +15,
//     inputs kb*32 .. +31; byte (k/4)*64 + n*4 + k%4 = W[g*16 + n][kb*32 + k]) followed by the tiles' scales as
//     half [g][kb][16] - the same 34 bytes per 32 weights as Q8_0;
//   - activations: per column, int8 q[K] then float d[K/32] - the same 36 bytes per 32 values as q8_1, so the
//     drafter's q8_1 buffers and column strides hold it unchanged.
// The float sums run in a different order from the dp4a kernel's: a drafter's sums only move its acceptance rate,
// the target verifies every draft.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::dflash_xmx {

namespace jm = sycl::ext::oneapi::experimental::matrix;
namespace jx = sycl::ext::intel::experimental::matrix;   // joint_matrix_apply with (element, row, col)

constexpr int kTM = 8, kTN = 16, kTK = 32, kSG = 16;
constexpr int kKS = 8;          // sub-groups splitting K in a work-group (within ~3% of each shape's best on the B70)
constexpr int kMaxJobs = 8;

/// Whether an n_in x n_out Q8_0 matrix takes the tile layout.
inline bool packable(int64_t n_in, int64_t n_out) { return n_in > 0 && n_out > 0 && n_in % kTK == 0 && n_out % kTN == 0; }

/// Q8_0 rows (n_out rows of n_in / 32 blocks: half d, int8 qs[32]) -> the tile layout, host side, same size.
inline void repack_q8_0(const uint8_t* src, uint8_t* dst, int n_in, int n_out) {
    const int nkb = n_in / kTK, ng = n_out / kTN;
    uint8_t* tiles = dst;
    uint8_t* sc = dst + (size_t) n_out * (size_t) n_in;
    for (int g = 0; g < ng; ++g)
        for (int kb = 0; kb < nkb; ++kb) {
            const size_t t = (size_t) g * nkb + kb;
            uint8_t* tp = tiles + t * (kTK * kTN);
            for (int n = 0; n < kTN; ++n) {
                const uint8_t* b = src + ((size_t) (g * kTN + n) * nkb + kb) * 34;
                std::memcpy(sc + (t * kTN + n) * 2, b, 2);
                for (int k = 0; k < kTK; ++k) tp[(k / 4) * 64 + n * 4 + (k % 4)] = b[2 + k];
            }
        }
}

/// The dense activations of ncol contiguous float rows of K values (x + c * K): column c at xq + c * K / 32 * 36
/// bytes, int8 q[K] then float d[K / 32].  d = max |x| / 127 of each 32 values, q = round(x / d) - q8_1's rounding.
inline void quantize_dense(const float* x, void* xq, int ncol, int K, sycl::queue& q) {
    const int nkb = K / kTK;
    const size_t nblk = (size_t) ncol * (size_t) nkb;
    const size_t wg = 256, n = (nblk * 32 + wg - 1) / wg * wg;
    q.parallel_for(sycl::nd_range<1>(n, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t b = it.get_global_id(0) / 32;   // one sub-group a block: b is uniform across it
        if (b >= nblk) return;
        const sycl::sub_group sg = it.get_sub_group();
        const int l = (int) sg.get_local_linear_id();
        const int c = (int) (b / (size_t) nkb), kb = (int) (b % (size_t) nkb);
        const float v = x[(size_t) c * K + (size_t) kb * kTK + l];
        const float amax = sycl::reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
        const float d = amax / 127.0f;
        const int8_t qv = amax == 0.0f ? (int8_t) 0 : (int8_t) sycl::round(v / d);
        uint8_t* col = (uint8_t*) xq + (size_t) c * nkb * 36;
        ((int8_t*) col)[(size_t) kb * kTK + l] = qv;
        if (l == 0) ((float*) (col + K))[kb] = d;
    });
}

/// One product: y[c * y_cs + r] = alpha * (W_r . x_c) + (bias ? bias[r] : 0), r < n_out, c < ncol.
struct Job {
    const uint8_t* w = nullptr;   // the tile layout
    const uint8_t* xq = nullptr;  // the dense activations, column c at xq + c * xq_cs bytes (xq_cs >= K / 32 * 36)
    float* y = nullptr;
    const float* bias = nullptr;
    float alpha = 1.0f;
    int n_in = 0, n_out = 0, ncol = 1;
    int64_t xq_cs = 0, y_cs = 0;
};
struct Batch {
    Job j[kMaxJobs];
    int end[kMaxJobs];   // work-groups through job i (inclusive prefix sum)
    int n = 0;
    const int* skip = nullptr;   // glmf::set_skip's flag of the calling thread (non-zero: do nothing)
};

// One work-group = 16 output rows x 8 columns of one job; kKS sub-groups of 16 split its K blocks.  A tile of
// columns [c0, c0 + 8): the last of a job with ncol > 8 and ncol % 8 != 0 starts at ncol - 8 (overlapping the one
// before, storing only its own columns) so it never reads past the job's columns; ncol < 8 reads 8 columns from c0
// (the extra rows only feed their own unstored outputs - the caller's buffers hold 8).
inline void mv_kernel(const Batch& B, const sycl::nd_item<1>& it, float* red) {
    if (B.skip != nullptr && *B.skip) return;
    const int wg = (int) it.get_group(0);
    int ji = 0;
    while (ji < B.n - 1 && wg >= B.end[ji]) ++ji;
    const Job& J = B.j[ji];
    const int local = wg - (ji == 0 ? 0 : B.end[ji - 1]);
    const int ngr = J.n_out / kTN, g = local % ngr, ct = local / ngr;
    const int nkb = J.n_in / kTK;
    const int c_lo = ct * kTM;                                                // first column this tile stores
    const int c0 = J.ncol > kTM && c_lo + kTM > J.ncol ? J.ncol - kTM : c_lo;   // first column it reads
    sycl::sub_group sg = it.get_sub_group();
    const int ks = (int) sg.get_group_linear_id();
    const int lane = (int) sg.get_local_linear_id();
    const int kb0 = (int) ((int64_t) nkb * ks / kKS), kb1 = (int) ((int64_t) nkb * (ks + 1) / kKS);
    const int8_t* xa = (const int8_t*) (J.xq + (size_t) c0 * J.xq_cs);
    const float* dx = (const float*) (J.xq + (size_t) c0 * J.xq_cs + J.n_in);   // row r's d at dx + r * xq_cs / 4
    const size_t dxs = (size_t) J.xq_cs / sizeof(float);
    const int8_t* wp = (const int8_t*) J.w;
    const sycl::half* ws = (const sycl::half*) (J.w + (size_t) J.n_out * J.n_in);
    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, kTM, kTK, jm::layout::row_major> ta;
    jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, kTK, kTN, jm::layout::ext_intel_packed> tb;
    jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, kTM, kTN> tc;
    float acc[kTM];
#pragma unroll
    for (int e = 0; e < kTM; ++e) acc[e] = 0.0f;
    const size_t gb = (size_t) g * nkb;
    const auto gp = [](const int8_t* p) {
        return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
    };
    for (int kb = kb0; kb < kb1; ++kb) {
        jm::joint_matrix_load(sg, ta, gp(xa + (size_t) kb * kTK), (size_t) J.xq_cs);
        jm::joint_matrix_load(sg, tb, gp(wp + (gb + kb) * (kTK * kTN)), kTN * 4);
        jm::joint_matrix_fill(sg, tc, 0);
        jm::joint_matrix_mad(sg, tc, ta, tb, tc);
        const float dw = (float) ws[(gb + kb) * kTN + lane];   // the accumulator's column is the lane
        int i = 0;
        jx::joint_matrix_apply(sg, tc, [&](int32_t& v, size_t row, size_t) {
            acc[i++] += (float) v * (dx[row * dxs + kb] * dw);
        });
    }
    int i = 0;
    jx::joint_matrix_apply(sg, tc, [&](int32_t&, size_t row, size_t col) {
        red[ks * kTM * kTN + row * kTN + col] = acc[i++];
    });
    sycl::group_barrier(it.get_group());
    if (ks == 0)
        for (int e = lane; e < kTM * kTN; e += kSG) {
            const int c = c0 + e / kTN, r = g * kTN + e % kTN;
            if (c < c_lo || c >= J.ncol) continue;
            float s = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < kKS; ++k2) s += red[k2 * kTM * kTN + e];
            J.y[(size_t) c * J.y_cs + r] = J.alpha * s + (J.bias != nullptr ? J.bias[r] : 0.0f);
        }
}

/// Up to kMaxJobs independent products in one launch.  Each job: n_in % 32 == 0, n_out % 16 == 0, 1 <= ncol; w in the
/// tile layout and xq dense, both 64-byte aligned, xq_cs a multiple of 64.
inline void mv(const Job* jobs, int n, const int* skip, sycl::queue& q) {
    if (n <= 0) return;
    Batch B;
    int acc = 0;
    for (int i = 0; i < n; ++i) {
        B.j[i] = jobs[i];
        acc += (jobs[i].n_out / kTN) * ((jobs[i].ncol + kTM - 1) / kTM);
        B.end[i] = acc;
    }
    B.n = n;
    B.skip = skip;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kKS * kTM * kTN), h);
        h.parallel_for(sycl::nd_range<1>((size_t) acc * kKS * kSG, (size_t) kKS * kSG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
            mv_kernel(B, it, &red[0]);
        });
    });
}

}  // namespace strata::dflash_xmx

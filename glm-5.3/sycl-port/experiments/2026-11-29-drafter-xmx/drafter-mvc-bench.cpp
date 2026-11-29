// drafter-mvc-bench.cpp - the DFlash2 drafter's 8-column Q8_0 products on one B70: the live dp4a kernel
// (mvc_kernel_t<8, 8, R = 2> of src/kernels/cuda/glm_fast.dp.cpp, copied with its lane / k stepping) against an int8
// XMX kernel (joint_matrix 8x16x32, sub-group 16). Weights are rotated over enough copies to exceed the L2, so the
// numbers are DRAM-bound like the engine's. Output: one line per (shape, kernel) with median us, GB/s, rel err.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <dpct/dpct.hpp>
#ifdef REAL_MV
#include <strata/kernels/glm_fast.hpp>   // the engine's glmf::mv, linked from the live tree's maya_all.lib
#endif
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct fx_q8_0 { sycl::half d; int8_t qs[32]; };          // 34 bytes, 2-byte aligned
struct fx_q8_1 { sycl::half2 ds; int8_t qs[32]; };        // 36 bytes
static_assert(sizeof(fx_q8_0) == 34 && sizeof(fx_q8_1) == 36, "ggml block sizes");

static inline int get_int_b2(const void* x, const int& i32) {   // glm_fast.dp.cpp:227
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}

// ---- baseline: mvc_kernel_t<8, NC = 8, R = 2>, one warp of 32 per R rows, 8 warps a 256 work-group ---------------
template <int NC, int R>
static sycl::event launch_dp4a(sycl::queue& q, const uint8_t* W, const fx_q8_1* X, float* Y, int N, int K) {
    constexpr int MV_ROWS = 8, qk = 32, ipb = 4, step = 2;
    const int rows_per_blk = MV_ROWS * R;
    const int blocks = (N + rows_per_blk - 1) / rows_per_blk;
    const size_t rb = (size_t) (K / 32) * sizeof(fx_q8_0);
    const int64_t xcs = (int64_t) (K / 32) * sizeof(fx_q8_1);
    return q.parallel_for(sycl::nd_range<1>((size_t) blocks * 256, 256),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int bid = (int) it.get_group(0);
        const int row0 = (bid * MV_ROWS + ((int) it.get_local_id(0) >> 5)) * R;
        const int lane = (int) it.get_local_id(0) & 31;
        if (row0 >= N) return;
        const uint8_t* w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = W + (size_t) sycl::min(row0 + r, N - 1) * rb;
        const uint8_t* xc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) xc[c] = (const uint8_t*) X + (int64_t) c * xcs;
        float s[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
        const int nk = (K / qk) * ipb;
        for (int k = lane; k < nk; k += 32) {
            const int kbx = k / ipb, iqs = step * (k % ipb);
            int v[R][2];
            float d[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const fx_q8_0* bw = (const fx_q8_0*) w[r] + kbx;
                v[r][0] = get_int_b2(bw->qs, iqs);
                v[r][1] = get_int_b2(bw->qs, iqs + 1);
                d[r] = (float) bw->d;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const fx_q8_1* bx = (const fx_q8_1*) xc[c] + kbx;
                const int u0 = ((const int*) bx->qs)[iqs], u1 = ((const int*) bx->qs)[iqs + 1];
                const float d8 = bx->ds[0];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int sumi = 0;
                    sumi = dpct::dp4a(v[r][0], u0, sumi);
                    sumi = dpct::dp4a(v[r][1], u1, sumi);
                    s[r][c] += d[r] * d8 * float(sumi);
                }
            }
        }
        sycl::sub_group sg = it.get_sub_group();
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = sycl::reduce_over_group(sg, s[r][c], sycl::plus<float>());
                if (lane == 0 && row0 + r < N) Y[(size_t) c * N + row0 + r] = v;
            }
    });
}

// ---- XMX: Y^T[8 x N] = X[8 x K] * W^T[K x N] ------------------------------------------------------------------------
// One work-group per 16 output rows (a tile's N); KS sub-groups of 16 split the K blocks. Each sub-group runs U int8
// dpas (8x16x32) per step, one per Q8_0 block, scales each int32 tile by d_x[row] * d_w[col] into a private float
// accumulator, and the KS partials are summed in SLM. A is a dense int8 [8][K] copy of the q8_1 columns (the engine's
// quantize step can write it so); dx is [8][K/32] float; B is VNNI-packed 32x16 int8 tiles [N/16][K/32][512] with
// their 16 scales [N/16][K/32][16] half.
namespace jm = sycl::ext::oneapi::experimental::matrix;
namespace jx = sycl::ext::intel::experimental::matrix;   // the (element, row, col) form of joint_matrix_apply
template <int KS, int U>
static sycl::event xmx_q8_0_nc8(sycl::queue& q, const int8_t* wp, const sycl::half* ws, const int8_t* xa,
                                const float* dx, float* y, int N, int K) {
    constexpr int TM = 8, TN = 16, TK = 32, SG = 16;
    const int nkb = K / 32, ngroups = N / TN;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(KS * TM * TN), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) ngroups, (size_t) KS * SG}, {1, (size_t) KS * SG}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int g = (int) it.get_group(0);
            const int ks = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int kb0 = (int) ((int64_t) nkb * ks / KS), kb1 = (int) ((int64_t) nkb * (ks + 1) / KS);
            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, TM, TK, jm::layout::row_major> ta[U];
            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, TK, TN, jm::layout::ext_intel_packed> tb[U];
            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, TM, TN> tc[U];
            float acc[TM];
#pragma unroll
            for (int e = 0; e < TM; ++e) acc[e] = 0.0f;
            const size_t gb = (size_t) g * nkb;
            auto gp = [](const int8_t* p) {
                return sycl::address_space_cast<sycl::access::address_space::global_space,
                                                sycl::access::decorated::no>(p);
            };
            int kb = kb0;
            for (; kb + U <= kb1; kb += U) {
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    jm::joint_matrix_load(sg, ta[u], gp(xa + (size_t) (kb + u) * TK), (size_t) K);
                    jm::joint_matrix_load(sg, tb[u], gp(wp + (gb + kb + u) * (TK * TN)), TN * 4);
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    jm::joint_matrix_fill(sg, tc[u], 0);
                    jm::joint_matrix_mad(sg, tc[u], ta[u], tb[u], tc[u]);
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const float dw = (float) ws[(gb + kb + u) * TN + lane];
                    int i = 0;
                    jx::joint_matrix_apply(sg, tc[u], [&](int32_t& v, size_t row, size_t) {
                        acc[i++] += (float) v * (dx[row * nkb + kb + u] * dw);
                    });
                }
            }
            for (; kb < kb1; ++kb) {
                jm::joint_matrix_load(sg, ta[0], gp(xa + (size_t) kb * TK), (size_t) K);
                jm::joint_matrix_load(sg, tb[0], gp(wp + (gb + kb) * (TK * TN)), TN * 4);
                jm::joint_matrix_fill(sg, tc[0], 0);
                jm::joint_matrix_mad(sg, tc[0], ta[0], tb[0], tc[0]);
                const float dw = (float) ws[(gb + kb) * TN + lane];
                int i = 0;
                jx::joint_matrix_apply(sg, tc[0], [&](int32_t& v, size_t row, size_t) {
                    acc[i++] += (float) v * (dx[row * nkb + kb] * dw);
                });
            }
            int i = 0;
            jx::joint_matrix_apply(sg, tc[0], [&](int32_t&, size_t row, size_t col) {
                red[ks * TM * TN + row * TN + col] = acc[i++];
            });
            sycl::group_barrier(it.get_group());
            if (ks == 0) {
                for (int e = lane; e < TM * TN; e += SG) {
                    float s = 0.0f;
                    for (int k2 = 0; k2 < KS; ++k2) s += red[k2 * TM * TN + e];
                    y[(size_t) (e / TN) * N + (size_t) g * TN + (e % TN)] = s;
                }
            }
        });
    });
}

// The same product read in place: A straight from the q8_1 blocks (row stride K/32 * 36 bytes, quants at +4), B as
// col_major straight from the Q8_0 rows (stride = a row's bytes, quants at +2), scales from the blocks. No repack and
// no second copy of the weights. Only 2- / 4-byte aligned, so the matrix loads may not get the 2D block path.
template <int KS>
static sycl::event xmx_inplace(sycl::queue& q, const uint8_t* W, const fx_q8_1* X, float* y, int N, int K) {
    constexpr int TM = 8, TN = 16, TK = 32, SG = 16;
    const int nkb = K / 32, ngroups = N / TN;
    const size_t rb = (size_t) nkb * sizeof(fx_q8_0), xr = (size_t) nkb * sizeof(fx_q8_1);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(KS * TM * TN), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) ngroups, (size_t) KS * SG}, {1, (size_t) KS * SG}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            sycl::sub_group sg = it.get_sub_group();
            const int g = (int) it.get_group(0);
            const int ks = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int kb0 = (int) ((int64_t) nkb * ks / KS), kb1 = (int) ((int64_t) nkb * (ks + 1) / KS);
            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, TM, TK, jm::layout::row_major> ta;
            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, TK, TN, jm::layout::col_major> tb;
            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, TM, TN> tc;
            float acc[TM];
#pragma unroll
            for (int e = 0; e < TM; ++e) acc[e] = 0.0f;
            const uint8_t* wg = W + (size_t) g * TN * rb;
            const uint8_t* wl = wg + (size_t) lane * rb;   // this lane's row, for its scale
            auto gp = [](const uint8_t* p) {
                return sycl::address_space_cast<sycl::access::address_space::global_space,
                                                sycl::access::decorated::no>((const int8_t*) p);
            };
            for (int kb = kb0; kb < kb1; ++kb) {
                jm::joint_matrix_load(sg, ta, gp((const uint8_t*) X + (size_t) kb * sizeof(fx_q8_1) + 4), xr);
                jm::joint_matrix_load(sg, tb, gp(wg + (size_t) kb * sizeof(fx_q8_0) + 2), rb);
                jm::joint_matrix_fill(sg, tc, 0);
                jm::joint_matrix_mad(sg, tc, ta, tb, tc);
                const float dw = (float) ((const fx_q8_0*) wl + kb)->d;
                int i = 0;
                jx::joint_matrix_apply(sg, tc, [&](int32_t& v, size_t row, size_t) {
                    acc[i++] += (float) v * ((float) X[row * nkb + kb].ds[0] * dw);
                });
            }
            int i = 0;
            jx::joint_matrix_apply(sg, tc, [&](int32_t&, size_t row, size_t col) {
                red[ks * TM * TN + row * TN + col] = acc[i++];
            });
            sycl::group_barrier(it.get_group());
            if (ks == 0) {
                for (int e = lane; e < TM * TN; e += SG) {
                    float s = 0.0f;
                    for (int k2 = 0; k2 < KS; ++k2) s += red[k2 * TM * TN + e];
                    y[(size_t) (e / TN) * N + (size_t) g * TN + (e % TN)] = s;
                }
            }
        });
    });
}

template <int U>
static sycl::event launch_xmx(sycl::queue& q, int ks, const int8_t* wp, const sycl::half* ws, const int8_t* xa,
                              const float* dx, float* y, int N, int K) {
    switch (ks) {
        case 2: return xmx_q8_0_nc8<2, U>(q, wp, ws, xa, dx, y, N, K);
        case 4: return xmx_q8_0_nc8<4, U>(q, wp, ws, xa, dx, y, N, K);
        case 8: return xmx_q8_0_nc8<8, U>(q, wp, ws, xa, dx, y, N, K);
        case 16: return xmx_q8_0_nc8<16, U>(q, wp, ws, xa, dx, y, N, K);
        default: return xmx_q8_0_nc8<32, U>(q, wp, ws, xa, dx, y, N, K);
    }
}

// ---- host ------------------------------------------------------------------------------------------------------------
static double ev_us(const sycl::event& e) {
    const uint64_t a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (double) (b - a) * 1e-3;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static double rel_err(const std::vector<float>& y, const std::vector<double>& ref) {
    double m = 0.0, e = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
        m = std::max(m, std::fabs(ref[i]));
        e = std::max(e, std::fabs((double) y[i] - ref[i]));
    }
    return m > 0 ? e / m : e;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 50;
    constexpr int NC = 8;
    sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}});
    printf("device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const int shapes[][2] = {{12288, 4096}, {24576, 4096}, {4096, 12288}, {4096, 4096}, {1024, 4096}};
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f);
    for (auto& sh : shapes) {
        const int N = sh[0], K = sh[1], nkb = K / 32;
        const size_t wbytes = (size_t) N * nkb * sizeof(fx_q8_0);
        const int copies = (int) std::min<size_t>(64, std::max<size_t>(2, (512ull << 20) / wbytes + 1));
        // weights (one random copy on the host, replicated on the device) and activations
        std::vector<fx_q8_0> hw((size_t) N * nkb);
        for (auto& b : hw) { b.d = sycl::half(sd(rng)); for (auto& v : b.qs) v = (int8_t) qd(rng); }
        std::vector<fx_q8_1> hx((size_t) NC * nkb);
        std::vector<int8_t> hxa((size_t) NC * K);
        std::vector<float> hdx((size_t) NC * nkb);
        for (int c = 0; c < NC; ++c)
            for (int kb = 0; kb < nkb; ++kb) {
                fx_q8_1& b = hx[(size_t) c * nkb + kb];
                const float d = sd(rng);
                int s = 0;
                for (int j = 0; j < 32; ++j) { b.qs[j] = (int8_t) qd(rng); s += b.qs[j]; hxa[(size_t) c * K + kb * 32 + j] = b.qs[j]; }
                b.ds = sycl::half2(sycl::half(d), sycl::half(d * s));
                hdx[(size_t) c * nkb + kb] = (float) b.ds[0];
            }
        // VNNI repack: tile (g, kb) is 32x16 int8 -> 8 rows of 64 bytes, element (k, n) at (k/4)*64 + n*4 + k%4
        const int ng = N / 16;
        std::vector<int8_t> hwp((size_t) ng * nkb * 512);
        std::vector<sycl::half> hws((size_t) ng * nkb * 16);
        for (int g = 0; g < ng; ++g)
            for (int kb = 0; kb < nkb; ++kb) {
                int8_t* t = &hwp[((size_t) g * nkb + kb) * 512];
                for (int n = 0; n < 16; ++n) {
                    const fx_q8_0& b = hw[(size_t) (g * 16 + n) * nkb + kb];
                    hws[((size_t) g * nkb + kb) * 16 + n] = b.d;
                    for (int k = 0; k < 32; ++k) t[(k / 4) * 64 + n * 4 + k % 4] = b.qs[k];
                }
            }
        // reference in double: y[c][n] = sum_kb d_w * d_x * sum_j w * x
        std::vector<double> ref((size_t) NC * N);
        for (int c = 0; c < NC; ++c)
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int kb = 0; kb < nkb; ++kb) {
                    const fx_q8_0& bw = hw[(size_t) n * nkb + kb];
                    const fx_q8_1& bx = hx[(size_t) c * nkb + kb];
                    int s = 0;
                    for (int j = 0; j < 32; ++j) s += bw.qs[j] * bx.qs[j];
                    acc += (double) (float) bw.d * (double) (float) bx.ds[0] * s;
                }
                ref[(size_t) c * N + n] = acc;
            }
        uint8_t* dW = sycl::malloc_device<uint8_t>(wbytes * copies, q);
        int8_t* dWp = sycl::malloc_device<int8_t>(hwp.size() * copies, q);
        sycl::half* dWs = sycl::malloc_device<sycl::half>(hws.size() * copies, q);
        fx_q8_1* dX = sycl::malloc_device<fx_q8_1>(hx.size(), q);
        int8_t* dXa = sycl::malloc_device<int8_t>(hxa.size(), q);
        float* dDx = sycl::malloc_device<float>(hdx.size(), q);
        float* dY = sycl::malloc_device<float>((size_t) NC * N, q);
        for (int c = 0; c < copies; ++c) {
            q.memcpy(dW + wbytes * c, hw.data(), wbytes);
            q.memcpy(dWp + hwp.size() * c, hwp.data(), hwp.size());
            q.memcpy(dWs + hws.size() * c, hws.data(), hws.size() * sizeof(sycl::half));
        }
        q.memcpy(dX, hx.data(), hx.size() * sizeof(fx_q8_1));
        q.memcpy(dXa, hxa.data(), hxa.size());
        q.memcpy(dDx, hdx.data(), hdx.size() * sizeof(float));
        q.wait();
        const double gb = (double) wbytes * 1e-9;   // weight bytes per product (activations are ~0.3 MB, in cache)
        std::vector<float> hy((size_t) NC * N);
        bool real = false;
        auto run = [&](const char* name, auto&& launch) {
            q.memset(dY, 0, hy.size() * sizeof(float)).wait();
            launch(0).wait();
            q.memcpy(hy.data(), dY, hy.size() * sizeof(float)).wait();
            const double err = rel_err(hy, ref);
            for (int w = 0; w < 5; ++w) launch(w % copies);
            q.wait();
            std::vector<double> t;   // per-launch device time (each read waits for that launch)
            if (!real)
                for (int i = 0; i < iters; ++i) t.push_back(ev_us(launch(i % copies)));
            q.wait();
            const double us = t.empty() ? 0.0 : median(t);
            // back-to-back launches on the in-order queue, host wall time per launch (the engine's case)
            const auto w0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) launch(i % copies);
            q.wait();
            const double wus =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - w0).count() / iters;
            printf("shape=%dx%d kernel=%s copies=%d ev_us=%.1f wall_us=%.1f gbs_wall=%.1f rel_err=%.2e\n", N, K,
                   name, copies, us, wus, gb / (wus * 1e-6), err);
            fflush(stdout);
        };
#ifdef REAL_MV
        real = true;   // glmf::mv returns no event: wall time only
        run("engine_mv", [&](int c) {
            strata::kernels::glmf::MvJob j{};
            j.w = dW + wbytes * c; j.xq = dX; j.y = dY; j.type = 8; j.n_in = K; j.n_out = N; j.ncol = NC;
            j.xq_cstride = (int64_t) nkb * sizeof(fx_q8_1); j.y_cstride = N;
            if (!strata::kernels::glmf::mv(&j, 1, &q)) { fprintf(stderr, "mv failed\n"); exit(1); }
            return sycl::event();
        });
        real = false;
#endif
        // (the dp4a replica above runs at ~123 GB/s against the engine kernel's 300-350: not used as a baseline)
        for (int ks : {4, 8, 16}) {
            if ((size_t) (N / 16) * ks > 16384 || nkb / ks < 4) continue;
            char nm[32];
            snprintf(nm, sizeof nm, "xmx_ks%d_u1", ks);
            run(nm, [&](int c) { return launch_xmx<1>(q, ks, dWp + hwp.size() * c, dWs + hws.size() * c, dXa, dDx, dY, N, K); });
            snprintf(nm, sizeof nm, "inplace_ks%d", ks);
            run(nm, [&](int c) {
                switch (ks) {
                    case 4: return xmx_inplace<4>(q, dW + wbytes * c, dX, dY, N, K);
                    case 8: return xmx_inplace<8>(q, dW + wbytes * c, dX, dY, N, K);
                    default: return xmx_inplace<16>(q, dW + wbytes * c, dX, dY, N, K);
                }
            });
        }
        sycl::free(dW, q); sycl::free(dWp, q); sycl::free(dWs, q); sycl::free(dX, q);
        sycl::free(dXa, q); sycl::free(dDx, q); sycl::free(dY, q);
    }
    return 0;
}

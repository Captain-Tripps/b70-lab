// xmx-eng-check.cpp - checks src/core/glm_dflash_xmx.hpp (the header the engine includes) before it goes in:
//   1. quantize_dense against a CPU copy of its rule (bytes and scales);
//   2. dflash_xmx::mv against a double reference from the same quantized values: every column count 1..16, a
//      padded y stride, alpha, bias, and a batch of three jobs (q / k / v) in one launch;
//   3. one drafter round's 5 layers of Q8_0 products (the drafter's shapes and order, 8 columns), engine path
//      (quantize_q8_1 + glmf::mv, linked from the live maya_all.lib) against quantize_dense + dflash_xmx::mv.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <strata/kernels/glm_fast.hpp>
#include "glm_dflash_xmx.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gf = strata::kernels::glmf;
namespace dx = strata::dflash_xmx;

static float h2f(uint16_t h) { return (float) sycl::bit_cast<sycl::half>(h); }

struct Mat {   // one Q8_0 matrix: host bytes (standard), device standard copy, device tile copy
    int n_in = 0, n_out = 0;
    std::vector<uint8_t> h;
    uint8_t *d_std = nullptr, *d_xmx = nullptr;
};
static Mat make(sycl::queue& q, std::mt19937& rng, int n_in, int n_out) {
    Mat m;
    m.n_in = n_in;
    m.n_out = n_out;
    const size_t bytes = (size_t) n_out * (n_in / 32) * 34;
    m.h.resize(bytes);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f);
    for (size_t b = 0; b < bytes / 34; ++b) {
        const uint16_t d = sycl::bit_cast<uint16_t>(sycl::half(sd(rng)));
        std::memcpy(&m.h[b * 34], &d, 2);
        for (int k = 0; k < 32; ++k) m.h[b * 34 + 2 + k] = (uint8_t) (int8_t) qd(rng);
    }
    std::vector<uint8_t> t(bytes);
    dx::repack_q8_0(m.h.data(), t.data(), n_in, n_out);
    m.d_std = sycl::malloc_device<uint8_t>(bytes, q);
    m.d_xmx = sycl::malloc_device<uint8_t>(bytes, q);
    q.memcpy(m.d_std, m.h.data(), bytes);
    q.memcpy(m.d_xmx, t.data(), bytes).wait();
    return m;
}
// the CPU copy of quantize_dense's rule
static void cpu_dense(const float* x, int ncol, int K, std::vector<int8_t>& qv, std::vector<float>& d) {
    const int nkb = K / 32;
    qv.assign((size_t) ncol * K, 0);
    d.assign((size_t) ncol * nkb, 0.0f);
    for (int c = 0; c < ncol; ++c)
        for (int kb = 0; kb < nkb; ++kb) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) c * K + kb * 32 + j]));
            const float dd = amax / 127.0f;
            d[(size_t) c * nkb + kb] = dd;
            for (int j = 0; j < 32; ++j)
                qv[(size_t) c * K + kb * 32 + j] = amax == 0.0f ? 0 : (int8_t) std::round(x[(size_t) c * K + kb * 32 + j] / dd);
        }
}
static std::vector<double> cpu_ref(const Mat& m, const std::vector<int8_t>& qv, const std::vector<float>& d, int ncol) {
    const int nkb = m.n_in / 32;
    std::vector<double> y((size_t) ncol * m.n_out);
    for (int r = 0; r < m.n_out; ++r)
        for (int c = 0; c < ncol; ++c) {
            double s = 0.0;
            for (int kb = 0; kb < nkb; ++kb) {
                const uint8_t* b = &m.h[((size_t) r * nkb + kb) * 34];
                uint16_t dh;
                std::memcpy(&dh, b, 2);
                long acc = 0;
                for (int k = 0; k < 32; ++k) acc += (long) (int8_t) b[2 + k] * qv[(size_t) c * m.n_in + kb * 32 + k];
                s += (double) acc * (double) h2f(dh) * (double) d[(size_t) c * nkb + kb];
            }
            y[(size_t) c * m.n_out + r] = s;
        }
    return y;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 30;
    sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order{}});
    std::printf("device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::mt19937 rng(1234);
    std::normal_distribution<float> xn(0.0f, 1.0f);
    bool ok = true;

    // ---- 1 + 2: correctness
    const int shapes[][2] = {{4096, 4096}, {4096, 1024}, {4096, 12288}, {12288, 4096}, {20480, 4096}};   // n_in, n_out
    constexpr int NCMAX = 16;
    for (const auto& sh : shapes) {
        const int K = sh[0], N = sh[1], nkb = K / 32;
        Mat m = make(q, rng, K, N);
        std::vector<float> hx((size_t) NCMAX * K);
        for (auto& v : hx) v = xn(rng) * (1.0f + 3.0f * (float) (rng() % 4));
        for (int i = 0; i < 64; ++i) hx[rng() % hx.size()] = 0.0f;
        for (int j = 0; j < 32; ++j) hx[(size_t) 5 * K + 64 + j] = 0.0f;   // one all-zero block
        float* d_x = sycl::malloc_device<float>(hx.size(), q);
        uint8_t* d_xq = sycl::malloc_device<uint8_t>((size_t) NCMAX * nkb * 36, q);
        q.memcpy(d_x, hx.data(), hx.size() * 4).wait();
        dx::quantize_dense(d_x, d_xq, NCMAX, K, q);
        std::vector<uint8_t> gq((size_t) NCMAX * nkb * 36);
        q.memcpy(gq.data(), d_xq, gq.size()).wait();
        std::vector<int8_t> cq;
        std::vector<float> cd;
        cpu_dense(hx.data(), NCMAX, K, cq, cd);
        size_t qbad = 0, dbad = 0;
        for (int c = 0; c < NCMAX; ++c) {
            const uint8_t* col = &gq[(size_t) c * nkb * 36];
            for (int k = 0; k < K; ++k) qbad += (int8_t) col[k] != cq[(size_t) c * K + k];
            for (int kb = 0; kb < nkb; ++kb) {
                float v;
                std::memcpy(&v, col + K + kb * 4, 4);
                dbad += v != cd[(size_t) c * nkb + kb];
            }
        }
        // the reference from the GPU's own quantized values (so only the product is tested)
        std::vector<int8_t> uq((size_t) NCMAX * K);
        std::vector<float> ud((size_t) NCMAX * nkb);
        for (int c = 0; c < NCMAX; ++c) {
            std::memcpy(&uq[(size_t) c * K], &gq[(size_t) c * nkb * 36], K);
            std::memcpy(&ud[(size_t) c * nkb], &gq[(size_t) c * nkb * 36 + K], nkb * 4);
        }
        const std::vector<double> ref = cpu_ref(m, uq, ud, NCMAX);
        double rmax = 0.0;
        for (double v : ref) rmax = std::max(rmax, std::fabs(v));
        std::vector<float> hb(N);
        for (auto& v : hb) v = xn(rng);
        float* d_b = sycl::malloc_device<float>(N, q);
        q.memcpy(d_b, hb.data(), N * 4).wait();
        const int ys = N + 48;
        float* d_y = sycl::malloc_device<float>((size_t) NCMAX * ys, q);
        std::printf("n_in %5d n_out %5d: quantize q bytes differ %zu of %zu, d differ %zu of %zu\n", K, N, qbad,
                    (size_t) NCMAX * K, dbad, (size_t) NCMAX * nkb);
        ok = ok && qbad * 100000 < (size_t) NCMAX * K && dbad == 0;
        double worst = 0.0;
        for (int nc = 1; nc <= NCMAX; ++nc) {
            const float alpha = nc % 2 ? 1.0f : 0.5f;
            const bool bias = nc % 3 == 0;
            std::vector<float> sentinel((size_t) NCMAX * ys, 12345.0f);
            q.memcpy(d_y, sentinel.data(), sentinel.size() * 4).wait();
            dx::Job j;
            j.w = m.d_xmx;
            j.xq = d_xq;
            j.y = d_y;
            j.bias = bias ? d_b : nullptr;
            j.alpha = alpha;
            j.n_in = K;
            j.n_out = N;
            j.ncol = nc;
            j.xq_cs = (int64_t) nkb * 36;
            j.y_cs = ys;
            dx::mv(&j, 1, nullptr, q);
            std::vector<float> hy((size_t) NCMAX * ys);
            q.memcpy(hy.data(), d_y, hy.size() * 4).wait();
            double e = 0.0;
            size_t stray = 0;
            for (int c = 0; c < NCMAX; ++c)
                for (int r = 0; r < ys; ++r) {
                    const float v = hy[(size_t) c * ys + r];
                    if (c < nc && r < N) {
                        const double want = alpha * ref[(size_t) c * N + r] + (bias ? hb[r] : 0.0);
                        e = std::max(e, std::fabs((double) v - want));
                    } else
                        stray += v != 12345.0f;
                }
            worst = std::max(worst, e / rmax);
            if (stray) {
                std::printf("  ncol %d: %zu writes outside the job\n", nc, stray);
                ok = false;
            }
        }
        std::printf("  ncol 1..16 (alpha, bias, y stride %d): max |err| / max |ref| = %.2e %s\n", ys, worst,
                    worst < 1e-5 ? "OK" : "FAIL");
        ok = ok && worst < 1e-5;
        sycl::free(d_x, q);
        sycl::free(d_xq, q);
        sycl::free(d_b, q);
        sycl::free(d_y, q);
        sycl::free(m.d_std, q);
        sycl::free(m.d_xmx, q);
    }
    {   // a batch of three (q / k / v of one layer) in one launch, 7 columns
        const int K = 4096, nkb = K / 32, NC = 7;
        Mat mq = make(q, rng, K, 4096), mk = make(q, rng, K, 1024), mv_ = make(q, rng, K, 1024);
        std::vector<float> hx((size_t) 8 * K);
        for (auto& v : hx) v = xn(rng);
        float* d_x = sycl::malloc_device<float>(hx.size(), q);
        uint8_t* d_xq = sycl::malloc_device<uint8_t>((size_t) 8 * nkb * 36, q);
        q.memcpy(d_x, hx.data(), hx.size() * 4).wait();
        dx::quantize_dense(d_x, d_xq, 8, K, q);
        std::vector<uint8_t> gq((size_t) 8 * nkb * 36);
        q.memcpy(gq.data(), d_xq, gq.size()).wait();
        std::vector<int8_t> uq((size_t) 8 * K);
        std::vector<float> ud((size_t) 8 * nkb);
        for (int c = 0; c < 8; ++c) {
            std::memcpy(&uq[(size_t) c * K], &gq[(size_t) c * nkb * 36], K);
            std::memcpy(&ud[(size_t) c * nkb], &gq[(size_t) c * nkb * 36 + K], nkb * 4);
        }
        const Mat* ms[3] = {&mq, &mk, &mv_};
        float* ys[3];
        dx::Job js[3];
        for (int i = 0; i < 3; ++i) {
            ys[i] = sycl::malloc_device<float>((size_t) NC * ms[i]->n_out, q);
            js[i].w = ms[i]->d_xmx;
            js[i].xq = d_xq;
            js[i].y = ys[i];
            js[i].n_in = K;
            js[i].n_out = ms[i]->n_out;
            js[i].ncol = NC;
            js[i].xq_cs = (int64_t) nkb * 36;
            js[i].y_cs = ms[i]->n_out;
        }
        dx::mv(js, 3, nullptr, q);
        q.wait();
        double worst = 0.0;
        for (int i = 0; i < 3; ++i) {
            const std::vector<double> ref = cpu_ref(*ms[i], uq, ud, NC);
            std::vector<float> hy((size_t) NC * ms[i]->n_out);
            q.memcpy(hy.data(), ys[i], hy.size() * 4).wait();
            double rm = 0.0, e = 0.0;
            for (size_t k = 0; k < hy.size(); ++k) {
                rm = std::max(rm, std::fabs(ref[k]));
                e = std::max(e, std::fabs((double) hy[k] - ref[k]));
            }
            worst = std::max(worst, e / rm);
        }
        std::printf("batch of 3 (4096 / 1024 / 1024 x 4096, 7 columns): max |err| / max |ref| = %.2e %s\n", worst,
                    worst < 1e-5 ? "OK" : "FAIL");
        ok = ok && worst < 1e-5;
        // the skip flag: set, nothing may be written
        int* d_skip = sycl::malloc_device<int>(1, q);
        q.fill(d_skip, 1, 1);
        q.fill(ys[0], 777.0f, (size_t) NC * 4096).wait();
        dx::mv(js, 1, d_skip, q);
        std::vector<float> hy((size_t) NC * 4096);
        q.memcpy(hy.data(), ys[0], hy.size() * 4).wait();
        size_t moved = 0;
        for (float v : hy) moved += v != 777.0f;
        std::printf("skip flag set: %zu outputs written %s\n", moved, moved == 0 ? "OK" : "FAIL");
        ok = ok && moved == 0;
    }

    // ---- 3: one drafter round's layer products, 5 layers, 8 columns
    {
        const int E = 4096, QD = 4096, KVD = 1024, CD = 1024, FF = 12288, NL = 5, NC = 8;
        struct Ly { Mat ac, q, k, v, o, fc, g, u, d; };
        std::vector<Ly> L(NL);
        for (auto& l : L) {
            l.ac = make(q, rng, E, CD);
            l.q = make(q, rng, E, QD);
            l.k = make(q, rng, E, KVD);
            l.v = make(q, rng, E, KVD);
            l.o = make(q, rng, QD, E);
            l.fc = make(q, rng, E, CD);
            l.g = make(q, rng, E, FF);
            l.u = make(q, rng, E, FF);
            l.d = make(q, rng, FF, E);
        }
        std::vector<float> hx((size_t) NC * FF);
        for (auto& v : hx) v = xn(rng);
        float* x = sycl::malloc_device<float>(hx.size(), q);
        q.memcpy(x, hx.data(), hx.size() * 4).wait();
        uint8_t* xq = sycl::malloc_device<uint8_t>((size_t) NC * (FF / 32) * 36, q);
        float* y = sycl::malloc_device<float>((size_t) NC * FF * 2, q);
        const auto eng = [&](const Mat& m, float* yy) {
            gf::MvJob j{};
            j.w = m.d_std;
            j.xq = xq;
            j.y = yy;
            j.type = 8;
            j.n_in = m.n_in;
            j.n_out = m.n_out;
            j.ncol = NC;
            j.xq_cstride = (int64_t) m.n_in / 32 * 36;
            j.y_cstride = m.n_out;
            j.approx = true;
            return j;
        };
        const auto xj = [&](const Mat& m, float* yy) {
            dx::Job j;
            j.w = m.d_xmx;
            j.xq = xq;
            j.y = yy;
            j.n_in = m.n_in;
            j.n_out = m.n_out;
            j.ncol = NC;
            j.xq_cs = (int64_t) m.n_in / 32 * 36;
            j.y_cs = m.n_out;
            return j;
        };
        const auto round_engine = [&]() {
            for (auto& l : L) {
                gf::quantize_q8_1(x, xq, NC * E, &q);
                gf::MvJob a = eng(l.ac, y);
                gf::mv(&a, 1, &q);
                gf::quantize_q8_1(x, xq, NC * E, &q);
                gf::MvJob b[3] = {eng(l.q, y), eng(l.k, y + NC * QD), eng(l.v, y + NC * (QD + KVD))};
                gf::mv(b, 3, &q);
                gf::quantize_q8_1(x, xq, NC * QD, &q);
                gf::MvJob c = eng(l.o, y);
                gf::mv(&c, 1, &q);
                gf::quantize_q8_1(x, xq, NC * E, &q);
                gf::MvJob d = eng(l.fc, y);
                gf::mv(&d, 1, &q);
                gf::quantize_q8_1(x, xq, NC * E, &q);
                gf::MvJob e[2] = {eng(l.g, y), eng(l.u, y + NC * FF)};
                gf::mv(e, 2, &q);
                gf::quantize_q8_1(x, xq, NC * FF, &q);
                gf::MvJob f = eng(l.d, y);
                gf::mv(&f, 1, &q);
            }
        };
        const auto round_xmx = [&]() {
            for (auto& l : L) {
                dx::quantize_dense(x, xq, NC, E, q);
                dx::Job a = xj(l.ac, y);
                dx::mv(&a, 1, nullptr, q);
                dx::quantize_dense(x, xq, NC, E, q);
                dx::Job b[3] = {xj(l.q, y), xj(l.k, y + NC * QD), xj(l.v, y + NC * (QD + KVD))};
                dx::mv(b, 3, nullptr, q);
                dx::quantize_dense(x, xq, NC, QD, q);
                dx::Job c = xj(l.o, y);
                dx::mv(&c, 1, nullptr, q);
                dx::quantize_dense(x, xq, NC, E, q);
                dx::Job d = xj(l.fc, y);
                dx::mv(&d, 1, nullptr, q);
                dx::quantize_dense(x, xq, NC, E, q);
                dx::Job e[2] = {xj(l.g, y), xj(l.u, y + NC * FF)};
                dx::mv(e, 2, nullptr, q);
                dx::quantize_dense(x, xq, NC, FF, q);
                dx::Job f = xj(l.d, y);
                dx::mv(&f, 1, nullptr, q);
            }
        };
        const auto timeit = [&](auto fn) {
            for (int i = 0; i < 3; ++i) fn();
            q.wait();
            std::vector<double> v;
            for (int i = 0; i < iters; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                q.wait();
                v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        double te[2], tx[2];
        te[0] = timeit(round_engine);
        tx[0] = timeit(round_xmx);
        tx[1] = timeit(round_xmx);
        te[1] = timeit(round_engine);
        std::printf("one round's layer products (5 layers, 6 quantizes + 6 launches a layer, 8 columns), median of %d, us: "
                    "engine %.0f / %.0f, xmx %.0f / %.0f -> saves %.0f us\n",
                    iters, te[0], te[1], tx[0], tx[1], 0.5 * (te[0] + te[1]) - 0.5 * (tx[0] + tx[1]));
    }
    std::printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}

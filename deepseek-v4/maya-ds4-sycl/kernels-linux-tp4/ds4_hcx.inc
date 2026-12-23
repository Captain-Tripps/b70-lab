// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_hcx.inc - the step between two sublayers as two fixed jobs (DS4_HCX=1; included by ds4_kernels.dp.cpp)
// For one machine and one model: 4 Arc B70, DeepSeek V4.1 Flash - D 5120, 4 streams, 24 mixes, a hardware thread per 64
// columns, no barriers.  Replaces hc_post, hc_mix and hc_split_pre_norm.
//   A  (80 threads a row)  h2 = post y + comb^T h (y given), the shares of the 24 mixes' dots, of |h2|^2, and of x's norm
//   B  (81 threads a row)  x = rmsnorm(sum mix h2) w and its int8 rounding | the last thread: the mixes, pre / post / comb
namespace hcx {
namespace es = sycl::ext::intel::esimd;
constexpr int D = 5120, H = 4, M = 24, C = 64, N = D / C, P = 32, ROWS = 16;
struct Scratch { float *part = nullptr, *x2 = nullptr, *xr = nullptr; };
inline const Scratch& scratch(dpct::queue_ptr s) {
    static std::mutex mu;
    static std::map<dpct::queue_ptr, Scratch> all;
    std::lock_guard<std::mutex> g(mu);
    Scratch& c = all[s];
    if (c.part == nullptr) {
        c.part = sycl::aligned_alloc_device<float>(4096, (size_t) ROWS * N * P, *s);
        c.x2 = sycl::aligned_alloc_device<float>(4096, (size_t) ROWS * 128, *s);
        c.xr = sycl::aligned_alloc_device<float>(4096, (size_t) ROWS * D, *s);
        if (!c.part || !c.x2 || !c.xr) { std::fprintf(stderr, "ds4: DS4_HCX: out of memory\n"); std::_Exit(70); }
    }
    return c;
}
template <bool POST, bool LATE = false>
void run(const HcFuse a, const float* fn, const float* y, const float* res, const float* post, const float* comb, float* out,
         int T, dpct::queue_ptr s) {
    const Scratch c = scratch(s);
    float *part = c.part, *x2 = c.x2, *xr = c.xr;
    const float* hin = a.h;
    s->parallel_for(sycl::nd_range<1>((size_t) N * T, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = (int) it.get_global_id(0), t = id / N, i = id % N, e0 = i * C;
        es::simd<float, C> h[H];
        if constexpr (POST) {
            const float* r = res + (size_t) t * H * D + e0;
            es::simd<float, C> yv = es::block_load<float, C>(y + (size_t) t * D + e0), rv[H];
            es::simd<float, 16> cb = es::block_load<float, 16>(comb + (size_t) t * 64);
            es::simd<float, 4> po = es::block_load<float, 4>(post + (size_t) t * 8);
#pragma unroll
            for (int j = 0; j < H; ++j) rv[j] = es::block_load<float, C>(r + (size_t) j * D);
#pragma unroll
            for (int k = 0; k < H; ++k) {
                es::simd<float, C> v = yv * (float) po[k];
#pragma unroll
                for (int j = 0; j < H; ++j) v += rv[j] * (float) cb[j * H + k];
                h[k] = v;
                es::block_store<float, C>(out + (size_t) t * H * D + (size_t) k * D + e0, v);
            }
        } else {
#pragma unroll
            for (int k = 0; k < H; ++k) h[k] = es::block_load<float, C>(hin + (size_t) t * H * D + (size_t) k * D + e0);
        }
        es::simd<float, 4> mx = es::block_load<float, 4>(a.mix + (size_t) t * 8);
        es::simd<float, C> x = 0.f, q = 0.f;
#pragma unroll
        for (int k = 0; k < H; ++k) { x += h[k] * (float) mx[k]; q += h[k] * h[k]; }
        es::block_store<float, C>(xr + (size_t) t * D + e0, x);
        es::simd<float, C> xx = x * x;
        x2[(size_t) t * 128 + i] = es::reduce<float>(xx, std::plus<>());
        if constexpr (!LATE) {
        es::simd<float, P> o = 0.f;
        for (int m = 0; m < M; ++m) {
            const float* w = fn + (size_t) m * H * D + e0;
            es::simd<float, C> v = 0.f;
#pragma unroll
            for (int k = 0; k < H; ++k) v += es::block_load<float, C>(w + (size_t) k * D) * h[k];
            o[m] = es::reduce<float>(v, std::plus<>());
        }
        o[M] = es::reduce<float>(q, std::plus<>());
        es::block_store<float, P>(part + ((size_t) t * N + i) * P, o);
        }
    });
    constexpr int NB = LATE ? N : N + 1;
    s->parallel_for(sycl::nd_range<1>((size_t) NB * T, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = (int) it.get_global_id(0), t = id / NB, i = id % NB;
        if (i < N) {
            const int e0 = i * C;
            es::simd<float, 64> s0 = es::block_load<float, 64>(x2 + (size_t) t * 128);
            es::simd<float, 16> s1 = es::block_load<float, 16>(x2 + (size_t) t * 128 + 64);
            const float ss = es::reduce<float>(s0, std::plus<>()) + es::reduce<float>(s1, std::plus<>());
            es::simd<float, 1> iv = es::rsqrt(es::simd<float, 1>(ss / (float) D + a.eps));
            es::simd<float, C> v = es::block_load<float, C>(xr + (size_t) t * D + e0) * (float) iv[0] * es::block_load<float, C>(a.w + e0);
            es::block_store<float, C>(a.x + (size_t) t * D + e0, v);
            if (a.q != nullptr)
#pragma unroll
                for (int b = 0; b < C / 32; ++b) {
                    es::simd<float, 32> u = v.template select<32, 1>(b * 32), au = es::abs(u);
                    const float am = es::hmax<float>(au), sc = am / 127.0f;
                    es::simd<int8_t, 32> qv = 0;
                    if (am > 0.f) qv = es::simd<int8_t, 32>(es::simd<int, 32>(es::rnde<float, 32>(u / sc)));
                    es::block_store<int8_t, 32>(a.q + (size_t) t * D + e0 + b * 32, qv, es::properties{es::alignment<4>});
                    a.qd[(size_t) t * (D / 32) + (e0 + b * 32) / 32] = sc;
                }
            return;
        }
        if constexpr (!LATE) {
        es::simd<float, P> p = 0.f;
        for (int k = 0; k < N; ++k) p += es::block_load<float, P>(part + ((size_t) t * N + k) * P);
        es::simd<float, 1> iv = es::rsqrt(es::simd<float, 1>((float) p[M] / (float) (H * D) + a.eps));
        p *= (float) iv[0];
        es::simd<float, M> b = es::block_load<float, M>(a.base);
        es::simd<float, 4> sc = es::block_load<float, 4>(a.scale);   // (3 used)
        es::simd<float, 4> pr = 1.f / (1.f + es::exp(-(p.template select<4, 1>(0) * (float) sc[0] + b.template select<4, 1>(0)))) + a.hc_eps;
        es::simd<float, 4> po = 2.f / (1.f + es::exp(-(p.template select<4, 1>(4) * (float) sc[1] + b.template select<4, 1>(4))));
        es::simd<float, 16> cv = p.template select<16, 1>(8) * (float) sc[2] + b.template select<16, 1>(8);   // [j rows][k]
        auto rows = [](es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            es::simd<float, 4> q = v.template select<4, 4>(0) + v.template select<4, 4>(1) + v.template select<4, 4>(2) + v.template select<4, 4>(3);
            es::simd<float, 16> r;
#pragma unroll
            for (int k = 0; k < 4; ++k) r.template select<4, 4>(k) = q;
            return r;
        };
        auto cols = [](es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            es::simd<float, 4> q = v.template select<4, 1>(0) + v.template select<4, 1>(4) + v.template select<4, 1>(8) + v.template select<4, 1>(12);
            es::simd<float, 16> r;
#pragma unroll
            for (int j = 0; j < 4; ++j) r.template select<4, 1>(j * 4) = q;
            return r;
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            es::simd<float, 4> r = cv.template select<4, 1>(j * 4);
            const float top = es::hmax<float>(r);
            cv.template select<4, 1>(j * 4) = es::exp(es::simd<float, 4>(r - top));
        }
        cv = cv / rows(cv) + a.hc_eps;
        cv = cv / (cols(cv) + a.hc_eps);
        for (int k = 1; k < a.iters; ++k) {
            cv = cv / (rows(cv) + a.hc_eps);
            cv = cv / (cols(cv) + a.hc_eps);
        }
        es::block_store<float, 4>(a.pre + (size_t) t * 8, pr);
        es::block_store<float, 4>(a.post + (size_t) t * 8, po);
        es::block_store<float, 16>(a.comb + (size_t) t * 64, cv);
        if (a.pre_copy != nullptr) {
            es::block_store<float, 4>(a.pre_copy + (size_t) t * 8, pr);
            es::simd<uint32_t, 4> rest = es::block_load<uint32_t, 4>((const uint32_t*) a.pre + (size_t) t * 8 + 4);
            es::block_store<uint32_t, 4>((uint32_t*) a.pre_copy + (size_t) t * 8 + 4, rest);
        }
        }
    });
}
// the half read only at the sublayer's end: the dots (beside the first weight reads) ...
inline void late_dots(const HcFuse a, const float* fn, int T, dpct::queue_ptr s) {
    float* part = scratch(s).part; const float* hin = a.h;
    s->parallel_for(sycl::nd_range<1>((size_t) N * T, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = (int) it.get_global_id(0), t = id / N, i = id % N, e0 = i * C;
        es::simd<float, C> h[H], q = 0.f;
#pragma unroll
        for (int k = 0; k < H; ++k) { h[k] = es::block_load<float, C>(hin + (size_t) t * H * D + (size_t) k * D + e0); q += h[k] * h[k]; }
        es::simd<float, P> o = 0.f;
        for (int m = 0; m < M; ++m) {
            const float* w = fn + (size_t) m * H * D + e0;
            es::simd<float, C> v = 0.f;
#pragma unroll
            for (int k = 0; k < H; ++k) v += es::block_load<float, C>(w + (size_t) k * D) * h[k];
            o[m] = es::reduce<float>(v, std::plus<>());
        }
        o[M] = es::reduce<float>(q, std::plus<>());
        es::block_store<float, P>(part + ((size_t) t * N + i) * P, o);
    });
}
// ... and the solver (beside the norms)
inline void late_solve(const HcFuse a, int T, dpct::queue_ptr s) {
    const float* part = scratch(s).part;
    s->parallel_for(sycl::nd_range<1>((size_t) T, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int t = (int) it.get_global_id(0);
        es::simd<float, P> p = 0.f;
        for (int k = 0; k < N; ++k) p += es::block_load<float, P>(part + ((size_t) t * N + k) * P);
        es::simd<float, 1> iv = es::rsqrt(es::simd<float, 1>((float) p[M] / (float) (H * D) + a.eps));
        p *= (float) iv[0];
        es::simd<float, M> b = es::block_load<float, M>(a.base);
        es::simd<float, 4> sc = es::block_load<float, 4>(a.scale);   // (3 used)
        es::simd<float, 4> pr = 1.f / (1.f + es::exp(-(p.template select<4, 1>(0) * (float) sc[0] + b.template select<4, 1>(0)))) + a.hc_eps;
        es::simd<float, 4> po = 2.f / (1.f + es::exp(-(p.template select<4, 1>(4) * (float) sc[1] + b.template select<4, 1>(4))));
        es::simd<float, 16> cv = p.template select<16, 1>(8) * (float) sc[2] + b.template select<16, 1>(8);   // [j rows][k]
        auto rows = [](es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            es::simd<float, 4> q = v.template select<4, 4>(0) + v.template select<4, 4>(1) + v.template select<4, 4>(2) + v.template select<4, 4>(3);
            es::simd<float, 16> r;
#pragma unroll
            for (int k = 0; k < 4; ++k) r.template select<4, 4>(k) = q;
            return r;
        };
        auto cols = [](es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            es::simd<float, 4> q = v.template select<4, 1>(0) + v.template select<4, 1>(4) + v.template select<4, 1>(8) + v.template select<4, 1>(12);
            es::simd<float, 16> r;
#pragma unroll
            for (int j = 0; j < 4; ++j) r.template select<4, 1>(j * 4) = q;
            return r;
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            es::simd<float, 4> r = cv.template select<4, 1>(j * 4);
            const float top = es::hmax<float>(r);
            cv.template select<4, 1>(j * 4) = es::exp(es::simd<float, 4>(r - top));
        }
        cv = cv / rows(cv) + a.hc_eps;
        cv = cv / (cols(cv) + a.hc_eps);
        for (int k = 1; k < a.iters; ++k) {
            cv = cv / (rows(cv) + a.hc_eps);
            cv = cv / (cols(cv) + a.hc_eps);
        }
        es::block_store<float, 4>(a.pre + (size_t) t * 8, pr);
        es::block_store<float, 4>(a.post + (size_t) t * 8, po);
        es::block_store<float, 16>(a.comb + (size_t) t * 64, cv);
        if (a.pre_copy != nullptr) {
            es::block_store<float, 4>(a.pre_copy + (size_t) t * 8, pr);
            es::simd<uint32_t, 4> rest = es::block_load<uint32_t, 4>((const uint32_t*) a.pre + (size_t) t * 8 + 4);
            es::block_store<uint32_t, 4>((uint32_t*) a.pre_copy + (size_t) t * 8 + 4, rest);
        }
    });
}
inline bool on() { static const bool v = std::getenv("DS4_HCX") && std::atoi(std::getenv("DS4_HCX")) != 0; return v; }
}  // namespace hcx
void hc_late(const HcFuse& a, const float* fn, int T, dpct::queue_ptr s, bool solve) { if (solve) hcx::late_solve(a, T, s); else hcx::late_dots(a, fn, T, s); }
bool hc_step_now(const HcFuse& a, const float* fn, const float* y, const float* res, const float* post, const float* comb, float* out, int T, dpct::queue_ptr s) {
    if (!hcx::on() || a.dim != hcx::D || a.hc != hcx::H || a.w == nullptr || T < 1 || T > hcx::ROWS) return false;
    if (y) hcx::run<true, true>(a, fn, y, res, post, comb, out, T, s); else hcx::run<false, true>(a, fn, y, res, post, comb, out, T, s);
    return true;
}
// y null: h is already the step's (a layer's start); else h2 = out is made first (res the streams before it)
bool hc_step(const HcFuse& a, const float* fn, float* mixes, const float* y, const float* res, const float* post,
             const float* comb, float* out, int T, dpct::queue_ptr s) {
    if (!hcx::on() || a.dim != hcx::D || a.hc != hcx::H || a.w == nullptr || T < 1 || T > hcx::ROWS) return false;
    auto fast = [&] { if (y) hcx::run<true>(a, fn, y, res, post, comb, out, T, s); else hcx::run<false>(a, fn, y, res, post, comb, out, T, s); };
    static std::atomic<int> left{std::getenv("DS4_HCX_CHECK") ? std::atoi(std::getenv("DS4_HCX_CHECK")) : 0};
    if (left.load() <= 0 || left.fetch_sub(1) <= 0) { fast(); return true; }
    struct Out { const char* n; const void* p; size_t row, len; bool i8; };   // (row stride, values a row)
    const Out o[] = {{"h", y ? (const void*) out : nullptr, (size_t) 4 * a.dim, (size_t) 4 * a.dim, false}, {"x", a.x, (size_t) a.dim, (size_t) a.dim, false},
                     {"q", a.q, (size_t) a.dim, (size_t) a.dim, true}, {"qd", a.q ? a.qd : nullptr, (size_t) a.dim / 32, (size_t) a.dim / 32, false},
                     {"pre", a.pre, 8, 4, false}, {"post", a.post, 8, 4, false}, {"comb", a.comb, 64, 16, false}, {"copy", a.pre_copy, 8, 4, false}};
    std::vector<std::vector<float>> v[2]; std::vector<std::vector<int8_t>> b[2];
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 0) {
            if (y) hc_post(y, res, post, comb, a.dim, a.hc, T, out, s);
            hc_mix(a.h, fn, a.hc * a.dim, (2 + a.hc) * a.hc, T, a.eps, mixes, s);
            hc_split_pre_norm(a, s, T);
        } else fast();
        for (const Out& q : o) {
            v[pass].emplace_back(); b[pass].emplace_back();
            if (q.p == nullptr) continue;
            if (q.i8) { b[pass].back().resize(q.row * T); s->memcpy(b[pass].back().data(), q.p, q.row * T).wait(); }
            else { v[pass].back().resize(q.row * T); s->memcpy(v[pass].back().data(), q.p, q.row * T * 4).wait(); }
        }
    }
    std::string msg; bool bad = false; char buf[96];
    for (size_t k = 0; k < sizeof o / sizeof *o; ++k) {
        double num = 0, den = 0; size_t off = 0;
        for (int t = 0; t < T; ++t)
            for (size_t i = 0; i < o[k].len; ++i) {
                const size_t j = t * o[k].row + i;
                if (!b[0][k].empty()) { const int dd = std::abs(b[0][k][j] - b[1][k][j]); off += dd != 0; bad |= dd > 1; }
                else if (!v[0][k].empty()) { const double dd = v[0][k][j] - v[1][k][j]; num += dd * dd; den += (double) v[0][k][j] * v[0][k][j]; bad |= !std::isfinite(v[1][k][j]); }
            }
        const double rel = std::sqrt(num / std::max(den, 1e-30)); bad |= rel > 1e-5;
        std::snprintf(buf, sizeof buf, o[k].i8 ? " %s %.0f off by one" : " %s %.1e", o[k].n, o[k].i8 ? (double) off : rel); msg += buf;
    }
    std::fprintf(stderr, "ds4: HCX check: %s, %d rows:%s %s\n", y ? "post" : "start", T, msg.c_str(), bad ? "WRONG" : "OK");
    return true;
}

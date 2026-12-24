// q6x.cpp - one-card test: Q6_K matrix x one int8 vector with the packed weights fed to the matrix units (no unpacking).
// A weight is d * sc[group of 16] * (q - 32), q = lo + 16 hi: a 4-bit plane (u4) and a 2-bit plane ((hi ^ 2) as s2 = hi - 2).
// Same bytes as Q6_K: a tile of 16 rows x 256 inputs = lo 2048 + hi 1024 + scales 256 + d 32 = 16 x 210.
// Shape: GLM's q, k, v of one layer: 3 x 8192 rows x 4096 inputs = 82.6 MB.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using dt = xmx::dpas_argument_type;
constexpr int ROWS = 24576, K = 4096, SB = K / 256, TILES = ROWS / 16;
constexpr size_t LO = 2048, HI = 1024, SC = 256, DD = 32;

struct W { uint8_t *lo, *hi; int8_t* sc; sycl::half* d; };

// PF: prefetch distance in 256-input blocks (0 none). MATH false: only read the weights (the memory's own speed).
template <bool MATH, int PF> sycl::event run(sycl::queue& q, W w, const int8_t* x, const float* dx, float* out, int per) {
    return q.parallel_for(sycl::nd_range<1>(TILES / per, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        for (int p = 0; p < per; ++p) {
            const size_t t = it.get_global_id(0) * per + p;
            es::simd<float, 16> acc = 0.0f;
            es::simd<uint32_t, 16> sink = 0;
            const uint8_t *lo = w.lo + t * SB * LO, *hi = w.hi + t * SB * HI;
            const int8_t* sc = w.sc + t * SB * SC;
            const sycl::half* d = w.d + t * SB * 16;
            es::simd<sycl::half, 256> dall = es::block_load<sycl::half, 256>(d, es::properties{es::alignment<32>});
            es::simd<float, SB> dxs = es::block_load<float, SB>(dx, es::properties{es::alignment<4>});
            for (int b = 0; b < SB; ++b) {
                if constexpr (PF > 0) if (b + PF < SB) {
                    constexpr es::properties pp{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
                    for (int i = 0; i < 8; ++i) es::prefetch<uint32_t, 64>((const uint32_t*) (lo + (b + PF) * LO + i * 256), pp);
                    for (int i = 0; i < 4; ++i) es::prefetch<uint32_t, 64>((const uint32_t*) (hi + (b + PF) * HI + i * 256), pp);
                }
                es::simd<uint8_t, 2048> L;
                es::simd<uint8_t, 1024> H;
                for (int i = 0; i < 4; ++i) L.template select<512, 1>(i * 512) = es::block_load<uint8_t, 512>(lo + b * LO + i * 512, es::properties{es::alignment<64>});
                for (int i = 0; i < 2; ++i) H.template select<512, 1>(i * 512) = es::block_load<uint8_t, 512>(hi + b * HI + i * 512, es::properties{es::alignment<64>});
                es::simd<int8_t, 256> S = es::block_load<int8_t, 256>(sc + b * SC, es::properties{es::alignment<64>});
                if constexpr (!MATH) {
                    auto l = L.template bit_cast_view<uint32_t>(); auto h = H.template bit_cast_view<uint32_t>();
                    for (int i = 0; i < 32; i += 8) { es::simd<uint32_t, 16> z = l.template select<16, 1>(i * 16); sink ^= z; }
                    for (int i = 0; i < 16; i += 8) { es::simd<uint32_t, 16> z = h.template select<16, 1>(i * 16); sink ^= z; }
                    { es::simd<uint32_t, 64> u = S.template bit_cast_view<uint32_t>(); es::simd<uint32_t, 16> z = u.template select<16, 1>(0); sink ^= z; }
                } else {
                    es::simd<int8_t, 256> X = es::block_load<int8_t, 256>(x + b * 256, es::properties{es::alignment<64>});
                    es::simd<int, 16> sum = 0;
                    for (int c = 0; c < 8; ++c) {   // 32 inputs = two scale groups: the other group's inputs are 0 in each repeat
                        es::simd<int8_t, 64> A = 0;
                        A.template select<16, 1>(0) = X.template select<16, 1>(c * 32);
                        A.template select<16, 1>(48) = X.template select<16, 1>(c * 32 + 16);
                        es::simd<uint8_t, 256> bl = L.template select<256, 1>(c * 256);
                        es::simd<uint8_t, 128> bh = H.template select<128, 1>(c * 128);
                        es::simd<int, 32> r0 = xmx::dpas<8, 2, int, uint8_t, int8_t, dt::u4, dt::s8>(bl, A);
                        es::simd<int, 32> r1 = xmx::dpas<8, 2, int, uint8_t, int8_t, dt::s2, dt::s8>(bh, A);
                        r0 += r1 << 4;
                        es::simd<short, 16> s0 = S.template select<16, 1>(c * 32), s1 = S.template select<16, 1>(c * 32 + 16);
                        sum += r0.template select<16, 1>(0) * s0;
                        sum += r0.template select<16, 1>(16) * s1;
                    }
                    es::simd<float, 16> f = sum, dd = dall.template select<16, 1>(b * 16);
                    float bx = dxs[b];
                    acc += (dd * bx) * f;
                }
            }
            if constexpr (MATH) es::block_store<float, 16>(out + t * 16, acc, es::properties{es::alignment<64>});
            else { es::simd<float, 16> z = sink.template bit_cast_view<float>(); es::block_store<float, 16>(out + t * 16, z, es::properties{es::alignment<64>}); }
        }
    });
}

int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
    std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const size_t nb = (size_t) TILES * SB;
    std::vector<uint8_t> lo(nb * LO), hi(nb * HI); std::vector<int8_t> sc(nb * SC); std::vector<sycl::half> d(nb * 16);
    std::vector<int8_t> x(K); std::vector<float> dx(SB);
    std::mt19937_64 g(7);
    for (auto* v : {&lo, &hi}) for (size_t i = 0; i + 8 <= v->size(); i += 8) { uint64_t r = g(); std::memcpy(v->data() + i, &r, 8); }
    for (auto& v : sc) v = (int8_t) (g() % 255 - 127);
    for (auto& v : d) v = (sycl::half) (1e-4f * (float) (1 + g() % 1000) / 256.0f);
    for (auto& v : x) v = (int8_t) ((int) (g() % 255) - 127);
    for (auto& v : dx) v = 0.01f + (float) (g() % 100) * 1e-4f;
    W w{sycl::aligned_alloc_device<uint8_t>(4096, lo.size(), q), sycl::aligned_alloc_device<uint8_t>(4096, hi.size(), q),
        sycl::aligned_alloc_device<int8_t>(4096, sc.size(), q), sycl::aligned_alloc_device<sycl::half>(4096, d.size(), q)};
    auto* xd = sycl::aligned_alloc_device<int8_t>(4096, K, q); auto* dxd = sycl::aligned_alloc_device<float>(4096, SB, q); auto* out = sycl::aligned_alloc_device<float>(4096, ROWS, q);
    q.memcpy(w.lo, lo.data(), lo.size()); q.memcpy(w.hi, hi.data(), hi.size()); q.memcpy(w.sc, sc.data(), sc.size()); q.memcpy(w.d, d.data(), d.size() * 2);
    q.memcpy(xd, x.data(), K); q.memcpy(dxd, dx.data(), SB * 4).wait();
    // the plain answer, the same float order (a block at a time), for every 97th row
    auto ref = [&](int row) {
        const size_t t = row / 16; const int r = row % 16; float acc = 0;
        for (int b = 0; b < SB; ++b) {
            int sum = 0;
            for (int i = 0; i < 256; ++i) {
                const size_t c = i / 32, j = i % 32;
                uint32_t lw, hw;
                std::memcpy(&lw, &lo[(t * SB + b) * LO + c * 256 + (j / 8) * 64 + r * 4], 4);
                std::memcpy(&hw, &hi[(t * SB + b) * HI + c * 128 + (j / 16) * 64 + r * 4], 4);
                const int l = (lw >> (4 * (j % 8))) & 15; int h = (hw >> (2 * (j % 16))) & 3; h = h >= 2 ? h - 4 : h;
                sum += (l + 16 * h) * (int) sc[(t * SB + b) * SC + (i / 16) * 16 + r] * (int) x[b * 256 + i];
            }
            acc += ((float) d[(t * SB + b) * 16 + r] * dx[b]) * (float) sum;
        }
        return acc;
    };
    const double mb = (double) ROWS * SB * 210;
    std::vector<float> o(ROWS);
    auto go = [&](const char* nm, auto f, bool check) {
        std::vector<double> us;
        for (int i = 0; i < 300; ++i) { auto e = f(); e.wait(); us.push_back((e.template get_profiling_info<sycl::info::event_profiling::command_end>() - e.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3); }
        std::sort(us.begin(), us.end());
        int bad = 0, n = 0; double worst = 0;
        if (check) { q.memcpy(o.data(), out, ROWS * 4).wait(); for (int r = 0; r < ROWS; r += 97, ++n) { const float a = ref(r); if (a != o[r]) { ++bad; worst = std::max(worst, (double) std::fabs(a - o[r]) / (std::fabs(a) + 1e-9)); } } }
        std::printf("%-26s median %7.1f us  best %7.1f  = %4.0f GB/s", nm, us[150], us[0], mb / us[150] * 1e-3);
        if (check) std::printf("  | rows checked %d, not bit-equal %d, worst rel %.1e", n, bad, worst);
        std::printf("\n"); std::fflush(stdout);
    };
    for (int rep = 0; rep < 2; ++rep) {
        go("read only", [&] { return run<false, 0>(q, w, xd, dxd, out, 1); }, false);
        go("read only, prefetch 2", [&] { return run<false, 2>(q, w, xd, dxd, out, 1); }, false);
        go("matrix units", [&] { return run<true, 0>(q, w, xd, dxd, out, 1); }, true);
        go("matrix units, prefetch 1", [&] { return run<true, 1>(q, w, xd, dxd, out, 1); }, true);
        go("matrix units, prefetch 2", [&] { return run<true, 2>(q, w, xd, dxd, out, 1); }, true);
        go("matrix units, prefetch 4", [&] { return run<true, 4>(q, w, xd, dxd, out, 1); }, true);
        go("matrix, 2 tiles a thread", [&] { return run<true, 2>(q, w, xd, dxd, out, 2); }, true);
    }
}

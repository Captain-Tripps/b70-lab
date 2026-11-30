// Compile offline for bmg-g31 to compare the live DPCT operation with packed recentering.
#include <dpct/math.hpp>
#include <sycl/sycl.hpp>
#include <cstdint>

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL int __builtin_IB_dp4a_ss(int c, int a, int b, bool sat);
#endif

class Q6Dpct;
class Q6Packed;

template <bool Packed>
static inline int accumulate(uint32_t lo, uint32_t hi, const int* x) {
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t vil = (lo >> (4 * i)) & 0x0f0f0f0fu;
        const uint32_t vih = ((hi >> (4 * i)) << 4) & 0x30303030u;
        const uint32_t q = vil | vih;
        int vi;
        if constexpr (Packed) {
            vi = int((q + 0x60606060u) ^ 0x80808080u);
        } else {
            vi = dpct::vectorized_binary<sycl::char4>(q, 0x20202020u, dpct::sub_sat());
        }
#ifdef __SYCL_DEVICE_ONLY__
        sum = __builtin_IB_dp4a_ss(sum, vi, x[i], false);
#else
        sum += vi ^ x[i];
#endif
    }
    return sum;
}

void enqueue(sycl::queue& q, const uint32_t* low, const uint32_t* high, const int* x,
             int* baseline, int* packed) {
    const sycl::nd_range<1> range(4096, 256);
    q.parallel_for<Q6Dpct>(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t i = it.get_global_linear_id();
        baseline[i] = accumulate<false>(low[i], high[i], x + 2 * i);
    });
    q.parallel_for<Q6Packed>(range, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t i = it.get_global_linear_id();
        packed[i] = accumulate<true>(low[i], high[i], x + 2 * i);
    });
}

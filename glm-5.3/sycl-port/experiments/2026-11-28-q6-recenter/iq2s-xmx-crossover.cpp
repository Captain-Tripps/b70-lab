#include "gu2-kernels.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

extern "C" int maya_fg_grouped(void*, int, const void*, size_t, const float*, float*,
                               const int64_t*, int64_t, int64_t, int64_t);

int main() try {
    constexpr int kExperts = 8, kPool = 48, kInput = 4096, kHidden = 2048, kMaxTokens = 64;
    constexpr int kRows = 2 * kHidden, kXBlocks = kInput / 32, kGroups = kPool / kExperts;
    const size_t row_bytes = (kInput / QK_K) * sizeof(block_iq2_s);
    const size_t expert_bytes = kRows * row_bytes;
    sycl::queue queue(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::cout << "pci=" << queue.get_device().get_info<sycl::ext::intel::info::device::pci_address>() << '\n';
    std::mt19937 random(20261128);

    std::vector<uint8_t> pool(kPool * expert_bytes);
    for (uint8_t& value : pool) value = static_cast<uint8_t>(random());
    for (size_t byte = 0; byte < pool.size(); byte += sizeof(block_iq2_s)) {
        const uint16_t scale = sycl::bit_cast<uint16_t>(sycl::half((1 + random() % 7) / 1024.0f));
        std::memcpy(pool.data() + byte, &scale, sizeof(scale));
    }
    std::vector<block_q8_1> q8(kMaxTokens * kXBlocks);
    std::vector<float> activation(kMaxTokens * kInput);
    for (size_t b = 0; b < q8.size(); ++b) {
        constexpr float scale = 1.0f / 128.0f;
        int sum = 0;
        for (int lane = 0; lane < 32; ++lane) {
            const int code = static_cast<int>(random() % 255) - 127;
            q8[b].qs[lane] = static_cast<int8_t>(code);
            activation[b * 32 + lane] = scale * code;
            sum += code;
        }
        q8[b].ds = sycl::half2(scale, scale * sum);
    }

    auto* weights = sycl::malloc_device<uint8_t>(pool.size(), queue);
    auto* tab = sycl::malloc_device<uint32_t>(2048, queue);
    auto* vec_input = sycl::malloc_device<block_q8_1>(q8.size(), queue);
    auto* expert_ptr = sycl::malloc_device<uint64_t>(kPool, queue);
    const size_t half_output = kMaxTokens * kExperts * kHidden;
    auto* gate = sycl::malloc_device<float>(half_output, queue);
    auto* up = sycl::malloc_device<float>(half_output, queue);
    auto* xmx_input = sycl::malloc_device<float>(kMaxTokens * kExperts * kInput, queue);
    auto* xmx_output = sycl::malloc_device<float>(2 * half_output, queue);
    if (!weights || !tab || !vec_input || !expert_ptr || !gate || !up || !xmx_input || !xmx_output)
        throw std::runtime_error("Device allocation failed");

    uint64_t pointers[kPool];
    for (int i = 0; i < kPool; ++i) pointers[i] = reinterpret_cast<uint64_t>(weights + i * expert_bytes);
    queue.memcpy(weights, pool.data(), pool.size());
    queue.memcpy(tab, h_iq2s_grid, sizeof(h_iq2s_grid));
    queue.memcpy(vec_input, q8.data(), q8.size() * sizeof(block_q8_1));
    queue.memcpy(expert_ptr, pointers, sizeof(pointers)).wait_and_throw();

    for (int count : {1, 2, 4, 8, 16, 32, 64}) {
        std::vector<float> expert_input(count * kExperts * kInput);
        int64_t offsets[kExperts + 1];
        for (int expert = 0; expert < kExperts; ++expert) {
            offsets[expert] = expert * count;
            std::copy_n(activation.data(), count * kInput, expert_input.data() + expert * count * kInput);
        }
        offsets[kExperts] = kExperts * count;
        queue.memcpy(xmx_input, expert_input.data(), expert_input.size() * sizeof(float)).wait_and_throw();
        auto vector_launch = [&](int group) {
            for (int token = 0; token < count; ++token) {
                const size_t output_offset = token * kExperts * kHidden;
                const GuArgs args{expert_ptr + group * kExperts, vec_input + token * kXBlocks,
                                  gate + output_offset, up + output_offset, nullptr, kExperts, kInput, kHidden};
                gu2::launch<0, 2, 1>(queue, args, tab);
            }
        };
        auto xmx_launch = [&](int group) {
            return maya_fg_grouped(&queue, 22, weights + group * kExperts * expert_bytes, expert_bytes,
                                   xmx_input, xmx_output, offsets, kExperts, kRows, kInput) != 0;
        };
        vector_launch(0);
        const bool supported = xmx_launch(0);
        queue.wait_and_throw();
        auto measure = [&](bool xmx) {
            std::vector<double> samples;
            for (int i = 0; i < 24; ++i) {
                const int group = (i + 1) % kGroups;
                const auto start = std::chrono::steady_clock::now();
                if (xmx) {
                    if (!xmx_launch(group)) throw std::runtime_error("Grouped path changed dispatch");
                } else vector_launch(group);
                queue.wait_and_throw();
                samples.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            }
            std::sort(samples.begin(), samples.end());
            return (samples[11] + samples[12]) / 2;
        };
        const double vec_before = measure(false);
        if (!supported) {
            std::cout << "tokens=" << count << " vec_us=" << vec_before << " xmx=declined" << std::endl;
            continue;
        }
        const double xmx_first = measure(true), xmx_second = measure(true), vec_after = measure(false);
        vector_launch(0);
        if (!xmx_launch(0)) throw std::runtime_error("Grouped parity launch declined");
        std::vector<float> g(count * kExperts * kHidden), u(g.size()), x(g.size() * 2);
        queue.memcpy(g.data(), gate, g.size() * sizeof(float));
        queue.memcpy(u.data(), up, u.size() * sizeof(float));
        queue.memcpy(x.data(), xmx_output, x.size() * sizeof(float)).wait_and_throw();
        double max_difference = 0.0, max_value = 0.0;
        for (int token = 0; token < count; ++token) {
            for (int expert = 0; expert < kExperts; ++expert) {
                for (int row = 0; row < kRows; ++row) {
                    const size_t vi = (token * kExperts + expert) * kHidden + row % kHidden;
                    const double a = row < kHidden ? g[vi] : u[vi];
                    const double b = x[(expert * count + token) * kRows + row];
                    if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("Nonfinite output");
                    max_difference = std::max(max_difference, std::abs(a - b));
                    max_value = std::max(max_value, std::abs(a));
                }
            }
        }
        const double error = max_difference / max_value;
        std::cout << "tokens=" << count << " vec_before_us=" << vec_before << " vec_after_us=" << vec_after
                  << " xmx_first_us=" << xmx_first << " xmx_second_us=" << xmx_second
                  << " max_error_rel=" << error << std::endl;
        if (max_value == 0.0 || !std::isfinite(error) || error > 0.002)
            throw std::runtime_error("Vector and XMX outputs do not agree");
    }

    sycl::free(xmx_output, queue); sycl::free(xmx_input, queue);
    sycl::free(up, queue); sycl::free(gate, queue); sycl::free(expert_ptr, queue);
    sycl::free(vec_input, queue); sycl::free(tab, queue); sycl::free(weights, queue);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Crossover failed: " << error.what() << '\n';
    return 1;
}

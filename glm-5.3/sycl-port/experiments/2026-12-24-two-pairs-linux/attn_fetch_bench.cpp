#include <sycl/sycl.hpp>
#include <random>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <cstdio>
static void maya_attn_xmx(sycl::queue& q, const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel,
                          int n_sel_max, int NH, float scale, int T, float* ctx) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    constexpr int KV = 512, AX_HG = 16, AX_CH = 32, AX_LDL = KV + 16;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sQT(sycl::range<1>(KV * AX_HG), h);
        sycl::local_accessor<sycl::half, 1> sL(sycl::range<1>(AX_CH * AX_LDL), h);
        sycl::local_accessor<float, 1> sS(sycl::range<1>(2 * AX_CH * AX_HG), h);
        sycl::local_accessor<sycl::half, 1> sP(sycl::range<1>(AX_HG * AX_CH), h);
        sycl::local_accessor<float, 1> s_m(sycl::range<1>(AX_HG), h), s_l(sycl::range<1>(AX_HG), h), s_sc(sycl::range<1>(AX_HG), h);
        sycl::local_accessor<int, 1> s_cell(sycl::range<1>(AX_CH), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) (NH / AX_HG) * 128), sycl::range<2>(1, 128)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int t = (int) it.get_group(0), h0 = (int) it.get_group(1) * AX_HG, tid = (int) it.get_local_id(1);
            const int w = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int ns = n_sel[t];
            const int* cl = cells + (size_t) t * n_sel_max;
            // Q^T, packed: element (k, n) at ((k / 2) * 16 + n) * 2 + (k & 1)
            const float* qa = q_abs + ((size_t) t * NH + h0) * KV;
            for (int i = tid; i < AX_HG * KV; i += 128) {
                const int hd = i / KV, k = i - hd * KV;
                sQT[((k >> 1) * AX_HG + hd) * 2 + (k & 1)] = (sycl::half) qa[i];
            }
            if (tid < AX_HG) { s_m[tid] = -INFINITY; s_l[tid] = 0.0f; }
            // (hxacc) named locals, not acc[2][4]: Linux IGC rejects get_wi_data on joint_matrix array elements
            using AccJM = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16>;
            AccJM acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13;
            mx::joint_matrix_fill(sg, acc00, 0.0f); mx::joint_matrix_fill(sg, acc01, 0.0f);
            mx::joint_matrix_fill(sg, acc02, 0.0f); mx::joint_matrix_fill(sg, acc03, 0.0f);
            mx::joint_matrix_fill(sg, acc10, 0.0f); mx::joint_matrix_fill(sg, acc11, 0.0f);
            mx::joint_matrix_fill(sg, acc12, 0.0f); mx::joint_matrix_fill(sg, acc13, 0.0f);
            auto pL = sL.template get_multi_ptr<sycl::access::decorated::no>();
            auto pQ = sQT.template get_multi_ptr<sycl::access::decorated::no>();
            auto pP = sP.template get_multi_ptr<sycl::access::decorated::no>();
            const int mt = w & 3, ks = w >> 2;
            for (int s0 = 0; s0 < ns; s0 += AX_CH) {
                it.barrier(sycl::access::fence_space::local_space);
                if (tid < AX_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
                it.barrier(sycl::access::fence_space::local_space);
                for (int i = tid; i < AX_CH * (KV / 8); i += 128) {
                    const int s = i >> 6, c = i & 63;
                    const int cell = s_cell[s];
                    *(sycl::uint4*) &sL[s * AX_LDL + c * 8] =
                        cell < 0 ? sycl::uint4(0u, 0u, 0u, 0u) : ((const sycl::uint4*) (lat + (size_t) KV * cell))[c];
                }
                it.barrier(sycl::access::fence_space::local_space);
                {   // S^T partial: cells 8 mt.., K half ks
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> c;
                    mx::joint_matrix_fill(sg, c, 0.0f);
#pragma unroll 4
                    for (int kk = 0; kk < 16; ++kk) {
                        const int k0 = ks * 256 + kk * 16;
                        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, 16, mx::layout::row_major> ma;
                        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, 16, 16, mx::layout::ext_intel_packed> mb;
                        mx::joint_matrix_load(sg, ma, pL + (8 * mt) * AX_LDL + k0, AX_LDL);
                        mx::joint_matrix_load(sg, mb, pQ + (k0 / 2) * AX_HG * 2, AX_HG * 2);
                        mx::joint_matrix_mad(sg, c, ma, mb, c);
                    }
                    auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, c);   // lane = head, element i = cell 8 mt + i
#pragma unroll
                    for (int i = 0; i < 8; ++i) sS[(ks * AX_CH + 8 * mt + i) * AX_HG + lane] = (float) wd[i];
                }
                it.barrier(sycl::access::fence_space::local_space);
                {   // online softmax: head tid >> 3, cells 4 (tid & 7)..+3
                    const int hd = tid >> 3, g = tid & 7;
                    float v[4], mxv = -INFINITY;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c = 4 * g + j;
                        v[j] = s_cell[c] < 0 ? -INFINITY : (sS[c * AX_HG + hd] + sS[(AX_CH + c) * AX_HG + hd]) * scale;
                        mxv = sycl::fmax(mxv, v[j]);
                    }
                    const float m_old = s_m[hd];
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, sycl::permute_group_by_xor(sg, mxv, o));
                    const float m_new = sycl::fmax(m_old, mxv);
                    float sum = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float e = v[j] == -INFINITY ? 0.0f : sycl::native::exp(v[j] - m_new);
                        sum += e;
                        sP[hd * AX_CH + 4 * g + j] = (sycl::half) e;
                    }
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
                    if (g == 0) {
                        const float sc = m_old == -INFINITY ? 0.0f : sycl::native::exp(m_old - m_new);
                        s_sc[hd] = sc; s_l[hd] = s_l[hd] * sc + sum; s_m[hd] = m_new;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                // O (heads x columns 64 w..) *= scale per head; O += P . L
                {
                    float sc0[8], sc1[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) { sc0[i] = s_sc[i]; sc1[i] = s_sc[8 + i]; }
                    auto scale_jm = [&](AccJM& jm, const float* sc) {
                        auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, jm);
#pragma unroll
                        for (int i = 0; i < 8; ++i) wd[i] = (float) wd[i] * sc[i];
                    };
                    scale_jm(acc00, sc0); scale_jm(acc01, sc0); scale_jm(acc02, sc0); scale_jm(acc03, sc0);
                    scale_jm(acc10, sc1); scale_jm(acc11, sc1); scale_jm(acc12, sc1); scale_jm(acc13, sc1);
                }
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, 16, mx::layout::row_major> pa0, pa1;
                    mx::joint_matrix_load(sg, pa0, pP + 0 * AX_CH + 16 * kk, AX_CH);
                    mx::joint_matrix_load(sg, pa1, pP + 8 * AX_CH + 16 * kk, AX_CH);
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, 16, 16, mx::layout::row_major> lb0, lb1, lb2, lb3;
                    mx::joint_matrix_load(sg, lb0, pL + (16 * kk) * AX_LDL + 64 * w + 0, AX_LDL);
                    mx::joint_matrix_load(sg, lb1, pL + (16 * kk) * AX_LDL + 64 * w + 16, AX_LDL);
                    mx::joint_matrix_load(sg, lb2, pL + (16 * kk) * AX_LDL + 64 * w + 32, AX_LDL);
                    mx::joint_matrix_load(sg, lb3, pL + (16 * kk) * AX_LDL + 64 * w + 48, AX_LDL);
                    mx::joint_matrix_mad(sg, acc00, pa0, lb0, acc00);
                    mx::joint_matrix_mad(sg, acc01, pa0, lb1, acc01);
                    mx::joint_matrix_mad(sg, acc02, pa0, lb2, acc02);
                    mx::joint_matrix_mad(sg, acc03, pa0, lb3, acc03);
                    mx::joint_matrix_mad(sg, acc10, pa1, lb0, acc10);
                    mx::joint_matrix_mad(sg, acc11, pa1, lb1, acc11);
                    mx::joint_matrix_mad(sg, acc12, pa1, lb2, acc12);
                    mx::joint_matrix_mad(sg, acc13, pa1, lb3, acc13);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            {
                float inv0[8], inv1[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float L0 = s_l[i], L1 = s_l[8 + i];
                    inv0[i] = L0 > 0.0f ? 1.0f / L0 : 0.0f;
                    inv1[i] = L1 > 0.0f ? 1.0f / L1 : 0.0f;
                }
                auto finish = [&](AccJM& jm, const float* inv, int a, int b) {
                    auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, jm);
#pragma unroll
                    for (int i = 0; i < 8; ++i) wd[i] = (float) wd[i] * inv[i];
                    float* o = ctx + ((size_t) t * NH + h0 + 8 * a) * KV + 64 * w + 16 * b;
                    mx::joint_matrix_store(sg, jm,
                                           sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(o),
                                           KV, mx::layout::row_major);
                };
                finish(acc00, inv0, 0, 0); finish(acc01, inv0, 0, 1); finish(acc02, inv0, 0, 2); finish(acc03, inv0, 0, 3);
                finish(acc10, inv1, 1, 0); finish(acc11, inv1, 1, 1); finish(acc12, inv1, 1, 2); finish(acc13, inv1, 1, 3);
            }
        });
    });
}

template <int HB, int GA> static void attn_shared(sycl::queue& q, const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel,
                          int n_sel_max, int NH, float scale, int T, float* ctx) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    constexpr int KV = 512, AX_HG = 16, AX_CH = 32, AX_LDL = KV + 16;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sQT(sycl::range<1>(HB * KV * AX_HG), h);
        sycl::local_accessor<sycl::half, 1> sL(sycl::range<1>(AX_CH * AX_LDL), h);
        sycl::local_accessor<float, 1> sS(sycl::range<1>(HB * 2 * AX_CH * AX_HG), h);
        sycl::local_accessor<sycl::half, 1> sP(sycl::range<1>(HB * AX_HG * AX_CH), h);
        sycl::local_accessor<float, 1> s_m(sycl::range<1>(HB * AX_HG), h), s_l(sycl::range<1>(HB * AX_HG), h), s_sc(sycl::range<1>(HB * AX_HG), h);
        sycl::local_accessor<int, 1> s_cell(sycl::range<1>(AX_CH), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) (NH / AX_HG) * 128), sycl::range<2>(1, HB * 128)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int t = (int) it.get_group(0), gid = (int) it.get_local_id(1), hb = gid >> 7, tid = gid & 127, h0 = ((int) it.get_group(1) * HB + hb) * AX_HG;
            const int w = (int) sg.get_group_linear_id() & 7, lane = (int) sg.get_local_linear_id();
            const int ns = n_sel[t];
            const int* cl = cells + (size_t) t * n_sel_max;
            // Q^T, packed: element (k, n) at ((k / 2) * 16 + n) * 2 + (k & 1)
            const float* qa = q_abs + ((size_t) t * NH + h0) * KV;
            for (int i = tid; i < AX_HG * KV; i += 128) {
                const int hd = i / KV, k = i - hd * KV;
                sQT[hb * KV * AX_HG + ((k >> 1) * AX_HG + hd) * 2 + (k & 1)] = (sycl::half) qa[i];
            }
            if (tid < AX_HG) { s_m[hb * AX_HG + tid] = -INFINITY; s_l[hb * AX_HG + tid] = 0.0f; }
            // (hxacc) named locals, not acc[2][4]: Linux IGC rejects get_wi_data on joint_matrix array elements
            using AccJM = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16>;
            AccJM acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13;
            mx::joint_matrix_fill(sg, acc00, 0.0f); mx::joint_matrix_fill(sg, acc01, 0.0f);
            mx::joint_matrix_fill(sg, acc02, 0.0f); mx::joint_matrix_fill(sg, acc03, 0.0f);
            mx::joint_matrix_fill(sg, acc10, 0.0f); mx::joint_matrix_fill(sg, acc11, 0.0f);
            mx::joint_matrix_fill(sg, acc12, 0.0f); mx::joint_matrix_fill(sg, acc13, 0.0f);
            auto pL = sL.template get_multi_ptr<sycl::access::decorated::no>();
            auto pQ = sQT.template get_multi_ptr<sycl::access::decorated::no>() + hb * KV * AX_HG;
            auto pP = sP.template get_multi_ptr<sycl::access::decorated::no>() + hb * AX_HG * AX_CH;
            const int so = hb * 2 * AX_CH * AX_HG, po = hb * AX_HG * AX_CH, mo = hb * AX_HG;
            const int mt = w & 3, ks = w >> 2;
            for (int s0 = 0; s0 < ns; s0 += AX_CH) {
                it.barrier(sycl::access::fence_space::local_space);
                if (gid < AX_CH) s_cell[gid] = s0 + tid < ns ? cl[s0 + tid] : -1;
                it.barrier(sycl::access::fence_space::local_space);
                if constexpr (GA == 0) {
                for (int i = gid; i < AX_CH * (KV / 8); i += HB * 128) {
                    const int s = i >> 6, c = i & 63;
                    const int cell = s_cell[s];
                    *(sycl::uint4*) &sL[s * AX_LDL + c * 8] =
                        cell < 0 ? sycl::uint4(0u, 0u, 0u, 0u) : ((const sycl::uint4*) (lat + (size_t) KV * cell))[c];
                }
                } else {
                for (int b = (int) sg.get_group_linear_id(); b < AX_CH * 2; b += HB * 8) {   // 512 bytes a sub-group
                    const int s = b >> 1, cell = s_cell[s];
                    sycl::vec<uint32_t, 8> v(0u);
                    if (cell >= 0) v = sg.load<8>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>((const uint32_t*) (lat + (size_t) KV * cell) + (b & 1) * 128));
                    sycl::uint* o = (sycl::uint*) &sL[s * AX_LDL + (b & 1) * 256];
#pragma unroll
                    for (int k = 0; k < 8; ++k) o[k * 16 + lane] = v[k];
                }
                }
                it.barrier(sycl::access::fence_space::local_space);
                {   // S^T partial: cells 8 mt.., K half ks
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> c;
                    mx::joint_matrix_fill(sg, c, 0.0f);
#pragma unroll 4
                    for (int kk = 0; kk < 16; ++kk) {
                        const int k0 = ks * 256 + kk * 16;
                        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, 16, mx::layout::row_major> ma;
                        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, 16, 16, mx::layout::ext_intel_packed> mb;
                        mx::joint_matrix_load(sg, ma, pL + (8 * mt) * AX_LDL + k0, AX_LDL);
                        mx::joint_matrix_load(sg, mb, pQ + (k0 / 2) * AX_HG * 2, AX_HG * 2);
                        mx::joint_matrix_mad(sg, c, ma, mb, c);
                    }
                    auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, c);   // lane = head, element i = cell 8 mt + i
#pragma unroll
                    for (int i = 0; i < 8; ++i) sS[so + (ks * AX_CH + 8 * mt + i) * AX_HG + lane] = (float) wd[i];
                }
                it.barrier(sycl::access::fence_space::local_space);
                {   // online softmax: head tid >> 3, cells 4 (tid & 7)..+3
                    const int hd = tid >> 3, g = tid & 7;
                    float v[4], mxv = -INFINITY;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c = 4 * g + j;
                        v[j] = s_cell[c] < 0 ? -INFINITY : (sS[so + c * AX_HG + hd] + sS[so + (AX_CH + c) * AX_HG + hd]) * scale;
                        mxv = sycl::fmax(mxv, v[j]);
                    }
                    const float m_old = s_m[mo + hd];
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, sycl::permute_group_by_xor(sg, mxv, o));
                    const float m_new = sycl::fmax(m_old, mxv);
                    float sum = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float e = v[j] == -INFINITY ? 0.0f : sycl::native::exp(v[j] - m_new);
                        sum += e;
                        sP[po + hd * AX_CH + 4 * g + j] = (sycl::half) e;
                    }
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
                    if (g == 0) {
                        const float sc = m_old == -INFINITY ? 0.0f : sycl::native::exp(m_old - m_new);
                        s_sc[mo + hd] = sc; s_l[mo + hd] = s_l[mo + hd] * sc + sum; s_m[mo + hd] = m_new;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                // O (heads x columns 64 w..) *= scale per head; O += P . L
                {
                    float sc0[8], sc1[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) { sc0[i] = s_sc[mo + i]; sc1[i] = s_sc[mo + 8 + i]; }
                    auto scale_jm = [&](AccJM& jm, const float* sc) {
                        auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, jm);
#pragma unroll
                        for (int i = 0; i < 8; ++i) wd[i] = (float) wd[i] * sc[i];
                    };
                    scale_jm(acc00, sc0); scale_jm(acc01, sc0); scale_jm(acc02, sc0); scale_jm(acc03, sc0);
                    scale_jm(acc10, sc1); scale_jm(acc11, sc1); scale_jm(acc12, sc1); scale_jm(acc13, sc1);
                }
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, 16, mx::layout::row_major> pa0, pa1;
                    mx::joint_matrix_load(sg, pa0, pP + 0 * AX_CH + 16 * kk, AX_CH);
                    mx::joint_matrix_load(sg, pa1, pP + 8 * AX_CH + 16 * kk, AX_CH);
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, 16, 16, mx::layout::row_major> lb0, lb1, lb2, lb3;
                    mx::joint_matrix_load(sg, lb0, pL + (16 * kk) * AX_LDL + 64 * w + 0, AX_LDL);
                    mx::joint_matrix_load(sg, lb1, pL + (16 * kk) * AX_LDL + 64 * w + 16, AX_LDL);
                    mx::joint_matrix_load(sg, lb2, pL + (16 * kk) * AX_LDL + 64 * w + 32, AX_LDL);
                    mx::joint_matrix_load(sg, lb3, pL + (16 * kk) * AX_LDL + 64 * w + 48, AX_LDL);
                    mx::joint_matrix_mad(sg, acc00, pa0, lb0, acc00);
                    mx::joint_matrix_mad(sg, acc01, pa0, lb1, acc01);
                    mx::joint_matrix_mad(sg, acc02, pa0, lb2, acc02);
                    mx::joint_matrix_mad(sg, acc03, pa0, lb3, acc03);
                    mx::joint_matrix_mad(sg, acc10, pa1, lb0, acc10);
                    mx::joint_matrix_mad(sg, acc11, pa1, lb1, acc11);
                    mx::joint_matrix_mad(sg, acc12, pa1, lb2, acc12);
                    mx::joint_matrix_mad(sg, acc13, pa1, lb3, acc13);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            {
                float inv0[8], inv1[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float L0 = s_l[mo + i], L1 = s_l[mo + 8 + i];
                    inv0[i] = L0 > 0.0f ? 1.0f / L0 : 0.0f;
                    inv1[i] = L1 > 0.0f ? 1.0f / L1 : 0.0f;
                }
                auto finish = [&](AccJM& jm, const float* inv, int a, int b) {
                    auto wd = sycl::ext::oneapi::detail::get_wi_data(sg, jm);
#pragma unroll
                    for (int i = 0; i < 8; ++i) wd[i] = (float) wd[i] * inv[i];
                    float* o = ctx + ((size_t) t * NH + h0 + 8 * a) * KV + 64 * w + 16 * b;
                    mx::joint_matrix_store(sg, jm,
                                           sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(o),
                                           KV, mx::layout::row_major);
                };
                finish(acc00, inv0, 0, 0); finish(acc01, inv0, 0, 1); finish(acc02, inv0, 0, 2); finish(acc03, inv0, 0, 3);
                finish(acc10, inv1, 1, 0); finish(acc11, inv1, 1, 1); finish(acc12, inv1, 1, 2); finish(acc13, inv1, 1, 3);
            }
        });
    });
}

int main() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
    const int KV = 512, NS = 2051;
    std::mt19937 g(7); std::normal_distribution<float> nd(0, 1);
    for (int NH : {32, 64}) {
        const int T = NH == 32 ? 1024 : 512, CTX = 30000;
        std::vector<float> qh((size_t) T * NH * KV); for (auto& v : qh) v = nd(g);
        std::vector<sycl::half> lh((size_t) CTX * KV); for (auto& v : lh) v = nd(g);
        std::vector<int> ch((size_t) T * NS), nh(T);
        for (int t = 0; t < T; ++t) {   // pools of 4 neighbours, in order, as the engine picks them
            std::vector<int> p(CTX / 4 - 1); std::iota(p.begin(), p.end(), 0); 
            for (int k = 0; k < 512; ++k) std::swap(p[k], p[k + g() % (p.size() - k)]);
            std::sort(p.begin(), p.begin() + 512);
            for (int k = 0; k < 2048; ++k) ch[(size_t) t * NS + k] = p[k / 4] * 4 + k % 4;
            nh[t] = 2048 + t % 4; for (int k = 2048; k < NS; ++k) ch[(size_t) t * NS + k] = CTX - 4 + k - 2048;
        }
        float* qa = sycl::malloc_device<float>(qh.size(), q); auto* l = sycl::malloc_device<sycl::half>(lh.size(), q);
        int* c = sycl::malloc_device<int>(ch.size(), q); int* n = sycl::malloc_device<int>(T, q);
        float* o = sycl::malloc_device<float>(qh.size(), q);
        q.copy(qh.data(), qa, qh.size()); q.copy(lh.data(), l, lh.size()); q.copy(ch.data(), c, ch.size()); q.copy(nh.data(), n, T); q.wait();
        std::vector<float> ref(qh.size()), got(qh.size());
        auto arm = [&](const char* nm, auto f, bool first) {
            std::vector<double> ms;
            for (int i = 0; i < 9; ++i) { auto a = std::chrono::steady_clock::now(); f(); q.wait(); ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); }
            std::sort(ms.begin(), ms.end());
            q.copy(o, first ? ref.data() : got.data(), got.size()).wait();
            double d = 0, s = 0; size_t bad = 0; if (!first) for (size_t i = 0; i < got.size(); ++i) { d += (got[i] - ref[i]) * (double) (got[i] - ref[i]); s += ref[i] * (double) ref[i]; bad += got[i] != ref[i]; }
            std::printf("heads %d words %d %-22s median %.2f ms (best %.2f) %s\n", NH, T, nm, ms[4], ms[0], first ? "reference" : (bad == 0 ? "identical" : (std::to_string(bad) + " differ, rel " + std::to_string(std::sqrt(d / s))).c_str()));
            std::fflush(stdout); q.memset(o, 0, got.size() * 4).wait();
        };
        const float sc = 1.0f / 16;
        const uint16_t* L = (const uint16_t*) l;
        arm("today", [&] { maya_attn_xmx(q, qa, L, c, n, NS, NH, sc, T, o); }, true);
        arm("16 heads, block read", [&] { attn_shared<1, 1>(q, qa, L, c, n, NS, NH, sc, T, o); }, false);
        arm("32 heads share", [&] { attn_shared<2, 0>(q, qa, L, c, n, NS, NH, sc, T, o); }, false);
        arm("32 share, block read", [&] { attn_shared<2, 1>(q, qa, L, c, n, NS, NH, sc, T, o); }, false);
        if (NH == 64) { arm("64 heads share", [&] { attn_shared<4, 0>(q, qa, L, c, n, NS, NH, sc, T, o); }, false);
                        arm("64 share, block read", [&] { attn_shared<4, 1>(q, qa, L, c, n, NS, NH, sc, T, o); }, false); }
        arm("today again", [&] { maya_attn_xmx(q, qa, L, c, n, NS, NH, sc, T, o); }, false);
        for (void* p : {(void*) qa, (void*) l, (void*) c, (void*) n, (void*) o}) sycl::free(p, q);
    }
}

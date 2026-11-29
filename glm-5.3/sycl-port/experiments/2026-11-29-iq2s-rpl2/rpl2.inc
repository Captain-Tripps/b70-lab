// ---- RPL2: one row a lane, like RPL, but one 82-byte block a step: 21 words live per row instead of 41 (the pair).
// Block kb of a 4-aligned row starts at byte 82 * kb: even blocks at a word boundary (phase 0), odd blocks 2 bytes
// past one (phase 2, words 20..40 of the pair).  Gate and up are loaded and consumed one block at a time, so one
// 21-word buffer is live.  Same integer math as RPL; float order differs from the live kernel (not bit-exact).
template <int OFF, int N>
inline uint32_t w32n(const uint32_t (&q)[N]) {
    static_assert(OFF / 4 + (OFF % 4 != 0) < N, "w32n past the buffer");
    if constexpr (OFF % 4 == 0) return q[OFF / 4];
    else return (q[OFF / 4] >> (8 * (OFF % 4))) | (q[OFF / 4 + 1] << (32 - 8 * (OFF % 4)));
}
template <int OFF, int N>
inline uint32_t w8n(const uint32_t (&q)[N]) { return (q[OFF / 4] >> (8 * (OFF % 4))) & 0xFFu; }

template <int B, int KI>
inline int sub_rpl2(const uint32_t (&q)[21], const int* xu, const uint32_t* tab) {
    const uint32_t qs_packed = w32n<B + 2 + 4 * KI>(q);
    const uint32_t signs_packed = w32n<B + 34 + 4 * KI>(q);
    const uint32_t qh = w8n<B + 66 + KI>(q);
    const uint32_t sc = w8n<B + 74 + KI>(q);
    const int ls0 = (int) (sc & 0x0F), ls1 = (int) (sc >> 4);
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::uint2 g = ((const sycl::uint2*) tab)[((qs_packed >> (4 * l0)) & 0xFFu) | ((qh << (8 - l0)) & 0x300u)];
        const uint32_t sgm = (signs_packed >> (4 * l0)) & 0xFFu;
        const uint32_t p0 = spread4f(sgm & 0x0Fu), p1 = spread4f(sgm >> 4);
        const int gl = (int) ((g.x() ^ ((p0 << 8) - p0)) + p0);
        const int gh = (int) ((g.y() ^ ((p1 << 8) - p1)) + p1);
        if (l0 < 4) {
            sumi0 = dp4a(gl, xu[l0 + 0], sumi0);
            sumi0 = dp4a(gh, xu[l0 + 1], sumi0);
        } else {
            sumi1 = dp4a(gl, xu[l0 + 0], sumi1);
            sumi1 = dp4a(gh, xu[l0 + 1], sumi1);
        }
    }
    return (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
}

// one block (8 sub-blocks of 32) of one row: sum over sub-blocks of d_w * d_x[ki] * sumi[ki]
template <int B>
inline float block_rpl2(const uint32_t (&q)[21], const block_q8_1* xb, const uint32_t* tab) {
    float s = 0.0f;
    s += (float) xb[0].ds.x() * (float) sub_rpl2<B, 0>(q, (const int*) xb[0].qs, tab);
    s += (float) xb[1].ds.x() * (float) sub_rpl2<B, 1>(q, (const int*) xb[1].qs, tab);
    s += (float) xb[2].ds.x() * (float) sub_rpl2<B, 2>(q, (const int*) xb[2].qs, tab);
    s += (float) xb[3].ds.x() * (float) sub_rpl2<B, 3>(q, (const int*) xb[3].qs, tab);
    s += (float) xb[4].ds.x() * (float) sub_rpl2<B, 4>(q, (const int*) xb[4].qs, tab);
    s += (float) xb[5].ds.x() * (float) sub_rpl2<B, 5>(q, (const int*) xb[5].qs, tab);
    s += (float) xb[6].ds.x() * (float) sub_rpl2<B, 6>(q, (const int*) xb[6].qs, tab);
    s += (float) xb[7].ds.x() * (float) sub_rpl2<B, 7>(q, (const int*) xb[7].qs, tab);
    return h2f((uint16_t) (w32n<B>(q) & 0xFFFFu)) * s;
}

template <int SG, int KS>
void launch_rpl2(sycl::queue& q, const GuArgs& a, const uint32_t* tab_g) {
    constexpr int NSG = 8, RG = NSG / KS, WR = SG * RG;   // 8 sub-groups: RG row groups x KS K-splits
    const uint32_t rb = (uint32_t) (a.n_embd / QK_K) * (uint32_t) sizeof(block_iq2_s);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_tab(sycl::range<1>(2048), h);
        sycl::local_accessor<float, 1> s_g(sycl::range<1>(KS * WR), h), s_u(sycl::range<1>(KS * WR), h);
        const GuArgs A = a;
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(A.k, (A.n_ff / WR) * NSG * SG), sycl::range<2>(1, NSG * SG)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int ei = (int) it.get_group(0), tid = (int) it.get_local_id(1);
            const int lane = tid % SG, sgi = tid / SG, rgi = sgi % RG, ksi = sgi / RG;
            for (int i = tid; i < 2048; i += NSG * SG) s_tab[i] = tab_g[i];
            sycl::group_barrier(it.get_group());
            const uint32_t* tab = &s_tab[0];
            const int r = (int) it.get_group(1) * WR + rgi * SG + lane;
            const uint32_t* blob = (const uint32_t*) A.plan[ei];
            const uint32_t* pg = blob + (size_t) r * (rb / 4);                       // this lane's gate row (words)
            const uint32_t* pu = blob + (size_t) (A.n_ff + r) * (rb / 4);            // and up row
            const int nb = A.n_embd / QK_K, per = nb / KS, kb0 = ksi * per;
            float ag = 0.0f, au = 0.0f;
#pragma unroll 1
            for (int kb = kb0; kb < kb0 + per; kb += 2) {
                const block_q8_1* xb = A.x + kb * 8;
                const uint32_t w0 = (uint32_t) kb * 41u / 2u;                         // word of the pair's start
                uint32_t qw[21];
#pragma unroll
                for (int i = 0; i < 21; ++i) qw[i] = pg[w0 + i];
                ag += block_rpl2<0>(qw, xb, tab);
#pragma unroll
                for (int i = 0; i < 21; ++i) qw[i] = pu[w0 + i];
                au += block_rpl2<0>(qw, xb, tab);
#pragma unroll
                for (int i = 0; i < 21; ++i) qw[i] = pg[w0 + 20 + i];
                ag += block_rpl2<2>(qw, xb + 8, tab);
#pragma unroll
                for (int i = 0; i < 21; ++i) qw[i] = pu[w0 + 20 + i];
                au += block_rpl2<2>(qw, xb + 8, tab);
            }
            if constexpr (KS == 1) {
                A.g[(size_t) ei * A.n_ff + r] = ag;
                A.u[(size_t) ei * A.n_ff + r] = au;
            } else {
                const int lr = rgi * SG + lane;
                s_g[ksi * WR + lr] = ag;
                s_u[ksi * WR + lr] = au;
                sycl::group_barrier(it.get_group());
                if (ksi == 0) {
                    float g = s_g[lr], u = s_u[lr];
#pragma unroll
                    for (int s = 1; s < KS; ++s) { g += s_g[s * WR + lr]; u += s_u[s * WR + lr]; }
                    A.g[(size_t) ei * A.n_ff + r] = g;
                    A.u[(size_t) ei * A.n_ff + r] = u;
                }
            }
        });
    });
}


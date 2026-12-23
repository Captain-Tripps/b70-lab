// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_one.inc - attention-in (nine jobs) as ONE job (DS4_ONE=1); 1-4 tokens, one machine (4x B70), one model (DeepSeek V4.1 Flash).
// 32 groups of 64 threads stay on the card for five steps; a hand-over = the group's hardware barrier + one thread a group at
// the card's counter.  Included by ds4_kernels.dp.cpp after ds4_hcx.inc.
namespace one {
namespace es = sycl::ext::intel::esimd;
constexpr int G = 32, NT = G * 64, D = 5120, H = 4, M = 24, C = 64, N = 80, P = 32;
constexpr int QA = 1280, HD = 512, WIN = 128, HQ = 8192, RD = 64, TILE = 128, MT = 6;   // (MT: tokens a pass at most)
// the inputs of dot(), a token apart: words, sums, scales
template <int K> constexpr int XW = K == D ? 1280 : 512;
template <int K> constexpr int XS = K == D ? 512 : 128;
template <int K> constexpr int XD = K == D ? 192 : 64;
struct Buf { const float* fr[2] = {}; long long at[2] = {-1, -1}; int nt[2] = {}; float *part, *x2, *xr, *cs, *xd, *qd, *raw; uint32_t *xt, *qt, *cnt, *err; float *xg; int *xs, *qs; };
inline Buf& buf(dpct::queue_ptr s) {
    static std::mutex mu; static std::map<dpct::queue_ptr, Buf> all;
    std::lock_guard<std::mutex> g(mu);
    auto it = all.find(s); if (it != all.end()) return it->second;
    Buf b; auto f = [&](size_t n) { return sycl::aligned_alloc_device<float>(4096, n, *s); };
    b.part = f(MT * N * P); b.x2 = f(MT * 128); b.xr = f(MT * D); b.cs = f(2 * MT * 64); b.xd = f(MT * XD<D>); b.qd = f(MT * XD<QA>); b.raw = f(MT * QA); b.xg = f(MT * D);
    b.xt = (uint32_t*) f(MT * XW<D>); b.qt = (uint32_t*) f(MT * XW<QA>); b.xs = (int*) f(MT * XS<D>); b.qs = (int*) f(MT * XS<QA>);
    b.cnt = (uint32_t*) f(16 * 64); b.err = sycl::malloc_host<uint32_t>(16, *s); b.err[0] = 0;
    s->memset(b.cnt, 0, 16 * 256).wait();
    return all[s] = b;
}
template <int W> using F = es::simd<float, W>;
template <int W> SYCL_ESIMD_FUNCTION inline F<W> dv(F<W> a, F<W> b) { return es::div_ieee<float, W>(a, b); }
template <int W> SYCL_ESIMD_FUNCTION inline F<W> fm(F<W> a, F<W> b, F<W> c) { return sycl::ext::intel::experimental::esimd::fma<float, W>(a, b, c); }
// a sum in the order of the sub-group's xor steps
template <int W> SYCL_ESIMD_FUNCTION inline float xsum(F<W> v) {
    if constexpr (W == 1) return (float) v[0];
    else { F<W / 2> r = v.template select<W / 2, 1>(0) + v.template select<W / 2, 1>(W / 2); return xsum<W / 2>(r); }
}
SYCL_ESIMD_FUNCTION inline float rs(F<1> v) { const float s = v[0]; F<16> w = s, r = es::rsqrt(w); return r[0]; }
// |v|^2 of L values as finish_vec's 256 lanes add it
template <int L> SYCL_ESIMD_FUNCTION inline float norm2(const float* p, bool fused) {
    F<8> red;
    for (int w = 0; w < 8; ++w) {
        F<32> a = 0.f;
        for (int j = 0; j < L / 256; ++j) { F<32> r = es::block_load<float, 32>(p + j * 256 + w * 32); if (fused) a = fm<32>(r, r, a); else { F<32> q = r * r; a = a + q; } }
        red[w] = xsum<32>(a);
    }
    return xsum<8>(red);
}
// N0 values in block loads of sizes the card has
template <class V, int N0> SYCL_ESIMD_FUNCTION inline es::simd<V, N0> ld(const V* p) {
    if constexpr (N0 == 64 || N0 == 32 || N0 == 16 || N0 == 8 || N0 == 4 || N0 == 2 || N0 == 1) return es::block_load<V, N0>(p);
    else { constexpr int A = N0 > 64 ? 64 : N0 > 32 ? 32 : N0 > 16 ? 16 : N0 > 8 ? 8 : N0 > 4 ? 4 : N0 > 2 ? 2 : 1; es::simd<V, N0> r; r.template select<A, 1>(0) = es::block_load<V, A>(p); r.template select<N0 - A, 1>(A) = ld<V, N0 - A>(p + A); return r; }
}
// one row (K / 32 blocks of 32) of a Q6_K matrix in the 128-row tile layout, on an int8 input turned word-major
template <int K, int NC> SYCL_ESIMD_FUNCTION inline F<NC> dot(const uint8_t* w, int row, const uint32_t* xt, const int* xs, const float* xd) {
    constexpr int nb = K / 256, nsb = K / 32, nf = nsb / 32, nv = nsb - nf * 32;
    constexpr unsigned oQH = TILE * nf * 512, oSC = oQH + TILE * nf * 256, oTL = oSC + TILE * nf * 64, oTH = oTL + TILE * nv * 16, oTS = oTH + TILE * nv * 8, oD = oTS + TILE * nv * 2;
    const uint8_t* b = w + (size_t) (row / TILE) * TILE * (size_t) nb * 210; const unsigned rr = row % TILE;
    const unsigned da = oD + rr * nb * 2;   // (nb odd: 2-byte aligned)
    es::simd<uint32_t, 16> dr = es::block_load<uint32_t, 16>((const uint32_t*) (b + (da & ~3u)));
    es::simd<sycl::half, 24> dh = dr.template bit_cast_view<sycl::half>().template select<24, 1>((da & 2u) >> 1);
    F<24> df = es::convert<float>(dh);
    F<32> acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    auto part = [&](auto wn, const uint8_t* pl, const uint8_t* ph, const uint8_t* ps, int ch) SYCL_ESIMD_FUNCTION {
        constexpr int W = decltype(wn)::value;
        es::simd<uint32_t, W * 4> l; es::simd<uint32_t, W * 2> h;
        l = ld<uint32_t, W * 4>((const uint32_t*) pl); h = ld<uint32_t, W * 2>((const uint32_t*) ph);
        es::simd<uint32_t, W / 2> sw = ld<uint32_t, W / 2>((const uint32_t*) ps);
        es::simd<int8_t, W * 2> sb = sw.template bit_cast_view<int8_t>();
        es::simd<int, W> s0 = sb.template select<W, 2>(0), s1 = sb.template select<W, 2>(1);
        es::simd<int, W> v[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            es::simd<uint32_t, W> lw = l.template select<W, 1>((t & 3) * W), hw = h.template select<W, 1>((t & 1) * W);
            es::simd<uint32_t, W> u = ((lw >> (4 * (t >> 2))) & 0x0f0f0f0fu) | (((hw >> (2 * (t >> 1))) & 0x03030303u) << 4);
            v[t] = u.template bit_cast_view<int>();
        }
        F<W> d;
#pragma unroll
        for (int q = 0; q < W / 8; ++q) d.template select<8, 1>(q * 8) = (float) df[ch * 4 + q];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            es::simd<int, W> r[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                es::simd<int, W> a = ld<int, W>(xs + c * XS<K> + ch * 64 + k * 32);   // (-32 times the block half's sum)
#pragma unroll
                for (int j = 0; j < 4; ++j) { es::simd<int, W> xi = ld<int, W>((const int*) xt + c * XW<K> + ch * 256 + (k * 4 + j) * 32); a = es::dp4a<int>(a, v[k * 4 + j], xi); }
                r[k] = a;
            }
            es::simd<int, W> sm = s0 * r[0] + s1 * r[1];
            F<W> pr = d * F<W>(sm), xv = ld<float, W>(xd + c * XD<K> + ch * 32), ac = acc[c].template select<W, 1>(0);
            acc[c].template select<W, 1>(0) = fm<W>(xv, pr, ac);
        }
    };
    for (int ch = 0; ch < nf; ++ch) { const unsigned ci = rr * nf + ch; part(std::integral_constant<int, 32>{}, b + ci * 512, b + oQH + ci * 256, b + oSC + ci * 64, ch); }
    if constexpr (nv > 0) part(std::integral_constant<int, nv>{}, b + oTL + rr * nv * 16, b + oTH + rr * nv * 8, b + oTS + rr * nv * 2, nf);
    F<NC> y;
#pragma unroll
    for (int c = 0; c < NC; ++c) { F<16> v = acc[c].template select<16, 1>(0) + acc[c].template select<16, 1>(16); y[c] = xsum<16>(v); }
    return y;
}
// 32 values rounded to int8 and laid out for dot(): block kb of the input
SYCL_ESIMD_FUNCTION inline void put_q8(F<32> u, int kb, uint32_t* xt, int* xs, float* xd, bool ieee) {
    F<32> au = es::abs(u); const float am = es::hmax<float>(au);
    F<1> sc1 = ieee ? dv<1>(F<1>(am), F<1>(127.f)) : F<1>(F<1>(am) / 127.f); const float sc = sc1[0];
    es::simd<int8_t, 32> qv = 0;
    if (am > 0.f) { F<32> t = ieee ? dv<32>(u, F<32>(sc)) : F<32>(u / sc); qv = es::simd<int8_t, 32>(es::simd<int, 32>(es::rnde<float, 32>(t))); }
    es::simd<uint32_t, 8> wd = qv.template bit_cast_view<uint32_t>(); es::simd<int, 32> qi = qv;
    const int ch = kb >> 5, L = kb & 31;
#pragma unroll
    for (int t = 0; t < 8; ++t) xt[ch * 256 + t * 32 + L] = (uint32_t) wd[t];
    es::simd<int, 16> a = qi.template select<16, 1>(0), b = qi.template select<16, 1>(16);
    xs[ch * 64 + L] = -32 * es::reduce<int>(a, std::plus<>()); xs[ch * 64 + 32 + L] = -32 * es::reduce<int>(b, std::plus<>());
    xd[kb] = sc;
}
SYCL_ESIMD_FUNCTION inline void solve(const HcFuse& a, const float* part, int tk) {   // (hcx::late_solve, row tk)
    F<P> p = 0.f;
    for (int k = 0; k < N; ++k) p += es::block_load<float, P>(part + (tk * N + k) * P);
    F<1> iv = es::rsqrt(F<1>((float) p[M] / (float) (H * D) + a.eps));
    p *= (float) iv[0];
    F<M> b = es::block_load<float, M>(a.base); F<4> sc = es::block_load<float, 4>(a.scale);
    F<4> pr = 1.f / (1.f + es::exp(-(p.template select<4, 1>(0) * (float) sc[0] + b.template select<4, 1>(0)))) + a.hc_eps;
    F<4> po = 2.f / (1.f + es::exp(-(p.template select<4, 1>(4) * (float) sc[1] + b.template select<4, 1>(4))));
    F<16> cv = p.template select<16, 1>(8) * (float) sc[2] + b.template select<16, 1>(8);
    auto rows = [](F<16> v) SYCL_ESIMD_FUNCTION {
        F<4> q = v.template select<4, 4>(0) + v.template select<4, 4>(1) + v.template select<4, 4>(2) + v.template select<4, 4>(3); F<16> r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.template select<4, 4>(k) = q;
        return r; };
    auto cols = [](F<16> v) SYCL_ESIMD_FUNCTION {
        F<4> q = v.template select<4, 1>(0) + v.template select<4, 1>(4) + v.template select<4, 1>(8) + v.template select<4, 1>(12); F<16> r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.template select<4, 1>(j * 4) = q;
        return r; };
#pragma unroll
    for (int j = 0; j < 4; ++j) { F<4> r = cv.template select<4, 1>(j * 4); const float top = es::hmax<float>(r); cv.template select<4, 1>(j * 4) = es::exp(F<4>(r - top)); }
    cv = cv / rows(cv) + a.hc_eps; cv = cv / (cols(cv) + a.hc_eps);
    for (int k = 1; k < a.iters; ++k) { cv = cv / (rows(cv) + a.hc_eps); cv = cv / (cols(cv) + a.hc_eps); }
    es::block_store<float, 4>(a.pre + tk * 8, pr); es::block_store<float, 4>(a.post + tk * 8, po); es::block_store<float, 16>(a.comb + tk * 64, cv);
    if (a.pre_copy != nullptr) {
        es::block_store<float, 4>(a.pre_copy + tk * 8, pr);
        es::block_store<uint32_t, 4>((uint32_t*) a.pre_copy + tk * 8 + 4, es::block_load<uint32_t, 4>((const uint32_t*) a.pre + tk * 8 + 4));
    }
}
SYCL_ESIMD_FUNCTION inline void meet(uint32_t* cnt, uint32_t* err, int step, bool lead) {
    es::barrier();
    if (lead) {
        es::fence<es::memory_kind::global, es::fence_flush_op::evict, es::fence_scope::gpu>();
        uint32_t* c = cnt + step * 64; es::simd<uint32_t, 1> z = 0, v = es::atomic_update<es::atomic_op::inc, uint32_t, 1>(c, z);
        const uint32_t want = ((uint32_t) v[0] / G + 1) * G; int k = 0;   // (the counter only grows: G a run)
        if ((uint32_t) v[0] + 1 != want)
            for (; k < 1000000; ++k) { v = es::atomic_update<es::atomic_op::load, uint32_t, 1>(c, z); if ((int) ((uint32_t) v[0] - want) >= 0) break; }
        if (k == 1000000) es::block_store<uint32_t, 1>(err, es::simd<uint32_t, 1>(1u + step));
        es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::gpu>();
    }
    es::barrier();
}
template <int T> void go(const HcFuse a, const float* fn, const AttnOne o, const float* cs, dpct::queue_ptr s) {
    const Buf b = buf(s);
    s->parallel_for(sycl::nd_range<1>(NT, 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int lid = (int) it.get_local_id(0), id = lid * G + (int) it.get_group(0); const bool lead = lid == 0;
        int pos = o.pos;
        if (o.dw != nullptr) { es::simd<int, 2> w = es::block_load<int, 2>((const int*) o.dw); if ((int) w[0] != 0) pos = w[1]; }
        // 1: the 24 dots of 80 columns | x's columns | the window's rows
        if (id < N * M) {
            const int m = id % M, e0 = id / M * C; F<C> v[T];
#pragma unroll
            for (int t = 0; t < T; ++t) v[t] = 0.f;
#pragma unroll
            for (int k = 0; k < H; ++k) {
                F<C> w = es::block_load<float, C>(fn + (size_t) m * H * D + e0 + k * D);
#pragma unroll
                for (int t = 0; t < T; ++t) v[t] += w * es::block_load<float, C>(a.h + (t * H + k) * D + e0);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) b.part[(t * N + id / M) * P + m] = es::reduce<float>(v[t], std::plus<>());
        } else if (id < N * M + N) {
            const int i = id - N * M, e0 = i * C;
            for (int t = 0; t < T; ++t) {
                F<4> mx = es::block_load<float, 4>(a.mix + t * 8); F<C> x = 0.f, q = 0.f;
#pragma unroll
                for (int k = 0; k < H; ++k) { F<C> h = es::block_load<float, C>(a.h + (t * H + k) * D + e0); x += h * (float) mx[k]; q += h * h; }
                es::block_store<float, C>(b.xr + t * D + e0, x);
                F<C> xx = x * x; b.x2[t * 128 + i] = es::reduce<float>(xx, std::plus<>());
                es::block_store<float, 8>(b.part + (t * N + i) * P + M, F<8>(es::reduce<float>(q, std::plus<>())));
            }
        } else {
            const int i = id - N * M - N;
            if (o.bak != nullptr && i < T) {   // (the ring row token i replaces, kept for a rejected draft)
                const uint32_t* r = (const uint32_t*) (o.ring + (size_t) ((pos + i) % WIN) * o.rb); uint32_t* w = (uint32_t*) (o.bak + (size_t) i * o.rb);
                es::block_store<uint32_t, 64>(w, es::block_load<uint32_t, 64>(r)); es::block_store<uint32_t, 64>(w + 64, es::block_load<uint32_t, 64>(r + 64)); es::block_store<uint32_t, 4>(w + 128, es::block_load<uint32_t, 4>(r + 128));
            }
            for (int r = i * WIN / 48; r < (i + 1) * WIN / 48; ++r) {
                const int p = pos - WIN + r; uint16_t* dst = o.ext + r * HD;
                if (p < 0) { for (int e = 0; e < HD; e += 128) es::block_store<uint32_t, 64>((uint32_t*) (dst + e), es::simd<uint32_t, 64>(0u)); continue; }
                const uint8_t* row = o.ring + (size_t) (p % WIN) * o.rb;
                es::simd<uint32_t, 4> sw = es::block_load<uint32_t, 4>((const uint32_t*) (row + HD)); es::simd<uint32_t, 16> sc = sw.template bit_cast_view<uint8_t>();
                for (int g = 0; g < 16; ++g) {
                    es::simd<uint32_t, 8> cw = es::block_load<uint32_t, 8>((const uint32_t*) (row + g * 32)); es::simd<uint32_t, 32> q = cw.template bit_cast_view<uint8_t>();
                    es::simd<uint32_t, 32> e = (q >> 3) & 15u, m = q & 7u, nv = ((e + 120u) << 23) | (m << 20);
                    F<32> sub = F<32>(m) * 0.001953125f; es::simd<uint32_t, 32> sb = sub.template bit_cast_view<uint32_t>();
                    nv.merge(sb, e == 0u); nv |= (q & 0x80u) << 24;
                    F<32> v = nv.template bit_cast_view<float>(); v *= sycl::bit_cast<float>((uint32_t) sc[g] << 23);
                    es::simd<uint32_t, 32> u = v.template bit_cast_view<uint32_t>(); u += 0x7fffu + ((u >> 16) & 1u);
                    es::simd<uint16_t, 32> o16 = u >> 16; es::simd<uint32_t, 16> ow = o16.template bit_cast_view<uint32_t>();
                    es::block_store<uint32_t, 16>((uint32_t*) (dst + g * 32), ow);
                }
            }
        }
        meet(b.cnt, b.err, 0, lead);
        // 2: x's norm, its int8 rounding laid out for the weight jobs
        if (id < N * T) {
            const int t = id / N, i = id % N, e0 = i * C; F<64> s0 = es::block_load<float, 64>(b.x2 + t * 128); F<16> s1 = es::block_load<float, 16>(b.x2 + t * 128 + 64);
            const float ss = es::reduce<float>(s0, std::plus<>()) + es::reduce<float>(s1, std::plus<>());
            F<1> iv = es::rsqrt(F<1>(ss / (float) D + a.eps));
            F<C> v = es::block_load<float, C>(b.xr + t * D + e0) * (float) iv[0] * es::block_load<float, C>(a.w + e0);
            es::block_store<float, C>(a.x + t * D + e0, v);
            uint32_t* xt = b.xt + t * XW<D>; int* xs = b.xs + t * XS<D>; float* xd = b.xd + t * XD<D>;
            put_q8(v.template select<32, 1>(0), i * 2, xt, xs, xd, false); put_q8(v.template select<32, 1>(32), i * 2 + 1, xt, xs, xd, false);
        }
        meet(b.cnt, b.err, 1, lead);
        // 3: q's first matrix and the KV row, a row a thread | the mixing solver on a thread nobody waits for but the hand-over
        if (id < QA + HD) {
            const bool k = id >= QA; const int r = k ? id - QA : id; F<T> y = dot<D, T>(k ? o.wkv : o.wqa, r, b.xt, b.xs, b.xd);
#pragma unroll
            for (int t = 0; t < T; ++t) (k ? o.kvr + t * HD : b.raw + t * QA)[r] = (float) y[t];
        } else if (id < QA + HD + T) solve(a, b.part, id - QA - HD);
        meet(b.cnt, b.err, 2, lead);
        // 4: q's norm and rounding | the KV row's norm, rope, FP8, its window row and its ring row
        if (id < T * (QA / 32)) {
            const int t = id / (QA / 32), i = id % (QA / 32); const float* raw = b.raw + t * QA;
            const float ss = norm2<QA>(raw, true); F<1> u = dv<1>(F<1>(ss), F<1>((float) QA)); const float iv = rs(u + o.eps);
            F<32> r = es::block_load<float, 32>(raw + i * 32) * iv * es::block_load<float, 32>(o.qn + i * 32);
            es::block_store<float, 32>(o.qr + t * QA + i * 32, r);
            put_q8(r, i, b.qt + t * XW<QA>, b.qs + t * XS<QA>, b.qd + t * XD<QA>, true);
        } else if (id < T * (QA / 32 + HD / 32)) {
            const int n = id - T * (QA / 32), tk = n / (HD / 32), g = n % (HD / 32); const float *kvr = o.kvr + tk * HD, *ct = cs + tk * 64;
            const float ss = norm2<HD>(kvr, true); F<1> t = dv<1>(F<1>(ss), F<1>((float) HD)); const float iv = rs(t + o.eps);
            F<32> r = es::block_load<float, 32>(kvr + g * 32) * iv * es::block_load<float, 32>(o.kn + g * 32);
            if (g >= 14) {
                F<16> c = es::block_load<float, 16>(ct + (g - 14) * 16), sn = es::block_load<float, 16>(ct + 32 + (g - 14) * 16), x = r.template select<16, 2>(0), y = r.template select<16, 2>(1), p, q;
                F<16> xc = x * c, ys = y * sn, xs = x * sn, yc = y * c; p = xc - ys; q = xs + yc;
                r.template select<16, 2>(0) = p; r.template select<16, 2>(1) = q;
            }
            F<32> ar = es::abs(r); const float am = es::hmax<float>(ar), mx = am > 1e-4f ? am : 1e-4f; const float mm = mx * (1.0f / 448.0f);
            const uint32_t bb = sycl::bit_cast<uint32_t>(mm); const int ee = (int) ((bb >> 23) & 255u) + ((bb & 0x7fffffu) ? 1 : 0); const float sc = sycl::bit_cast<float>((uint32_t) ee << 23);
            F<32> v = dv<32>(r, F<32>(sc)); v = es::max<float, 32>(v, F<32>(-448.f)); v = es::min<float, 32>(v, F<32>(448.f));
            F<32> av = es::abs(v); es::simd<uint32_t, 32> ab = av.template bit_cast_view<uint32_t>(); es::simd<int, 32> be = es::simd<int, 32>((ab >> 23) & 255u) - 127;
            es::simd<uint32_t, 32> stb = es::simd<uint32_t, 32>(be - 3 + 127) << 23; F<32> st = stb.template bit_cast_view<float>(); st.merge(F<32>(0.001953125f), be < -6);
            F<32> rd = es::rnde<float, 32>(dv<32>(av, st)) * st; rd = es::min<float, 32>(rd, F<32>(448.f)); F<32> ng = -rd; rd.merge(ng, v < 0.f); rd *= sc;
            es::simd<uint32_t, 32> u = rd.template bit_cast_view<uint32_t>(); u += 0x7fffu + ((u >> 16) & 1u); u >>= 16;
            es::simd<uint16_t, 32> o16 = u; es::simd<uint32_t, 16> ow = o16.template bit_cast_view<uint32_t>(); es::block_store<uint32_t, 16>((uint32_t*) (o.ext + (WIN + tk) * HD + g * 32), ow);
            es::simd<uint32_t, 32> f = u << 16, aa = f & 0x7fffffffu; const uint32_t top = es::hmax<uint32_t>(aa);   // ext_row_to_ring
            const int k = top == 0u ? 0 : (int) (top >> 23) - 135 + ((top & 0x7fffffu) > 0x600000u ? 1 : 0);
            es::simd<int, 32> e = es::simd<int, 32>(aa >> 23) - 127 - k; es::simd<uint32_t, 32> sg = (f >> 24) & 0x80u;
            es::simd<uint32_t, 32> nrm = (es::simd<uint32_t, 32>(e + 7) << 3) | ((aa >> 20) & 7u), sh = es::simd<uint32_t, 32>(14 - e) & 31u, sb = ((aa & 0x7fffffu) | 0x800000u) >> sh;
            nrm.merge(sb, e < -6); nrm.merge(es::simd<uint32_t, 32>(0u), aa == 0u); nrm |= sg;
            es::simd<uint8_t, 32> cd = nrm; es::simd<uint32_t, 8> cw = cd.template bit_cast_view<uint32_t>();
            uint8_t* row = o.ring + (size_t) ((pos + tk) % WIN) * o.rb; es::block_store<uint32_t, 8>((uint32_t*) (row + g * 32), cw); row[HD + g] = (uint8_t) (k + 127);
        }
        meet(b.cnt, b.err, 3, lead);
        // 5: q's second matrix, 4 rows a thread, and its rope
        F<4> y[T];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            F<T> v = dot<QA, T>(o.wqb, id * 4 + r, b.qt, b.qs, b.qd);
#pragma unroll
            for (int t = 0; t < T; ++t) y[t][r] = (float) v[t];
        }
        const int e = (id * 4) % HD;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (e >= HD - RD) {
                const int i = (e - (HD - RD)) >> 1; const float* ct = cs + t * 64;
                F<2> c = es::block_load<float, 2>(ct + i), sn = es::block_load<float, 2>(ct + 32 + i), x = y[t].template select<2, 2>(0), z = y[t].template select<2, 2>(1);
                F<2> zs = z * sn, zc = z * c, xc = x * c, xs = x * sn;
                y[t].template select<2, 2>(0) = xc - zs; y[t].template select<2, 2>(1) = xs + zc;
            }
            es::block_store<float, 4>(o.q + t * HQ + id * 4, y[t]);
        }
    });
}
// ---- ffn-in: h2 = post y + comb^T h and its mixes, x and its norm, the router and its picks, the shared expert - one job
constexpr int NE = 384, KP = 6, PS = 8;   // (experts, picks, the plan's row stride)
// the router's F32 weights are 16-bit values widened: kept as BF16, a lane's columns together; nullptr if a layer's are not
inline const uint16_t* gate16(const float* W, dpct::queue_ptr s) {
    if (gate16_on()) return (const uint16_t*) W;   // (loaded so)
    static std::mutex mu; static std::map<const float*, uint16_t*> all;
    std::lock_guard<std::mutex> g(mu);
    auto it = all.find(W); if (it != all.end()) return it->second;
    uint16_t* o = sycl::aligned_alloc_device<uint16_t>(4096, (size_t) NE * D, *s); int* bad = sycl::malloc_host<int>(1, *s); bad[0] = 0;
    if (o != nullptr) {
        s->parallel_for(sycl::range<1>((size_t) NE * D), [=](sycl::id<1> i) {
            const size_t e = i[0], c = e / 128, r = e % 128; const uint32_t u = ((const uint32_t*) W)[e];
            o[c * 128 + (r & 3) * 32 + (r >> 2)] = (uint16_t) (u >> 16); if (u & 0xffffu) bad[0] = 1;
        }).wait();
        if (bad[0]) { sycl::free(o, *s); o = nullptr; }
    }
    sycl::free(bad, *s);
    return all[W] = o;
}
// log(1 + x), 0 <= x < 1e9: the steps of the installed driver's log1p (IGC 2.42.14, its main path) - a newer driver may differ
template <int W> SYCL_ESIMD_FUNCTION inline F<W> l1p(F<W> x) {
    F<W> A = es::max<float, W>(x, F<W>(1.f)), B = es::min<float, W>(x, F<W>(1.f)), X = A + B, Xl = A - X; Xl = Xl + B;
    es::simd<int, W> iX = X.template bit_cast_view<int>(); iX -= 0x3f2aaaab;
    es::simd<int, W> iR = (iX & 0x007fffff) + 0x3f2aaaab, iN = iX >> 23, iE = 0x3f800000 - (iN << 23);
    F<W> n = iN, sR = iR.template bit_cast_view<float>(), e = iE.template bit_cast_view<float>(), Rl = Xl * e, Rh = sR - 1.0f, r = Rh + Rl;
    constexpr uint32_t c[] = {0xbe1ad9e3u, 0x3e0fcb12u, 0xbe28ad37u, 0x3e4ce190u, 0xbe80058eu, 0x3eaaaa94u, 0xbf000000u};
    F<W> p = sycl::bit_cast<float>(0x3e0d84edu);
#pragma unroll
    for (int i = 0; i < 7; ++i) p = fm<W>(p, r, F<W>(sycl::bit_cast<float>(c[i])));
    p = p * r; F<W> q = fm<W>(p, r, r);
    return fm<W>(n, F<W>(sycl::bit_cast<float>(0x3f317218u)), q);
}
template <int T, int FF> void go2(const HcFuse a, const float* fn, const FfnOne o, const uint16_t* gw, dpct::queue_ptr s) {
    const Buf b = buf(s);
    s->parallel_for(sycl::nd_range<1>(NT, 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int lid = (int) it.get_local_id(0), id = lid * G + (int) it.get_group(0); const bool lead = lid == 0;
        // the streams after the attention, 64 columns (each thread that needs them makes them)
        auto streams = [&](int t, int e0, F<C>* h) SYCL_ESIMD_FUNCTION {
            F<C> yv = es::block_load<float, C>(o.y + t * D + e0), rv[H]; F<16> cb = es::block_load<float, 16>(o.comb + t * 64); F<4> po = es::block_load<float, 4>(o.post + t * 8);
#pragma unroll
            for (int j = 0; j < H; ++j) rv[j] = es::block_load<float, C>(o.res + (t * H + j) * D + e0);
#pragma unroll
            for (int k = 0; k < H; ++k) {
                F<C> v = yv * (float) po[k];
#pragma unroll
                for (int j = 0; j < H; ++j) v += rv[j] * (float) cb[j * H + k];
                h[k] = v;
            }
        };
        // 1: the 24 dots | the streams, x's columns
        if (id < N * M) {
            const int m = id % M, e0 = id / M * C; F<C> w[H];
#pragma unroll
            for (int k = 0; k < H; ++k) w[k] = es::block_load<float, C>(fn + (size_t) m * H * D + e0 + k * D);
            for (int t = 0; t < T; ++t) {
                F<C> h[H], v = 0.f; streams(t, e0, h);
#pragma unroll
                for (int k = 0; k < H; ++k) v += w[k] * h[k];
                b.part[(t * N + id / M) * P + m] = es::reduce<float>(v, std::plus<>());
            }
        } else if (id < N * M + N) {
            const int i = id - N * M, e0 = i * C;
            for (int t = 0; t < T; ++t) {
                F<4> mx = es::block_load<float, 4>(a.mix + t * 8); F<C> h[H], x = 0.f, q = 0.f; streams(t, e0, h);
#pragma unroll
                for (int k = 0; k < H; ++k) { es::block_store<float, C>(o.h2 + (t * H + k) * D + e0, h[k]); x += h[k] * (float) mx[k]; q += h[k] * h[k]; }
                es::block_store<float, C>(b.xr + t * D + e0, x);
                F<C> xx = x * x; b.x2[t * 128 + i] = es::reduce<float>(xx, std::plus<>());
                es::block_store<float, 8>(b.part + (t * N + i) * P + M, F<8>(es::reduce<float>(q, std::plus<>())));
            }
        }
        meet(b.cnt, b.err, 4, lead);
        // 2: x's norm; x as the router's lanes read it; its int8 rounding for the shared expert
        if (id < N * T) {
            const int t = id / N, i = id % N, e0 = i * C; F<64> s0 = es::block_load<float, 64>(b.x2 + t * 128); F<16> s1 = es::block_load<float, 16>(b.x2 + t * 128 + 64);
            const float ss = es::reduce<float>(s0, std::plus<>()) + es::reduce<float>(s1, std::plus<>());
            F<1> iv = es::rsqrt(F<1>(ss / (float) D + a.eps));
            F<C> v = es::block_load<float, C>(b.xr + t * D + e0) * (float) iv[0] * es::block_load<float, C>(a.w + e0);
            es::block_store<float, C>(a.x + t * D + e0, v);
#pragma unroll
            for (int k = 0; k < 4; ++k) { F<16> c = v.template select<16, 4>(k); es::block_store<float, 16>(b.xg + t * D + (i >> 1) * 128 + k * 32 + (i & 1) * 16, c); }
            uint32_t* xt = b.xt + t * XW<D>; int* xs = b.xs + t * XS<D>; float* xd = b.xd + t * XD<D>;
            put_q8(v.template select<32, 1>(0), i * 2, xt, xs, xd, false); put_q8(v.template select<32, 1>(32), i * 2 + 1, xt, xs, xd, false);
        }
        meet(b.cnt, b.err, 5, lead);
        // 3: the router's rows and the shared expert's first two matrices, a row a thread | the mixing solver
        if (id < NE) {
            const uint16_t* w = gw + (size_t) id * D; F<32> ac[T];
#pragma unroll
            for (int t = 0; t < T; ++t) ac[t] = 0.f;
            for (int c = 0; c < 40; c += 4) {
                es::simd<uint32_t, 64> r[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) r[j] = es::block_load<uint32_t, 64>((const uint32_t*) (w + (c + j) * 128));
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        es::simd<uint32_t, 32> u = 0u; u.template bit_cast_view<uint16_t>().template select<32, 2>(1) = r[j].template bit_cast_view<uint16_t>().template select<32, 1>(k * 32);
                        F<32> f = u.template bit_cast_view<float>();
#pragma unroll
                        for (int t = 0; t < T; ++t) ac[t] = fm<32>(f, F<32>(es::block_load<float, 32>(b.xg + t * D + (c + j) * 128 + k * 32)), ac[t]);
                    }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) o.glog[t * 1024 + id] = xsum<32>(ac[t]);
        } else if (id < NE + 2 * FF) {
            const int n = id - NE; const bool u = n >= FF; const int r = u ? n - FF : n; F<T> y = dot<D, T>(u ? o.s3 : o.s1, r, b.xt, b.xs, b.xd);
#pragma unroll
            for (int t = 0; t < T; ++t) (u ? o.su : o.sg)[t * FF + r] = (float) y[t];
        } else if (id < NE + 2 * FF + T) solve(a, b.part, id - NE - 2 * FF);
        meet(b.cnt, b.err, 6, lead);
        // 4: the picks, a token a thread | the shared expert's gate times up, rounded
        if (id < T) {
            const float* gl = o.glog + id * 1024; F<NE> sc, bs;
            for (int q = 0; q < NE; q += 32) {
                F<32> l = es::block_load<float, 32>(gl + q), ex = es::exp(l), sp = l1p<32>(ex); sp.merge(l, l > 20.0f);
                F<32> r = es::sqrt_ieee<float, 32>(sp); sc.template select<32, 1>(q) = r; bs.template select<32, 1>(q) = r + es::block_load<float, 32>(o.bias + q);
            }
            int pick[KP];
            for (int r = 0; r < KP; ++r) {
                float best = -3.402823466e+38f; int at = 0;
                for (int q = 0; q < NE; q += 32) { F<32> v = bs.template select<32, 1>(q); const float m = es::hmax<float>(v); if (m > best) best = m, at = q; }
                F<32> v = bs.template select<32, 1>(at); es::simd_mask<32> eq = v == best; const uint32_t bits = es::pack_mask<32>(eq);
                es::simd<uint32_t, 1> f = es::fbl<uint32_t, 1>(es::simd<uint32_t, 1>(bits)); const int ix = at + (int) (uint32_t) f[0]; pick[r] = ix; bs.template select<1, 1>(ix) = -3.402823466e+38f;
            }
            float sum = 0.f; F<KP> pv;
            for (int r = 0; r < KP; ++r) { F<1> v = sc.template select<1, 1>(pick[r]); pv.template select<1, 1>(r) = v; sum += (float) v[0]; }
            const float den = sum + 1e-20f;
            for (int r = 0; r < KP; ++r) {
                F<1> v = pv.template select<1, 1>(r), q = dv<1>(v, F<1>(den)); const int e = id * PS + r;
                o.idx[e] = pick[r]; o.w[e] = (float) q[0] * o.scale; o.plan[e] = o.vram[pick[r]];
            }
        } else if (id < T + T * (FF / 32)) {
            const int n = id - T, t = n / (FF / 32), i = n % (FF / 32);
            F<32> gv = es::block_load<float, 32>(o.sg + t * FF + i * 32), uv = es::block_load<float, 32>(o.su + t * FF + i * 32);
            gv = es::min<float, 32>(gv, F<32>(o.lim)); uv = es::min<float, 32>(es::max<float, 32>(uv, F<32>(-o.lim)), F<32>(o.lim));
            F<32> ng = -gv, dn = es::exp(ng); dn = dn + 1.0f; F<32> v = dv<32>(gv, dn) * uv;
            put_q8(v, i, b.qt + t * XW<FF>, b.qs + t * XS<FF>, b.qd + t * XD<FF>, true);
        }
        meet(b.cnt, b.err, 7, lead);
        // 5: the shared expert's last matrix
        for (int r = id; r < D; r += NT) {
            F<T> y = dot<FF, T>(o.s2, r, b.qt, b.qs, b.qd);
#pragma unroll
            for (int t = 0; t < T; ++t) o.out[t * D + r] = (float) y[t];
        }
    });
}
template <int T> void go2f(const HcFuse& a, const float* fn, const FfnOne& o, const uint16_t* gw, dpct::queue_ptr s) { if (o.ff == 512) go2<T, 512>(a, fn, o, gw, s); else go2<T, 768>(a, fn, o, gw, s); }
}  // namespace one
bool ffn_in_one(const HcFuse& a, const float* fn, const FfnOne& o, int T, dpct::queue_ptr s) {
    if (T < 1 || T > one::MT || a.dim != one::D || a.hc != one::H || (o.ff != 512 && o.ff != 768) || !(o.lim > 0.f)) return false;
    const uint16_t* gw = one::gate16(o.gate, s); if (gw == nullptr) return false;
    switch (T) { case 1: one::go2f<1>(a, fn, o, gw, s); break; case 2: one::go2f<2>(a, fn, o, gw, s); break; case 3: one::go2f<3>(a, fn, o, gw, s); break; case 4: one::go2f<4>(a, fn, o, gw, s); break; case 5: one::go2f<5>(a, fn, o, gw, s); break; default: one::go2f<6>(a, fn, o, gw, s); }
    return true;
}
// the positions' rotations are made by the functions finish_vec calls, once a pass and a set of frequencies: every layer reads them
bool attn_in_one(const HcFuse& a, const float* fn, const AttnOne& o, int T, dpct::queue_ptr s) {
    if (T < 1 || T > one::MT || a.dim != one::D || a.hc != one::H || o.pos < 0) return false;
    one::Buf& b = one::buf(s); int k = b.fr[0] == o.freqs || b.fr[0] == nullptr ? 0 : 1;
    float* cs = b.cs + k * one::MT * 64;
    if (o.dw != nullptr || b.fr[k] != o.freqs || b.at[k] != o.pos || b.nt[k] < T) {
        const float* fr = o.freqs; const DevWinHead* dw = o.dw; const int p = o.pos;
        b.fr[k] = fr; b.at[k] = dw != nullptr ? -1 : p; b.nt[k] = T;
        s->parallel_for(sycl::nd_range<1>(32 * T, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int i = (int) it.get_local_id(0), t = (int) it.get_group(0), pos = (dw != nullptr && dw->act != 0 ? dw->p0 : p) + t; const float ang = (float) pos * fr[i];
            cs[t * 64 + i] = sycl::cos(ang); cs[t * 64 + 32 + i] = sycl::sin(ang);
        });
    }
    switch (T) { case 1: one::go<1>(a, fn, o, cs, s); break; case 2: one::go<2>(a, fn, o, cs, s); break; case 3: one::go<3>(a, fn, o, cs, s); break; case 4: one::go<4>(a, fn, o, cs, s); break; case 5: one::go<5>(a, fn, o, cs, s); break; default: one::go<6>(a, fn, o, cs, s); }
    return true;
}
unsigned attn_in_one_err(dpct::queue_ptr s) { return one::buf(s).err[0]; }
size_t attn_in_one_rb() { return kv_row_bytes(kKvFp8, one::HD); }

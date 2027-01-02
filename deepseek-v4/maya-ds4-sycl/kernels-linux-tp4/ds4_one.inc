// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_one.inc - merged jobs of a writing step, 1-4 tokens, one machine (4x B70), one model (DeepSeek V4.1 Flash).
// DS4_ONE bits: 1 attention input (nine jobs), 2 the experts' input, 4 attention output (five jobs), 8 sparse attention + output.
// DS4_ONEB bits: 1 a group ranks the experts, 2 idle threads unpack the window rows, 4 loads in batches, 64 four rows a score thread.
// o.xq / o.grp_ptr set (DS4_ONE_EXP, not live): the 8-bit rows for the down step and the expert grouping join the experts' input.
// DS4_ONECK=1 runs the old and the new job side by side and counts differing words.
// 32 groups of 64 threads stay on the card for five steps; a hand-over = the group's hardware barrier + one thread a group at
// the card's counter.  Included by ds4_kernels.dp.cpp after ds4_hcx.inc.
namespace one {
namespace es = sycl::ext::intel::esimd;
constexpr int G = 32, NT = G * 64, D = 5120, H = 4, M = 24, C = 64, N = 80, P = 32;
constexpr int QA = 1280, HD = 512, WIN = 128, HQ = 8192, RD = 64, TILE = 128, MT = 6;   // (MT: tokens a pass at most)
// the inputs of dot(), a token apart: words, sums, scales
template <int K> constexpr int XW = K == D ? 1280 : K == 4096 ? 1024 : 512;
template <int K> constexpr int XS = K == D ? 512 : K == 4096 ? 256 : 128;
template <int K> constexpr int XD = K == D ? 192 : K == 4096 ? 128 : 64;
struct Buf { const float* fr[2] = {}; long long at[2] = {-1, -1}; int nt[2] = {}; float *part, *x2, *xr, *cs, *xd, *qd, *raw; uint32_t *xt, *qt, *cnt, *err; float *xg; int *xs, *qs; uint32_t *ot, *pt; int *os, *ps; float *od, *pd, *pr; uint32_t *q4, *p4; float *s4, *m4, *u4; uint16_t* k4; };
inline Buf& buf(dpct::queue_ptr s) {
    static std::mutex mu; static std::map<dpct::queue_ptr, Buf> all;
    std::lock_guard<std::mutex> g(mu);
    auto it = all.find(s); if (it != all.end()) return it->second;
    Buf b; auto f = [&](size_t n) { return sycl::aligned_alloc_device<float>(4096, n, *s); };
    b.part = f(MT * N * P); b.x2 = f(MT * 128); b.xr = f(MT * D); b.cs = f(2 * MT * 64); b.xd = f(MT * XD<D>); b.qd = f(MT * XD<QA>); b.raw = f(MT * QA); b.xg = f(MT * D);
    b.xt = (uint32_t*) f(MT * XW<D>); b.qt = (uint32_t*) f(MT * XW<QA>); b.xs = (int*) f(MT * XS<D>); b.qs = (int*) f(MT * XS<QA>);
    b.ot = (uint32_t*) f(2 * MT * XW<4096>); b.os = (int*) f(2 * MT * XS<4096>); b.od = f(2 * MT * XD<4096>); b.pr = f(MT * 2048);
    b.pt = (uint32_t*) f(MT * XW<2048>); b.ps = (int*) f(MT * XS<2048>); b.pd = f(MT * XD<2048>);
    b.k4 = (uint16_t*) f(MT * 512 * 256); b.q4 = (uint32_t*) f(MT * 16384); b.p4 = (uint32_t*) f(MT * 40 * 256); b.s4 = f(MT * 80 * 128); b.m4 = f(MT * 160 * 16); b.u4 = f(MT * 32 * 16);
    b.cnt = (uint32_t*) f(16 * 64); b.err = sycl::malloc_host<uint32_t>(16, *s); b.err[0] = 0;
    s->memset(b.cnt, 0, 16 * 256).wait();
    return all[s] = b;
}
template <int W> using F = es::simd<float, W>;
inline thread_local int oneb_set = -1;   // (the check's first time)
inline int oneb() { if (oneb_set >= 0) return oneb_set; static const int v = [] { const char* e = std::getenv("DS4_ONEB"); return e != nullptr ? std::atoi(e) : 0; }(); return v; }
// stamps: [run % kRn][group][10]: start, (all of the group at stop k, let go of stop k) x 4, end
constexpr int kRn = 4096;
struct Tim { uint64_t* v = nullptr; int64_t* h = nullptr; long n = 0; int id = 0; };
inline long tim_at() { static const long n = [] { const char* e = std::getenv("DS4_ONET"); return e != nullptr ? std::atol(e) : 0L; }(); return n; }
inline uint64_t* tim(int kind, int T, dpct::queue_ptr s) {
    if (tim_at() <= 0) return nullptr;
    static std::mutex mu; static std::map<dpct::queue_ptr, Tim> all;
    Tim* m; { std::lock_guard<std::mutex> g(mu); m = &all[s]; if (m->v == nullptr) { m->id = (int) all.size() - 1; m->v = sycl::malloc_host<uint64_t>((size_t) kRn * G * 14, *s); m->h = new int64_t[(size_t) kRn * 2](); std::memset(m->v, 0, (size_t) kRn * G * 112); } }
    if (m->n == tim_at() + 400) {   // (all long done)
        ++m->n; const std::string f = std::string(std::getenv("DS4_ONET_OUT") ? std::getenv("DS4_ONET_OUT") : "onet") + "-" + std::to_string(m->id) + ".bin";
        if (FILE* o = std::fopen(f.c_str(), "wb")) { std::fwrite(m->h, 16, kRn, o); std::fwrite(m->v, 112, (size_t) kRn * G, o); std::fclose(o); }
        std::fprintf(stderr, "ds4: DS4_ONET: %d dumped%c", m->id, 10);
    }
    if (m->n >= tim_at()) { if (m->n < tim_at() + 400) ++m->n; return nullptr; }
    const long r = m->n++ % kRn; m->h[r * 2] = kind; m->h[r * 2 + 1] = T; return m->v + (size_t) r * G * 14;
}
SYCL_ESIMD_FUNCTION inline void stamp(uint64_t* o) {
    es::simd<uint64_t, 1> v = es::rdtsc(); es::block_store<uint64_t, 1>(o, v);
}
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
SYCL_ESIMD_FUNCTION inline void put_q8(F<32> u, int kb, uint32_t* xt, int* xs, float* xd, bool ieee, int8_t* oq = nullptr, float* od = nullptr) {
    F<32> au = es::abs(u); const float am = es::hmax<float>(au);
    F<1> sc1 = ieee ? dv<1>(F<1>(am), F<1>(127.f)) : F<1>(F<1>(am) / 127.f); const float sc = sc1[0];
    es::simd<int8_t, 32> qv = 0;
    if (am > 0.f) { F<32> t = ieee ? dv<32>(u, F<32>(sc)) : F<32>(u / sc); qv = es::simd<int8_t, 32>(es::simd<int, 32>(es::rnde<float, 32>(t))); }
    if (oq != nullptr) { es::block_store<int8_t, 32>(oq + kb * 32, qv); od[kb] = sc; }
    es::simd<uint32_t, 8> wd = qv.template bit_cast_view<uint32_t>(); es::simd<int, 32> qi = qv;
    const int ch = kb >> 5, L = kb & 31;
#pragma unroll
    for (int t = 0; t < 8; ++t) xt[ch * 256 + t * 32 + L] = (uint32_t) wd[t];
    es::simd<int, 16> a = qi.template select<16, 1>(0), b = qi.template select<16, 1>(16);
    xs[ch * 64 + L] = -32 * es::reduce<int>(a, std::plus<>()); xs[ch * 64 + 32 + L] = -32 * es::reduce<int>(b, std::plus<>());
    xd[kb] = sc;
}
SYCL_ESIMD_FUNCTION inline void solve(const HcFuse& a, const float* part, int tk, bool wide) {   // (hcx::late_solve, row tk)
    F<P> p = 0.f;
    if (!wide) { for (int k = 0; k < N; ++k) p += es::block_load<float, P>(part + (tk * N + k) * P); }
    else for (int k = 0; k < N; k += 20) {   // (the same sum in the same order, five loads on their way at once)
        F<128> r[5];
#pragma unroll
        for (int i = 0; i < 5; ++i) r[i] = es::block_load<float, 128>(part + (tk * N + k + i * 4) * P);
#pragma unroll
        for (int i = 0; i < 5; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) p += r[i].template select<32, 1>(j * 32);
    }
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
SYCL_ESIMD_FUNCTION inline void meet(uint32_t* cnt, uint32_t* err, int step, bool lead, uint64_t* st) {
    es::barrier();
    if (lead) {
        if (st != nullptr) stamp(st + 1 + (step & 3) * 2);
        es::fence<es::memory_kind::global, es::fence_flush_op::evict, es::fence_scope::gpu>();
        uint32_t* c = cnt + step * 64; es::simd<uint32_t, 1> z = 0, v = es::atomic_update<es::atomic_op::inc, uint32_t, 1>(c, z);
        const uint32_t want = ((uint32_t) v[0] / G + 1) * G; int k = 0;   // (the counter only grows: G a run)
        if ((uint32_t) v[0] + 1 != want)
            for (; k < 1000000; ++k) { v = es::atomic_update<es::atomic_op::load, uint32_t, 1>(c, z); if ((int) ((uint32_t) v[0] - want) >= 0) break; }
        if (k == 1000000) es::block_store<uint32_t, 1>(err, es::simd<uint32_t, 1>(1u + step));
        es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::gpu>();
        if (st != nullptr) stamp(st + 2 + (step & 3) * 2);
    }
    es::barrier();
}
template <int T> void go(const HcFuse a, const float* fn, const AttnOne o, const float* cs, dpct::queue_ptr s) {
    const Buf b = buf(s); const int nb = oneb(); uint64_t* const st0 = tim(0, T, s);
    s->parallel_for(sycl::nd_range<1>(NT, 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int lid = (int) it.get_local_id(0), id = lid * G + (int) it.get_group(0); const bool lead = lid == 0;
        uint64_t* const st = st0 == nullptr ? nullptr : st0 + it.get_group(0) * 14; if (st != nullptr && lead) stamp(st);
        int pos = o.pos;
        if (o.dw != nullptr) { es::simd<int, 2> w = es::block_load<int, 2>((const int*) o.dw); if ((int) w[0] != 0) pos = w[1]; }
        auto keep = [&](int i) SYCL_ESIMD_FUNCTION {   // (the ring row token i replaces, kept for a rejected draft)
                const uint32_t* r = (const uint32_t*) (o.ring + (size_t) ((pos + i) % WIN) * o.rb); uint32_t* w = (uint32_t*) (o.bak + (size_t) i * o.rb);
                es::block_store<uint32_t, 64>(w, es::block_load<uint32_t, 64>(r)); es::block_store<uint32_t, 64>(w + 64, es::block_load<uint32_t, 64>(r + 64)); es::block_store<uint32_t, 4>(w + 128, es::block_load<uint32_t, 4>(r + 128));
        };
        auto unpack = [&](int r) SYCL_ESIMD_FUNCTION {   // (row r of the window)
                const int p = pos - WIN + r; uint16_t* dst = o.ext + r * HD;
                if (p < 0) { for (int e = 0; e < HD; e += 128) es::block_store<uint32_t, 64>((uint32_t*) (dst + e), es::simd<uint32_t, 64>(0u)); return; }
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
        };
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
        } else if ((nb & 2) == 0) {
            const int i = id - N * M - N;
            if (o.bak != nullptr && i < T) keep(i);
            for (int r = i * WIN / 48; r < (i + 1) * WIN / 48; ++r) unpack(r);
        }
        meet(b.cnt, b.err, 0, lead, st);
        // 2: x's norm, its int8 rounding laid out for the weight jobs
        if (id < N * T) {
            const int t = id / N, i = id % N, e0 = i * C; F<64> s0 = es::block_load<float, 64>(b.x2 + t * 128); F<16> s1 = es::block_load<float, 16>(b.x2 + t * 128 + 64);
            const float ss = es::reduce<float>(s0, std::plus<>()) + es::reduce<float>(s1, std::plus<>());
            F<1> iv = es::rsqrt(F<1>(ss / (float) D + a.eps));
            F<C> v = es::block_load<float, C>(b.xr + t * D + e0) * (float) iv[0] * es::block_load<float, C>(a.w + e0);
            es::block_store<float, C>(a.x + t * D + e0, v);
            uint32_t* xt = b.xt + t * XW<D>; int* xs = b.xs + t * XS<D>; float* xd = b.xd + t * XD<D>;
            int8_t* oq = a.q != nullptr ? a.q + t * D : nullptr; float* od = a.q != nullptr ? a.qd + t * (D / 32) : nullptr;
            put_q8(v.template select<32, 1>(0), i * 2, xt, xs, xd, false, oq, od); put_q8(v.template select<32, 1>(32), i * 2 + 1, xt, xs, xd, false, oq, od);
        }
        meet(b.cnt, b.err, 1, lead, st);
        // 3: q's first matrix and the KV row, a row a thread | the mixing solver on a thread nobody waits for but the hand-over
        if (id < QA + HD) {
            const bool k = id >= QA; const int r = k ? id - QA : id; F<T> y = dot<D, T>(k ? o.wkv : o.wqa, r, b.xt, b.xs, b.xd);
#pragma unroll
            for (int t = 0; t < T; ++t) (k ? o.kvr + t * HD : b.raw + t * QA)[r] = (float) y[t];
        } else if (id < QA + HD + T) solve(a, b.part, id - QA - HD, (nb & 4) != 0);
        else if ((nb & 2) != 0) { const int i = id - (QA + HD + T); if (i < WIN) unpack(i); else if (o.bak != nullptr && i < WIN + T) keep(i - WIN); }
        meet(b.cnt, b.err, 2, lead, st);
        // 4: q's norm and rounding | the KV row's norm, rope, FP8, its window row and its ring row
        if (id < T * (QA / 32)) {
            const int t = id / (QA / 32), i = id % (QA / 32); const float* raw = b.raw + t * QA;
            const float ss = norm2<QA>(raw, true); F<1> u = dv<1>(F<1>(ss), F<1>((float) QA)); const float iv = rs(u + o.eps);
            F<32> r = es::block_load<float, 32>(raw + i * 32) * iv * es::block_load<float, 32>(o.qn + i * 32);
            es::block_store<float, 32>(o.qr + t * QA + i * 32, r);
            int8_t* qrq = o.qrq != nullptr ? o.qrq + t * QA : nullptr; float* qrd = o.qrq != nullptr ? o.qrd + t * (QA / 32) : nullptr;
            put_q8(r, i, b.qt + t * XW<QA>, b.qs + t * XS<QA>, b.qd + t * XD<QA>, true, qrq, qrd);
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
        meet(b.cnt, b.err, 3, lead, st);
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
        if (st != nullptr) { es::barrier(); if (lead) stamp(st + 9); }
    });
}
// ---- attention-out: the heads' last 64 values rotated back, FP8, wo_a's two groups, wo_b - one job
SYCL_ESIMD_FUNCTION inline F<32> fp8(F<32> r) {   // (the KV row's rounding above)
    F<32> ar = es::abs(r); const float am = es::hmax<float>(ar), mx = am > 1e-4f ? am : 1e-4f; const float mm = mx * (1.0f / 448.0f);
    const uint32_t bb = sycl::bit_cast<uint32_t>(mm); const int ee = (int) ((bb >> 23) & 255u) + ((bb & 0x7fffffu) ? 1 : 0); const float sc = sycl::bit_cast<float>((uint32_t) ee << 23);
    F<32> v = dv<32>(r, F<32>(sc)); v = es::max<float, 32>(v, F<32>(-448.f)); v = es::min<float, 32>(v, F<32>(448.f));
    F<32> av = es::abs(v); es::simd<uint32_t, 32> ab = av.template bit_cast_view<uint32_t>(); es::simd<int, 32> be = es::simd<int, 32>((ab >> 23) & 255u) - 127;
    es::simd<uint32_t, 32> stb = es::simd<uint32_t, 32>(be - 3 + 127) << 23; F<32> st = stb.template bit_cast_view<float>(); st.merge(F<32>(0.001953125f), be < -6);
    F<32> rd = es::rnde<float, 32>(dv<32>(av, st)) * st; rd = es::min<float, 32>(rd, F<32>(448.f)); F<32> ng = -rd; rd.merge(ng, v < 0.f); rd *= sc;
    return rd;
}
// a pair turned back: p = x c - y s, q = x s + y c, s = -sin
SYCL_ESIMD_FUNCTION inline void back(F<16> x, F<16> y, F<16> c, F<16> sn, F<16>& p, F<16>& q, int rot) {
    F<16> s = -sn, ny = -y, xc = x * c, ys = y * s, nys = -ys, xs = x * s, yc = y * c; const int pv = rot % 3, qv = rot / 3;
    if (pv == 0) p = xc - ys; else if (pv == 1) p = fm<16>(x, c, nys); else p = fm<16>(ny, s, xc);
    if (qv == 0) q = xs + yc; else if (qv == 1) q = fm<16>(x, s, yc); else q = fm<16>(y, c, xs);
}
inline int rot_v() { static const int v = [] { const char* e = std::getenv("DS4_ONE_ROT"); return e != nullptr ? std::atoi(e) : 0; }(); return v; }
template <int T> void go3(const AttnOut o, const float* cs, dpct::queue_ptr s) {
    const Buf b = buf(s); uint64_t* const st0 = tim(2, T, s); const int rot = rot_v();
    s->parallel_for(sycl::nd_range<1>(NT, 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int lid = (int) it.get_local_id(0), id = lid * G + (int) it.get_group(0); const bool lead = lid == 0;
        uint64_t* const st = st0 == nullptr ? nullptr : st0 + it.get_group(0) * 14; if (st != nullptr && lead) stamp(st);
        // 1: a head's 32 values a thread
        if (id < T * 256) {
            const int t = id >> 8, k = id & 255, g = k & 15; F<32> r = es::block_load<float, 32>(o.o + t * HQ + k * 32);
            if (g >= 14) {
                const float* ct = cs + t * 64; F<16> c = es::block_load<float, 16>(ct + (g - 14) * 16), sn = es::block_load<float, 16>(ct + 32 + (g - 14) * 16), x = r.template select<16, 2>(0), y = r.template select<16, 2>(1), p, q;
                back(x, y, c, sn, p, q, rot);
                r.template select<16, 2>(0) = p; r.template select<16, 2>(1) = q;
            }
            F<32> v = fp8(r); const int e = (k >> 7) * MT + t; if (o.ko != nullptr) es::block_store<float, 32>(o.ko + t * HQ + k * 32, v);
            put_q8(v, k & 127, b.ot + e * XW<4096>, b.os + e * XS<4096>, b.od + e * XD<4096>, true);
        }
        meet(b.cnt, b.err, 8, lead, st);
        // 2: wo_a, a row a thread
        {
            const int gi = id >> 10, r = id & 1023; F<T> y = dot<4096, T>(o.wa[gi], r, b.ot + gi * MT * XW<4096>, b.os + gi * MT * XS<4096>, b.od + gi * MT * XD<4096>);
#pragma unroll
            for (int t = 0; t < T; ++t) b.pr[t * 2048 + id] = (float) y[t];
            if (o.ka != nullptr) for (int t = 0; t < T; ++t) o.ka[t * 2048 + id] = (float) y[t];
        }
        meet(b.cnt, b.err, 9, lead, st);
        // 3: its rounding
        if (id < T * 64) { const int t = id >> 6, k = id & 63; put_q8(es::block_load<float, 32>(b.pr + t * 2048 + k * 32), k, b.pt + t * XW<2048>, b.ps + t * XS<2048>, b.pd + t * XD<2048>, true); }
        meet(b.cnt, b.err, 10, lead, st);
        // 4: wo_b
        for (int r = id; r < D; r += NT) {
            F<T> y = dot<2048, T>(o.wb, r, b.pt, b.ps, b.pd);
#pragma unroll
            for (int t = 0; t < T; ++t) o.ao[t * D + r] = (float) y[t];
        }
        if (st != nullptr) { es::barrier(); if (lead) stamp(st + 9); }
    });
}
// ---- the sparse attention and attention-out: one job.  Every sum in sax::run's order
struct Rows4 { int nw[MT], ns[MT], w0[MT]; };
template <typename X> SYCL_ESIMD_FUNCTION inline void put_q4(es::simd<float, 256> v, uint32_t* at) {   // sax::put_q, to memory
    es::simd<uint16_t, 256> p[2]; p[0] = sax::split<X, 256>(v); p[1] = sax::split<X, 256>(v);
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        auto w = p[x].template bit_cast_view<uint32_t>(); es::simd<uint32_t, 128> B;
#pragma unroll
        for (int d = 0; d < 8; ++d) B.template select<16, 1>(d * 16) = w.template select<16, 8>(d);
        es::block_store<uint32_t, 64>(at + x * 128, B.template select<64, 1>(0)); es::block_store<uint32_t, 64>(at + x * 128 + 64, B.template select<64, 1>(64));
    }
}
template <typename X> SYCL_ESIMD_FUNCTION inline void put_p4(es::simd<float, 256> v, uint32_t* at) {
    es::simd<uint16_t, 256> p[2]; p[0] = sax::split<X, 256>(v); p[1] = sax::split<X, 256>(v);
#pragma unroll
    for (int x = 0; x < 2; ++x) { es::simd<uint32_t, 128> w = p[x].template bit_cast_view<uint32_t>(); es::block_store<uint32_t, 64>(at + x * 128, w.template select<64, 1>(0)); es::block_store<uint32_t, 64>(at + x * 128 + 64, w.template select<64, 1>(64)); }
}
template <typename X, int N> SYCL_ESIMD_FUNCTION inline es::simd<X, N> ldx(const uint32_t* at) {   // N 16-bit values
    es::simd<uint32_t, N / 2> w;
#pragma unroll
    for (int k = 0; k < N / 128; ++k) w.template select<64, 1>(k * 64) = es::block_load<uint32_t, 64>(at + k * 64);
    es::simd<X, N> v = w.template bit_cast_view<X>(); return v;
}
template <int T, int RW> void go4(const AttnOut o, const AttnAll q, const float* cs, dpct::queue_ptr s) {
    using bf = sax::bf; using hf = sax::hf; constexpr int NB = 640 / RW, NWT = 128 / RW, XB = RW == 4 ? 4 : 2, RB = sax::RB; constexpr float kLow = -1e30f;
    const Buf b = buf(s); uint64_t* const st0 = tim(3, T, s); const int rot = rot_v();
    Rows4 rw; for (int t = 0; t < T; ++t) { rw.nw[t] = q.ar.nwin[t]; rw.ns[t] = q.ar.nsel[t]; rw.w0[t] = q.ar.win0[t]; }
    const float* Q = q.q; const uint16_t* win = q.win; const uint8_t* ckv = (const uint8_t*) q.ckv; const int* sel = q.sel; const float* sink = q.sink; const float scale = q.scale; const int stride = q.stride;
    s->parallel_for(sycl::nd_range<1>(NT, 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<1024>();
        const int lid = (int) it.get_local_id(0), id = lid * G + (int) it.get_group(0); const bool lead = lid == 0;
        uint64_t* const st = st0 == nullptr ? nullptr : st0 + it.get_group(0) * 14; if (st != nullptr && lead) stamp(st);
        uint64_t* const s6 = st == nullptr ? nullptr : st + 6; uint64_t* const s2 = st == nullptr ? nullptr : st + 2; uint64_t* const sm = st == nullptr ? nullptr : st - 6;
        // a: the query, 16 values of every head a thread; every group's table: a code byte -> its two values
        if (id < T * 32) {
            const int t = id >> 5, x = id & 31; es::simd<float, 256> v;
#pragma unroll
            for (int h = 0; h < 16; ++h) v.template select<16, 1>(h * 16) = es::block_load<float, 16>(Q + t * HQ + h * HD + x * 16);
            put_q4<hf>(v, b.q4 + t * 16384 + x * 256); put_q4<bf>(v, b.q4 + t * 16384 + 8192 + x * 256);
        }
        if (lid < 16) {
            es::simd<uint32_t, 16> bt(lid * 16, 1), ov = 0u;
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                es::simd<uint32_t, 16> c = (bt >> (4 * x)) & 15u, m = (c & 7u) << 2, v2 = (es::simd<uint32_t, 16>(0xC8643210u) >> m) & 15u;
                es::simd<float, 16> fl = es::simd<float, 16>(v2) * 0.5f; es::simd<hf, 16> f = fl;
                es::simd<uint32_t, 16> fb = es::simd<uint32_t, 16>(f.template bit_cast_view<uint16_t>()) | ((c & 8u) << 12); ov |= fb << (16 * x);
            }
            es::slm_block_store<uint32_t, 16>(lid * 64, ov);
        }
        meet(b.cnt, b.err, 11, lead, sm);
        // b: the scores of RW rows a thread; the picks' unpacked rows are kept for d
        if (id < T * NB) {
            const int t = id / NB, k = id % NB, nw = rw.nw[t], ns = rw.ns[t]; const bool wn = k < NWT; const int r0 = (wn ? k : k - NWT) * RW, nr = wn ? nw : ns;
            const uint32_t* qh = b.q4 + t * 16384 + (wn ? 8192 : 0); es::simd<float, RW * 16> S = 0.f;
            auto mad = [](auto tag, es::simd<float, RW * 16> c, es::simd<decltype(tag), 256> B, es::simd<decltype(tag), RW * 16> A) SYCL_ESIMD_FUNCTION { using X = decltype(tag); return es::simd<float, RW * 16>(sax::xm::dpas<8, RW, float, float, X, X>(c, B, A)); };
            if (r0 < nr) {
                if (wn) {
                    const uint16_t* wb = win + (size_t) rw.w0[t] * HD;
                    for (int x = 0; x < 32; x += XB) {
                        es::simd<bf, 256> B[XB * 2]; es::simd<uint16_t, RW * 32> A[XB / 2];
#pragma unroll
                        for (int u = 0; u < XB * 2; ++u) B[u] = ldx<bf, 256>(qh + x * 256 + u * 128);
#pragma unroll
                        for (int u = 0; u < XB / 2; ++u) A[u] = es::load_2d<uint16_t, 16, RW, 2>(wb, 2 * HD - 1, nw - 1, 2 * HD - 1, (x + u * 2) * 16, r0);
#pragma unroll
                        for (int u = 0; u < XB; ++u) {
                            es::simd<uint16_t, RW * 16> a = A[u >> 1].template select<RW * 16, 1>((u & 1) * RW * 16); es::simd<bf, RW * 16> ab = a.template bit_cast_view<bf>();
                            S = mad(bf{}, S, B[u * 2], ab); S = mad(bf{}, S, B[u * 2 + 1], ab);
                        }
                    }
                } else {
                    es::simd<int, RW> ps = es::block_load<int, RW>(sel + (size_t) t * stride + r0), row(r0, 1); ps.merge(es::simd<int, RW>(0), row >= ns);
                    es::simd<uint8_t, RW * 32> sb; auto sb32 = sb.template bit_cast_view<uint32_t>(); es::simd<uint8_t, RW * 256> cb; auto cb32 = cb.template bit_cast_view<uint32_t>();
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const uint32_t* p = (const uint32_t*) (ckv + (size_t) (int) ps[r] * RB);
                        cb32.template select<64, 1>(r * 64) = es::block_load<uint32_t, 64>(p); sb32.template select<8, 1>(r * 8) = es::block_load<uint32_t, 8>(p + 64);
                    }
                    for (int x0 = 0; x0 < 32; x0 += XB) {
                        es::simd<hf, 256> B[XB * 2];
#pragma unroll
                        for (int u = 0; u < XB * 2; ++u) B[u] = ldx<hf, 256>(qh + x0 * 256 + u * 128);
#pragma unroll
                        for (int y = 0; y < XB; ++y) {
                            const int x = x0 + y; es::simd<uint16_t, RW> s8 = sb.template select<RW, 32>(x); es::simd<hf, RW> sc = sax::e4m3<RW>(s8); es::simd<hf, RW * 16> A;
#pragma unroll
                            for (int u = 0; u < RW / 4; ++u) {
                                es::simd<uint32_t, 32> ix;
#pragma unroll
                                for (int r = 0; r < 4; ++r) ix.template select<8, 1>(r * 8) = cb.template select<8, 1>((u * 4 + r) * 256 + x * 8);
                                es::simd<uint32_t, 32> g = es::slm_gather<uint32_t, 32>(ix * 4u); auto gh = g.template bit_cast_view<hf>();
#pragma unroll
                                for (int r = 0; r < 4; ++r) { const hf sr = sc[u * 4 + r]; A.template select<16, 1>((u * 4 + r) * 16) = gh.template select<16, 1>(r * 16) * sr; }
                            }
                            es::simd<uint16_t, RW * 16> au = A.template bit_cast_view<uint16_t>(); es::store_2d<uint16_t, 16, RW>(b.k4 + (size_t) t * 512 * HD, 2 * HD - 1, 511, 2 * HD - 1, x * 16, r0, au);
                            S = mad(hf{}, S, B[y * 2], A); S = mad(hf{}, S, B[y * 2 + 1], A);
                        }
                    }
                }
            }
            F<16> mx = kLow;
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                F<16> v = S.template select<16, 1>(i * 16) * scale; v.merge(F<16>(kLow), es::simd<int, 16>(r0 + i) >= nr);
                S.template select<16, 1>(i * 16) = v; mx = es::max<float>(mx, v);
            }
            float* so = b.s4 + (t * NB + k) * RW * 16;
#pragma unroll
            for (int u = 0; u < RW / 4; ++u) es::block_store<float, 64>(so + u * 64, S.template select<64, 1>(u * 64));
            es::block_store<float, 16>(b.m4 + (t * NB + k) * 16, mx);
        }
        meet(b.cnt, b.err, 12, lead, s2);
        // c: one softmax a head over all the rows, 32 rows a thread
        if (id < T * 20) {
            const int t = id / 20, k = id % 20; const bool wn = k < 4; F<16> mx = kLow;
            for (int i = 0; i < NB; i += 16) {
                F<64> r[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) r[u] = es::block_load<float, 64>(b.m4 + (t * NB + i + u * 4) * 16);
#pragma unroll
                for (int u = 0; u < 16; ++u) mx = es::max<float>(mx, F<16>(r[u >> 2].template select<16, 1>((u & 3) * 16)));
            }
            F<64> S[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) S[u] = es::block_load<float, 64>(b.s4 + (t * 640 + k * 32) * 16 + u * 64);
            F<16> sum = 0.f; es::simd<float, 256> E[2], PP[2];
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                F<16> v = S[i >> 2].template select<16, 1>((i & 3) * 16), e = es::exp(v - mx); e.merge(F<16>(0.f), v <= kLow);
                sum += e; E[i >> 4].template select<16, 1>((i & 15) * 16) = e;
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int h = 0; h < 16; ++h) PP[u].template select<16, 1>(h * 16) = E[u].template select<16, 16>(h);
                uint32_t* at = b.p4 + (t * 40 + k * 2 + u) * 256; if (wn) put_p4<bf>(PP[u], at); else put_p4<hf>(PP[u], at);
            }
            es::block_store<float, 16>(b.u4 + (t * 32 + k) * 16, sum); if (k == 0) es::block_store<float, 16>(b.u4 + (t * 32 + 20) * 16, mx);
        }
        meet(b.cnt, b.err, 13, lead, s2);
        // d: the sums, 16 columns of 8 heads a thread
        if (id < T * 64) {
            const int t = id >> 6, a = (id >> 5) & 1, c0 = (id & 31) * 16, nw = rw.nw[t], ns = rw.ns[t]; const uint32_t* P4 = b.p4 + t * 40 * 256 + a * 64;
            es::simd<float, 128> Oc = 0.f;
            auto sums = [&](auto tag, const uint16_t* base, int rows, const uint32_t* pp) SYCL_ESIMD_FUNCTION {
                using X = decltype(tag);
                for (int bk = 0; bk * 16 < rows; bk += 4) {
                    es::simd<uint16_t, 256> L[4]; es::simd<X, 128> p[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) { L[k] = es::load_2d<uint16_t, 16, 16, 1, false, true>(base, 2 * HD - 1, rows - 1, 2 * HD - 1, c0, (bk + k) * 16); p[k * 2] = ldx<X, 128>(pp + (bk + k) * 256); p[k * 2 + 1] = ldx<X, 128>(pp + (bk + k) * 256 + 128); }
#pragma unroll
                    for (int k = 0; k < 4; ++k) { es::simd<X, 256> lb = L[k].template bit_cast_view<X>(); Oc = sax::mad<X>(Oc, lb, p[k * 2]); Oc = sax::mad<X>(Oc, lb, p[k * 2 + 1]); }
                }
            };
            sums(bf{}, win + (size_t) rw.w0[t] * HD, nw, P4); sums(hf{}, b.k4 + (size_t) t * 512 * HD, ns, P4 + 8 * 256);
            F<64> us[5];
#pragma unroll
            for (int u = 0; u < 5; ++u) us[u] = es::block_load<float, 64>(b.u4 + t * 512 + u * 64);
            F<16> mx = es::block_load<float, 16>(b.u4 + t * 512 + 320), den = es::exp(es::block_load<float, 16>(sink) - mx);
#pragma unroll
            for (int k = 0; k < 20; ++k) den += us[k >> 2].template select<16, 1>((k & 3) * 16);
            const F<16> inv = 1.f / den;
#pragma unroll
            for (int h = 0; h < 8; ++h) { const float iv = inv[a * 8 + h]; F<16> r = Oc.template select<16, 1>(h * 16) * iv; es::block_store<float, 16>(const_cast<float*>(o.o) + t * HQ + (a * 8 + h) * HD + c0, r); }
        }
        meet(b.cnt, b.err, 14, lead, nullptr);
        // 1: a head's 32 values a thread
        if (id < T * 256) {
            const int t = id >> 8, k = id & 255, g = k & 15; F<32> r = es::block_load<float, 32>(o.o + t * HQ + k * 32);
            if (g >= 14) {
                const float* ct = cs + t * 64; F<16> c = es::block_load<float, 16>(ct + (g - 14) * 16), sn = es::block_load<float, 16>(ct + 32 + (g - 14) * 16), x = r.template select<16, 2>(0), y = r.template select<16, 2>(1), p, q;
                back(x, y, c, sn, p, q, rot);
                r.template select<16, 2>(0) = p; r.template select<16, 2>(1) = q;
            }
            F<32> v = fp8(r); const int e = (k >> 7) * MT + t; if (o.ko != nullptr) es::block_store<float, 32>(o.ko + t * HQ + k * 32, v);
            put_q8(v, k & 127, b.ot + e * XW<4096>, b.os + e * XS<4096>, b.od + e * XD<4096>, true);
        }
        meet(b.cnt, b.err, 8, lead, s6);
        // 2: wo_a, a row a thread
        {
            const int gi = id >> 10, r = id & 1023; F<T> y = dot<4096, T>(o.wa[gi], r, b.ot + gi * MT * XW<4096>, b.os + gi * MT * XS<4096>, b.od + gi * MT * XD<4096>);
#pragma unroll
            for (int t = 0; t < T; ++t) b.pr[t * 2048 + id] = (float) y[t];
            if (o.ka != nullptr) for (int t = 0; t < T; ++t) o.ka[t * 2048 + id] = (float) y[t];
        }
        meet(b.cnt, b.err, 9, lead, s6);
        // 3: its rounding
        if (id < T * 64) { const int t = id >> 6, k = id & 63; put_q8(es::block_load<float, 32>(b.pr + t * 2048 + k * 32), k, b.pt + t * XW<2048>, b.ps + t * XS<2048>, b.pd + t * XD<2048>, true); }
        meet(b.cnt, b.err, 10, lead, s6);
        // 4: wo_b
        for (int r = id; r < D; r += NT) {
            F<T> y = dot<2048, T>(o.wb, r, b.pt, b.ps, b.pd);
#pragma unroll
            for (int t = 0; t < T; ++t) o.ao[t * D + r] = (float) y[t];
        }
        if (st != nullptr) { es::barrier(); if (lead) stamp(st + 13); }
    });
}
template <int T> void go4r(const AttnOut& o, const AttnAll& q, const float* cs, dpct::queue_ptr s) { if (oneb() & 64) go4<T, 4>(o, q, cs, s); else go4<T, 8>(o, q, cs, s); }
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
    const Buf b = buf(s); const int nb = oneb(); uint64_t* const st0 = tim(1, T, s);
    s->parallel_for(sycl::nd_range<1>(NT, 64), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int lid = (int) it.get_local_id(0), id = lid * G + (int) it.get_group(0); const bool lead = lid == 0;
        uint64_t* const st = st0 == nullptr ? nullptr : st0 + it.get_group(0) * 14; if (st != nullptr && lead) stamp(st);
        es::slm_init<4096>();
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
        meet(b.cnt, b.err, 4, lead, st);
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
        meet(b.cnt, b.err, 5, lead, st);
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
        } else if (id < NE + 2 * FF + T) solve(a, b.part, id - NE - 2 * FF, (nb & 4) != 0);
        else if (o.xq != nullptr && id < NE + 2 * FF + T + 20 * T) {
            // (DS4_ONE_EXP) bit-exact q8k_quant(a.x -> o.xq, o.xd) in idle step-3 threads
            const int qi = id - (NE + 2 * FF + T), qt = qi / 20, qb = qi % 20;
            const float* xp = a.x + (size_t) qt * D + qb * 256;
            float amax = 0.f; int at = 0;
            for (int k = 0; k < 8; ++k) {
                F<32> av = es::abs(es::block_load<float, 32>(xp + k * 32));
                const float m = es::hmax<float>(av);
                if (m > amax) {
                    amax = m;
                    es::simd_mask<32> eq = av == m;
                    es::simd<uint32_t, 1> f = es::fbl<uint32_t, 1>(es::simd<uint32_t, 1>(es::pack_mask<32>(eq)));
                    at = k * 32 + (int) (uint32_t) f[0];
                }
            }
            float dv_v = 0.f;
            if (amax > 0.f) {
                const float mx = xp[at];
                const float iscale = dv<1>(F<1>(-127.0f), F<1>(mx))[0];
                dv_v = dv<1>(F<1>(1.0f), F<1>(iscale))[0];
                for (int k = 0; k < 8; ++k) {
                    F<32> prod = es::block_load<float, 32>(xp + k * 32) * iscale;
                    es::simd<int, 32> qi32 = es::rnde<float, 32>(prod);
                    es::simd<int, 32> cl = es::min<int, 32>(qi32, es::simd<int, 32>(127));
                    es::simd<int8_t, 32> q8 = cl;
                    es::block_store<uint32_t, 8>((uint32_t*) (o.xq + (size_t) qt * D + qb * 256 + k * 32), q8.template bit_cast_view<uint32_t>());
                }
            } else {
                es::simd<uint32_t, 8> z = 0u;
                for (int k = 0; k < 8; ++k) es::block_store<uint32_t, 8>((uint32_t*) (o.xq + (size_t) qt * D + qb * 256 + k * 32), z);
            }
            es::block_store<float, 8>(o.xd + (size_t) qt * 160 + qb * 8, F<8>(dv_v));
        }
        meet(b.cnt, b.err, 6, lead, st);
        // 4: the picks, a token a thread | the shared expert's gate times up, rounded
        if ((nb & 1) != 0) {
            const int gr = (int) it.get_group(0);
            if (gr < T) {
                if (lid < NE / 32) {
                    F<32> l = es::block_load<float, 32>(o.glog + gr * 1024 + lid * 32), bv = es::block_load<float, 32>(o.bias + lid * 32), ex = es::exp(l), sp = l1p<32>(ex); sp.merge(l, l > 20.0f);
                    F<32> r = es::sqrt_ieee<float, 32>(sp); es::slm_block_store<float, 32>(lid * 128, r); F<32> v = r + bv; es::slm_block_store<float, 32>(1536 + lid * 128, v);
                }
                es::barrier();
                if (lid < NE / 8) {   // a value's place: how many are larger, or equal and before it
                    F<32> al[NE / 32];
#pragma unroll
                    for (int q = 0; q < NE / 32; ++q) al[q] = es::slm_block_load<float, 32>(1536 + q * 128);
                    const es::simd<int, 32> ln(0, 1); F<8> me = es::slm_block_load<float, 8>(1536 + lid * 32), ms = es::slm_block_load<float, 8>(lid * 32);
                    for (int k = 0; k < 8; ++k) {
                        const float v = me[k]; const int ix = lid * 8 + k; int at = 0;
                        for (int q = 0; q < NE / 32 && at < KP; ++q) {
                            es::simd_mask<32> m = (al[q] > v) | ((al[q] == v) & (ln + q * 32 < ix)); at += (int) es::cbit(es::pack_mask<32>(m));
                        }
                        if (at < KP) { es::slm_block_store<float, 1>(3072 + at * 4, F<1>(ms.template select<1, 1>(k))); es::slm_block_store<int, 1>(3136 + at * 4, es::simd<int, 1>(ix)); }
                    }
                }
                es::barrier();
                if (lid < KP) {
                    F<8> pv = es::slm_block_load<float, 8>(3072); es::simd<int, 8> pk = es::slm_block_load<int, 8>(3136); float sum = 0.f;
#pragma unroll
                    for (int r = 0; r < KP; ++r) sum += (float) pv[r];
                    const float den = sum + 1e-20f; const int ix = pk[lid], e = gr * PS + lid; F<1> v = pv.template select<1, 1>(lid), q = dv<1>(v, F<1>(den));
                    o.idx[e] = ix; o.w[e] = (float) q[0] * o.scale; o.plan[e] = o.vram[ix];
                }
            } else if (const int n = gr - T + lid * (G - T); n < T * (FF / 32)) {
            const int t = n / (FF / 32), i = n % (FF / 32);
            F<32> gv = es::block_load<float, 32>(o.sg + t * FF + i * 32), uv = es::block_load<float, 32>(o.su + t * FF + i * 32);
            gv = es::min<float, 32>(gv, F<32>(o.lim)); uv = es::min<float, 32>(es::max<float, 32>(uv, F<32>(-o.lim)), F<32>(o.lim));
            F<32> ng = -gv, dn = es::exp(ng); dn = dn + 1.0f; F<32> v = dv<32>(gv, dn) * uv;
            put_q8(v, i, b.qt + t * XW<FF>, b.qs + t * XS<FF>, b.qd + t * XD<FF>, true);
            }
        } else if (id < T) {
            const float* gl = o.glog + id * 1024; F<NE> sc, bs;
            for (int q = 0; q < NE; q += 32) {
                F<32> l = es::block_load<float, 32>(gl + q), ex = es::exp(l), sp = l1p<32>(ex); sp.merge(l, l > 20.0f);
                F<32> r = es::sqrt_ieee<float, 32>(sp); sc.template select<32, 1>(q) = r; bs.template select<32, 1>(q) = r + es::block_load<float, 32>(o.bias + q);
            }
            if (st != nullptr && lead) stamp(st + 10);   // (where the one thread's time goes)
            int pick[KP];
            for (int r = 0; r < KP; ++r) {
                float best = -3.402823466e+38f; int at = 0;
                for (int q = 0; q < NE; q += 32) { F<32> v = bs.template select<32, 1>(q); const float m = es::hmax<float>(v); if (m > best) best = m, at = q; }
                F<32> v = bs.template select<32, 1>(at); es::simd_mask<32> eq = v == best; const uint32_t bits = es::pack_mask<32>(eq);
                es::simd<uint32_t, 1> f = es::fbl<uint32_t, 1>(es::simd<uint32_t, 1>(bits)); const int ix = at + (int) (uint32_t) f[0]; pick[r] = ix; bs.template select<1, 1>(ix) = -3.402823466e+38f;
            }
            if (st != nullptr && lead) stamp(st + 11);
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
        meet(b.cnt, b.err, 7, lead, st);
        // (DS4_ONE_EXP) parallel moe_win_group_par in WG 0 (48 threads, 2 barriers, disjoint SLM phases)
        if ((int) it.get_group(0) == 0 && o.grp_ptr != nullptr) {
            constexpr int ne = T * 8;
            uint64_t p = 0ull;
            if (lid < ne && (lid & 7) < KP) p = (uint64_t) o.plan[lid];
            if (lid < ne) es::slm_scalar_store<uint64_t>((uint32_t) (lid * 8), p);
            es::barrier();
            int f = -1;
            if (lid < ne && p != 0ull) {
                f = lid;
                for (int j = 0; j < lid; ++j) {
                    if (es::slm_scalar_load<uint64_t>((uint32_t) (j * 8)) == p) { f = j; break; }
                }
            }
            if (lid < ne) es::slm_scalar_store<int>(512u + (uint32_t) (lid * 4), f);
            es::barrier();
            if (lid < ne && f >= 0) {
                int start = 0, pos = 0;
                for (int j = 0; j < ne; ++j) {
                    const int fj = es::slm_scalar_load<int>(512u + (uint32_t) (j * 4));
                    if (fj >= 0 && fj < f) ++start;
                }
                for (int j = 0; j < lid; ++j) {
                    if (es::slm_scalar_load<int>(512u + (uint32_t) (j * 4)) == f) ++pos;
                }
                o.grp_ent[start + pos] = lid;
                if (f == lid) {
                    int g = 0;
                    for (int j = 0; j < lid; ++j) {
                        if (es::slm_scalar_load<int>(512u + (uint32_t) (j * 4)) == j) ++g;
                    }
                    o.grp_ptr[g] = (unsigned long long) p;
                    o.grp_start[g] = start;
                }
            }
            if (lid == 0) {
                int ng = 0, tot = 0;
                for (int j = 0; j < ne; ++j) {
                    const int fj = es::slm_scalar_load<int>(512u + (uint32_t) (j * 4));
                    if (fj == j) ++ng;
                    if (fj >= 0) ++tot;
                }
                o.grp_start[ng] = tot;
                *o.n_groups = ng;
            }
        }
        // 5: the shared expert's last matrix
        for (int r = id; r < D; r += NT) {
            F<T> y = dot<FF, T>(o.s2, r, b.qt, b.qs, b.qd);
#pragma unroll
            for (int t = 0; t < T; ++t) o.out[t * D + r] = (float) y[t];
        }
        if (st != nullptr) { es::barrier(); if (lead) stamp(st + 9); }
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
// the turns of this layer's attention-in are on the card already (attn_in_one, same freqs, same rows)
bool attn_out_one(const AttnOut& o, int T, dpct::queue_ptr s) {
    if (T < 1 || T > one::MT) return false;
    one::Buf& b = one::buf(s); int k = b.fr[0] == o.freqs ? 0 : 1;
    if (b.fr[k] != o.freqs || b.at[k] != o.pos || b.nt[k] < T) return false;
    const float* cs = b.cs + k * one::MT * 64;
    switch (T) { case 1: one::go3<1>(o, cs, s); break; case 2: one::go3<2>(o, cs, s); break; case 3: one::go3<3>(o, cs, s); break; case 4: one::go3<4>(o, cs, s); break; case 5: one::go3<5>(o, cs, s); break; default: one::go3<6>(o, cs, s); }
    return true;
}
bool attn_all_one(const AttnOut& o, const AttnAll& q, int T, dpct::queue_ptr s) {
    if (T < 1 || T > one::MT || !q.on) return false;
    one::Buf& b = one::buf(s); int k = b.fr[0] == o.freqs ? 0 : 1;
    if (b.fr[k] != o.freqs || b.at[k] != o.pos || b.nt[k] < T) return false;
    const float* cs = b.cs + k * one::MT * 64;
    switch (T) { case 1: one::go4r<1>(o, q, cs, s); break; case 2: one::go4r<2>(o, q, cs, s); break; case 3: one::go4r<3>(o, q, cs, s); break; case 4: one::go4r<4>(o, q, cs, s); break; case 5: one::go4r<5>(o, q, cs, s); break; default: one::go4r<6>(o, q, cs, s); }
    return true;
}
void one_force(int bits) { one::oneb_set = bits; }
// in: the heads before finish(), raw: after it with no rounding; cnt[place 0 / 1][form 0-2]
void one_rot_probe(const float* in, const float* raw, const float* freqs, int pos, int T, uint32_t* cnt, dpct::queue_ptr s) {
    one::Buf& b = one::buf(s); int k = b.fr[0] == freqs ? 0 : 1; const float* cs = b.cs + k * one::MT * 64; (void) pos;
    s->parallel_for(sycl::nd_range<1>(T * 32, 32), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd; using namespace one;
        const int id = (int) it.get_global_id(0), t = id >> 5, h = (id & 31) >> 1, g = id & 1, at = t * HQ + h * HD + 448 + g * 32; const float* ct = cs + t * 64;
        F<32> r = es::block_load<float, 32>(in + at), w = es::block_load<float, 32>(raw + at); F<16> c = es::block_load<float, 16>(ct + g * 16), sn = es::block_load<float, 16>(ct + 32 + g * 16), x = r.template select<16, 2>(0), y = r.template select<16, 2>(1), wp = w.template select<16, 2>(0), wq = w.template select<16, 2>(1);
        for (int v = 0; v < 3; ++v) {
            F<16> p, q; back(x, y, c, sn, p, q, v * 4);
            es::simd<uint32_t, 1> zo = 0u, np = es::cbit(es::pack_mask<16>(p.template bit_cast_view<uint32_t>().read() != wp.template bit_cast_view<uint32_t>().read())), nq = es::cbit(es::pack_mask<16>(q.template bit_cast_view<uint32_t>().read() != wq.template bit_cast_view<uint32_t>().read()));
            es::atomic_update<es::atomic_op::add, uint32_t, 1>(cnt + v, zo, np); es::atomic_update<es::atomic_op::add, uint32_t, 1>(cnt + 3 + v, zo, nq);
        }
    });
}

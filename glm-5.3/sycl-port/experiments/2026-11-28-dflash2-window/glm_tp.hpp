// glm_tp.hpp - (tp) tensor-parallel pair for part 0 of a GLM layer split (test tree only).
// STRATA_GLM_TP_PEER=<device>: part 0's layers are split by output rows between part 0 (rank 0) and a peer model on
// <device> (rank 1). Every sliced GEMV computes its rank's half of the rows from the full input; the pair swaps
// halves through host USM (one fused kernel a swap: pack, flag, spin, unpack - device waits only). Everything else
// (hyper-connections, KDA recurrence, attention, routes) runs in full on both ranks. Side state keyed by the model
// pointer, so no engine struct changes layout.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <unordered_map>
#include <vector>

struct GlmTp {
    void* peer = nullptr;          // the other rank's Glm5Model
    int rank = -1;                 // 0 / 1
    int peer_dev = -1;             // (rank 0) the peer's device
    uint8_t* hbuf = nullptr;       // host USM [2 parity][2 rank][cap]
    unsigned* flags = nullptr;     // host USM [rank * 16]
    unsigned* errw = nullptr;      // host USM: spin timeouts
    size_t cap = 0;
    unsigned seq = 0;              // this rank's swaps so far (both ranks run the same sequence)
    uint8_t* hqh = nullptr;        // device: this rank's half of the routed experts' h (q8_1), packed
    std::vector<size_t> gu_full, dn_full;   // a layer's full expert role bytes (the shard offsets)
    int sliced = 0;                // tensors uploaded as a half (load report)
    std::unordered_set<const void*> wptr;   // the sliced tensors' device copies (a job on any other weight is refused)
    std::thread th;                // (rank 0) the peer's token, driven from its own host thread
    bool peer_ok = true;
    std::string peer_err;
    unsigned said_timeouts = 0;
};
inline std::unordered_map<const void*, GlmTp>& glm_tp_map() {
    static std::unordered_map<const void*, GlmTp> m;
    return m;
}
inline std::mutex& glm_tp_mu() {
    static std::mutex m;
    return m;
}
inline GlmTp* glm_tp_on(const void* model) {
    std::lock_guard<std::mutex> lk(glm_tp_mu());
    auto it = glm_tp_map().find(model);
    return it == glm_tp_map().end() || it->second.rank < 0 ? nullptr : &it->second;
}
inline GlmTp& glm_tp_make(const void* model) {
    std::lock_guard<std::mutex> lk(glm_tp_mu());
    return glm_tp_map()[model];
}
// expert e's part `role` (0 gate, 1 up, 2 down) of layer il: its offset in the pack's tensor of that part, for a rank's
// half (gu / dn = the rank's half sizes) - or the whole expert's (no TP)
inline uint64_t glm_tp_eoff(const void* m, int il, int e, int role, size_t gu, size_t dn) {
    const size_t h = role == 2 ? dn : gu;
    GlmTp* T = glm_tp_on(m);
    if (T == nullptr) return (uint64_t) e * h;
    const size_t f = role == 2 ? T->dn_full[(size_t) il] : T->gu_full[(size_t) il];
    return (uint64_t) e * f + (uint64_t) T->rank * h;
}
// the dense tensors split by output rows (the rest stay whole on both ranks)
inline bool glm_tp_sliced(const std::string& name) {
    static const char* const kS[] = {".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
                                     ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
                                     ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"};
    if (name.rfind("blk.", 0) != 0) return false;
    for (const char* s : kS) {
        const size_t n = std::strlen(s);
        if (name.size() > n && name.compare(name.size() - n, n, s) == 0) return true;
    }
    return false;
}

#ifdef GLM_TP_KERNELS
// one swap's pieces: rank r's own half of piece c is read from src + c * src_stride (half bytes) and lands at
// dst + c * dst_stride + r * half; the peer's half lands at dst + c * dst_stride + (1 - r) * half
struct GlmTpSeg {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    uint32_t half = 0, count = 1, src_stride = 0, dst_stride = 0;
};
struct GlmTpSegs {
    GlmTpSeg s[4];
    uint32_t pk[4];   // each piece's offset in the packed host row (words)
    int n = 0;
};
inline bool glm_tp_swap(GlmTp* T, sycl::queue* q, const GlmTpSeg* segs, int n) {
    GlmTpSegs S;
    S.n = n;
    size_t words = 0;
    for (int i = 0; i < n; ++i) {
        S.s[i] = segs[i];
        S.pk[i] = (uint32_t) words;
        if (segs[i].half % 4 != 0) return false;
        words += (size_t) segs[i].half / 4 * segs[i].count;
    }
    if (words * 4 > T->cap) return false;
    const unsigned seq = ++T->seq;
    const int r = T->rank, par = (int) (seq & 1u);
    uint32_t* mine = (uint32_t*) (T->hbuf + ((size_t) par * 2 + r) * T->cap);
    const uint32_t* other = (const uint32_t*) (T->hbuf + ((size_t) par * 2 + (1 - r)) * T->cap);
    unsigned* fm = T->flags + 16 * r;
    const unsigned* fo = T->flags + 16 * (1 - r);
    unsigned* ew = T->errw;
    q->parallel_for(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> it) {
        const uint32_t lid = (uint32_t) it.get_local_id(0);
        for (int i = 0; i < S.n; ++i) {
            const GlmTpSeg& g = S.s[i];
            const uint32_t hw = g.half / 4;
            for (uint32_t c = 0; c < g.count; ++c) {
                const uint32_t* sp = (const uint32_t*) (g.src + (size_t) c * g.src_stride);
                uint32_t* dp = (uint32_t*) (g.dst + (size_t) c * g.dst_stride + (size_t) r * g.half);
                uint32_t* hp = mine + S.pk[i] + (size_t) c * hw;
                const bool same = (const void*) sp == (const void*) dp;
                for (uint32_t w = lid; w < hw; w += 1024) {
                    const uint32_t v = sp[w];
                    hp[w] = v;
                    if (!same) dp[w] = v;
                }
            }
        }
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        sycl::group_barrier(it.get_group());
        if (lid == 0) {
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            *(volatile unsigned*) fm = seq;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            unsigned k = 0;
            for (; k < (1u << 27); ++k) {
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                if ((int) (*(volatile const unsigned*) fo - seq) >= 0) break;
            }
            if (k == (1u << 27)) *(volatile unsigned*) ew = *(volatile unsigned*) ew + 1u;
        }
        sycl::group_barrier(it.get_group());
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        for (int i = 0; i < S.n; ++i) {
            const GlmTpSeg& g = S.s[i];
            const uint32_t hw = g.half / 4;
            for (uint32_t c = 0; c < g.count; ++c) {
                uint32_t* dp = (uint32_t*) (g.dst + (size_t) c * g.dst_stride + (size_t) (1 - r) * g.half);
                const volatile uint32_t* hp = other + S.pk[i] + (size_t) c * hw;
                for (uint32_t w = lid; w < hw; w += 1024) dp[w] = hp[w];
            }
        }
    });
    return true;
}
// the sliced jobs (float outputs) on this rank's half of their rows plus the replicated ones whole, in one launch; then
// the halves swapped: each sliced y ends up whole on both ranks
template <class Job, class Mv>
inline bool glm_tp_mv(GlmTp* T, const Job* j, int n, const Job* x, int nx, sycl::queue* q, Mv&& mv) {
    Job c[8];
    GlmTpSeg sg[4];
    if (n < 1 || n > 4 || nx < 0 || n + nx > 8) return false;
    for (int i = 0; i < n; ++i) {
        if (T->wptr.find(j[i].w) == T->wptr.end()) return false;   // not a sliced tensor: its rows are whole
        c[i] = j[i];
        const int h = j[i].n_out / 2;
        if (j[i].n_out % 2 != 0) return false;
        c[i].n_out = h;
        c[i].y = j[i].y + (size_t) T->rank * h;
        const uint32_t cs = (uint32_t) ((j[i].ncol > 1 ? j[i].y_cstride : j[i].n_out) * 4);
        sg[i].src = (const uint8_t*) c[i].y;
        sg[i].dst = (uint8_t*) j[i].y;
        sg[i].half = (uint32_t) h * 4;
        sg[i].count = (uint32_t) (j[i].ncol > 1 ? j[i].ncol : 1);
        sg[i].src_stride = cs;
        sg[i].dst_stride = cs;
    }
    for (int i = 0; i < nx; ++i) c[n + i] = x[i];
    if (!mv(c, n + nx)) return false;
    return glm_tp_swap(T, q, sg, n);
}
// a sliced job on this rank's rows only, its output half at y + rank * n_out / 2 (no swap: the next op reads the half)
template <class Job, class Mv>
inline bool glm_tp_mv_half(GlmTp* T, const Job& j, Mv&& mv) {
    if (T->wptr.find(j.w) == T->wptr.end() || j.n_out % 2 != 0 || j.ncol > 1) return false;
    Job c = j;
    c.n_out = j.n_out / 2;
    c.y = j.y + (size_t) T->rank * c.n_out;
    return mv(&c, 1);
}
#endif

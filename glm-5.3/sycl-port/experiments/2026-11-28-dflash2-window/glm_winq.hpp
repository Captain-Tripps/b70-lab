// (winq, 2026-11-28) STRATA_GLM_WIN_QCTX=1: the DFlash pipelined verify window runs every part but the last on queues
// in a context of its own card instead of the one shared Windows context, so the crew's enqueue threads stop queueing
// on the shared context's lock.  The last part stays shared (the drafter's streams and the picks' events live there).
// Allocations stay in the shared context: a per-card queue reads, copies and sets same-card device USM and host USM.
// An event cannot cross contexts, so a window token's hop between parts goes through a host-USM flag: the sender's
// queue stores a rising seq after the rows (a system fence first), the receiver's queue spins on it (ESIMD invalidate +
// load, as ds4's DEVWAIT) - no host wait at the hop.  Off: nothing here runs.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <dpct/dpct.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

struct GlmWq {
    dpct::queue_ptr own[3] = {nullptr, nullptr, nullptr};      // cs, copy, ps in the card's own context
    dpct::queue_ptr shared[3] = {nullptr, nullptr, nullptr};   // the queues they stand in for while swapped
    bool swapped = false;
    unsigned* flag_h = nullptr;   // host USM: [0] this part's hop seq (it is the sender)
    unsigned seq = 0;             // the last seq signalled
    unsigned seq_push = 0;        // the last seq handed out by win_pipe_push (each pushed token: one hop a part)
    unsigned slot_seq[64] = {};
    float* hop_own = nullptr;      // the window's hop rows (both banks) in the sender's own context
    float* hop_shared = nullptr;   // W.hop_h it stands in for while swapped
    sycl::event mk[64][6];          // (debug) markers on this part's queue per slot: spin, rows in, layers, rows out, signal, enter
    bool mk_on[64][6] = {};
    sycl::event lay[16][64];        // (debug) a marker after each layer (index il - l0) of window token t
    bool lay_on[16][64] = {};   // the seq of each window slot's hop (read by the next part's thread after `done`)
};

inline bool glm_wq_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_GLM_WIN_QCTX");
        const bool v = e != nullptr && std::atoi(e) != 0;
        if (v) std::fprintf(stderr, "glm winq: pipelined window parts in per-card contexts (STRATA_GLM_WIN_QCTX)\n");
        return v;
    }();
    return on;
}
inline int glm_wq_env(const char* n) {
    const char* e = std::getenv(n);
    return e != nullptr ? std::atoi(e) : 0;
}
// STRATA_GLM_WQ_DEBUG=N: the first N hops / picks printed; STRATA_GLM_WQ_HOSTWAIT=1: per-card contexts, host-waited hops
inline int glm_wq_dbg() {
    static const int v = glm_wq_env("STRATA_GLM_WQ_DEBUG");
    return v;
}
inline bool glm_wq_hostwait() {
    static const bool v = glm_wq_env("STRATA_GLM_WQ_HOSTWAIT") != 0;
    return v;
}
inline bool glm_wq_say() {   // one more debug line allowed
    static std::atomic<int> n{0};
    return glm_wq_dbg() > 0 && n.fetch_add(1) < glm_wq_dbg();
}
inline std::mutex& glm_wq_mu() {
    static std::mutex mu;
    return mu;
}
inline GlmWq& glm_wq(const void* key) {   // by FastState (node-based map: references stay valid)
    static std::unordered_map<const void*, GlmWq> m;
    std::lock_guard<std::mutex> lk(glm_wq_mu());
    return m[key];
}
inline GlmWq* glm_wq_live(const void* key) {   // the part's entry while its queues are swapped, else null
    if (!glm_wq_on()) return nullptr;
    GlmWq& x = glm_wq(key);
    return x.swapped ? &x : nullptr;
}
inline sycl::context glm_wq_context(const sycl::device& d) {
    static std::mutex mu;
    static std::vector<std::pair<sycl::device, sycl::context>> made;
    std::lock_guard<std::mutex> lk(mu);
    for (auto& pr : made)
        if (pr.first == d) return pr.second;
    made.emplace_back(d, sycl::context(d));
    return made.back().second;
}
inline void glm_wq_signal(dpct::queue_ptr q, unsigned* f, unsigned v) {
    q->single_task([=] {
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        *(volatile unsigned*) f = v;
    });
}
inline void glm_wq_spin(dpct::queue_ptr q, const unsigned* f0, unsigned v) {
    unsigned* f = const_cast<unsigned*>(f0);
    if ((int) (*(volatile const unsigned*) f - v) >= 0) return;   // already there: no kernel
    q->single_task([=]() SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::simd<uint32_t, 1> off(0u);
        for (unsigned i = 0; i < 0x40000000u; ++i) {
            es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::system>();
            es::simd<unsigned, 1> r = es::gather<unsigned, 1>(f, off);
            if ((int) ((unsigned) r[0] - v) >= 0) break;
        }
        es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::system>();
        *(volatile unsigned*) (f + 4) = v;   // (debug) the seq this spin got past, in flag_h[4]
    });
}

// (debug, STRATA_GLM_WQ_DEBUG) a marker on q after step i of slot sl, and its status letter: C done, R running, S queued, - none
// STRATA_GLM_WQ_TIME=1: the markers without the debug lines; each part's layer time a window token (device clock,
// rows in -> layers done: GPU time plus any wait for the host's enqueue) and its idle gap before the rows came in,
// summed when a slot is reused and printed at exit
inline bool glm_wq_time() {
    static const bool v = glm_wq_env("STRATA_GLM_WQ_TIME") != 0;
    return v;
}
struct GlmWqTime {
    std::mutex mu;
    std::vector<std::pair<const void*, int>> order;   // key, part (first marked order)
    double lay[8] = {}, gap[8] = {}, hop[8] = {};
    double ly[8][16] = {};
    long nly[8] = {}; int nl[8] = {};
    long n[8] = {}, ng[8] = {};
    unsigned long long last_end[8] = {};
    int part_of(const void* key) {
        for (auto& o : order) if (o.first == key) return o.second;
        return 99;
    }
    void set(const void* key, int k) {
        for (auto& o : order) if (o.first == key) return;
        order.emplace_back(key, k);
    }
    ~GlmWqTime() {
        for (int k = 0; k < 8; ++k)
            if (n[k] > 0)
                std::fprintf(stderr, "glm winq time: part %d: layers %.3f ms a token (%ld), rows-in wait %.3f, idle before rows %.3f ms (%ld)\n",
                             k, lay[k] / n[k], n[k], hop[k] / n[k], ng[k] ? gap[k] / ng[k] : 0.0, ng[k]);
        for (int k = 0; k < 8; ++k)
            if (nly[k] > 0) {
                std::fprintf(stderr, "glm winq time: part %d layer i (vs i-1) ms:", k);
                for (int j = 1; j < nl[k] && j < 16; ++j) std::fprintf(stderr, " %.3f", ly[k][j] / nly[k]);
                std::fprintf(stderr, " (%ld)\n", nly[k]);
            }
    }
};
inline GlmWqTime& glm_wq_t() { static GlmWqTime t; return t; }
inline unsigned long long glm_wq_end(sycl::event& e) {
    return e.get_profiling_info<sycl::info::event_profiling::command_end>();
}
inline void glm_wq_mark(const void* key, int sl, int i, dpct::queue_ptr q) {
    if ((glm_wq_dbg() <= 0 && !glm_wq_time()) || sl < 0 || sl >= 64) return;
    GlmWq& x = glm_wq(key);
    const auto done = [](sycl::event& e) {
        return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    };
    if (glm_wq_time() && i == 1 && x.mk_on[sl][1] && x.mk_on[sl][2] && done(x.mk[sl][2]) && done(x.mk[sl][1]) &&
        (!x.mk_on[sl][0] || done(x.mk[sl][0]))) {   // the slot's last use, when finished (never blocks)
        try {
            GlmWqTime& T = glm_wq_t();
            std::lock_guard<std::mutex> lk(T.mu);
            const int k = T.part_of(key);
            if (k < 8) {
                const unsigned long long e1 = glm_wq_end(x.mk[sl][1]), e2 = glm_wq_end(x.mk[sl][2]);
                T.lay[k] += (double) (e2 - e1) * 1e-6; T.n[k]++;
                if (x.mk_on[sl][0]) { const unsigned long long e0 = glm_wq_end(x.mk[sl][0]); T.hop[k] += (double) (e1 - e0) * 1e-6; }
            }
        } catch (...) {}
    }
    x.mk[sl][i] = q->ext_oneapi_submit_barrier();
    x.mk_on[sl][i] = true;
}
inline char glm_wq_mk(const void* key, int sl, int i) {
    GlmWq& x = glm_wq(key);
    if (!x.mk_on[sl][i]) return '-';
    const auto st = x.mk[sl][i].get_info<sycl::info::event::command_execution_status>();
    return st == sycl::info::event_command_status::complete ? 'C' : st == sycl::info::event_command_status::running ? 'R' : 'S';
}

inline void glm_wq_lay(const void* key, int t, int i, dpct::queue_ptr q) {
    if ((glm_wq_dbg() <= 0 && !glm_wq_time()) || t < 0 || t >= 16 || i < 0 || i >= 64) return;
    GlmWq& x = glm_wq(key);
    if (glm_wq_time() && i == 0) {   // token t's layer marks of its last use: per-layer device time, when finished
        int nl = 0;
        while (nl < 64 && x.lay_on[t][nl]) ++nl;
        bool ok = nl >= 2;
        for (int j = 0; ok && j < nl; ++j)
            ok = x.lay[t][j].get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
        if (ok) {
            try {
                GlmWqTime& T = glm_wq_t();
                std::lock_guard<std::mutex> lk(T.mu);
                const int k = T.part_of(key);
                if (k < 8) {
                    unsigned long long prev = glm_wq_end(x.lay[t][0]);
                    for (int j = 1; j < nl && j < 16; ++j) {
                        const unsigned long long e = glm_wq_end(x.lay[t][j]);
                        T.ly[k][j] += (double) (e - prev) * 1e-6; prev = e;
                    }
                    T.nly[k]++; T.nl[k] = nl;
                }
            } catch (...) {}
        }
    }
    x.lay[t][i] = q->ext_oneapi_submit_barrier();
    x.lay_on[t][i] = true;
}
inline void glm_wq_lay_str(const void* key, int t, char* out) {   // one letter a layer (C / R / S / -), 64 + 1 bytes
    GlmWq& x = glm_wq(key);
    int n = 0;
    for (int i = 0; i < 64 && t >= 0 && t < 16; ++i) {
        if (!x.lay_on[t][i]) continue;
        const auto st = x.lay[t][i].get_info<sycl::info::event::command_execution_status>();
        out[n++] = st == sycl::info::event_command_status::complete ? 'C' : st == sycl::info::event_command_status::running ? 'R' : 'S';
    }
    out[n] = 0;
}

// STRATA_GLM_WQ_FREE (on with STRATA_GLM_WIN_QCTX; =0 off): a part whose hop in is a device spin enqueues a token without
// waiting for the previous part's thread to have enqueued it - the seq it spins on was handed out at the push
inline bool glm_wq_free_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GLM_WQ_FREE"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}
inline bool glm_wq_tail_host() {
    static const bool v = glm_wq_env("STRATA_GLM_WQ_TAIL_HOST") != 0;
    return v;
}
// the tail's hop in for window token t host-waits: TAIL_HOST=1 every token, =2 only the window's first token (the
// drafter runs beside it; the drafts' tokens are queued after the drafts are done, so their spins do not delay it)
inline bool glm_wq_tail_host_t(int t) {
    static const int v = glm_wq_env("STRATA_GLM_WQ_TAIL_HOST");
    return v == 1 || (v == 2 && t == 0);
}

inline void glm_wq_t_part(const void* key, int k) {
    if (!glm_wq_time()) return;
    GlmWqTime& T = glm_wq_t();
    std::lock_guard<std::mutex> lk(T.mu);
    T.set(key, k);
}

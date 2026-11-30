# STRATA_GLM_DFLASH_TL gains " a0 <ms>": when card 0's queue finished the window's first token (the anchor), from the
# same t_anchor as tl_ready - so tl_ready - a0 is how long card 0 sat waiting for the drafts, per round.
# STRATA_GLM_DFLASH_DELAY_US=<us>: the host holds each pipelined round's drafts that long before pushing them (a
# causal check: the decode's slope against it is the fraction of rounds whose drafts gate card 0).
import sys, re, pathlib
root = pathlib.Path(sys.argv[1]) / "src" / "core"

def after_includes(s, add):
    last = [m.end() for m in re.finditer(r"^#include[^\n]*\n", s, re.M)][-1]
    return s[:last] + add + s[last:]

w = root / "glm_window.dp.cpp"; s = w.read_text(encoding="utf-8")
assert "g_glm_tl_a0_ns" not in s
s = after_includes(s, r'''#include <atomic>
#include <condition_variable>
#include <deque>
// (STRATA_GLM_DFLASH_TL, diagnostic) when card 0's queue finished a pipelined window's first token, steady_clock ns
std::atomic<long long> g_glm_tl_a0_ns{0};
namespace {
bool glm_tl_a0_on() {
    static const bool on = getenv("STRATA_GLM_DFLASH_TL") != nullptr;
    return on;
}
struct GlmTlA0Watch {   // one thread waits for each marker and stamps the time it completed
    std::mutex mu;
    std::condition_variable cv;
    std::deque<sycl::event> q;
    GlmTlA0Watch() {
        std::thread([this] {
            for (;;) {
                sycl::event e;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return !q.empty(); });
                    e = q.front();
                    q.pop_front();
                }
                e.wait();
                g_glm_tl_a0_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            }
        }).detach();
    }
    void push(sycl::event e) {
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(e);
        }
        cv.notify_one();
    }
};
}  // namespace
''')
old = '''                        if (!crew_->failed.load(std::memory_order_relaxed) && !win_pipe_part(k, t, e)) {
                            std::lock_guard<std::mutex> lk(crew_->emu);
                            if (crew_->err.empty()) crew_->err = e;
                            crew_->failed.store(true);
                        }
'''
assert s.count(old) == 1
s = s.replace(old, old + '''                        if (k == 0 && t == 0 && glm_tl_a0_on()) {   // (diagnostic) card 0 done with the anchor
                            static GlmTlA0Watch* watch = new GlmTlA0Watch();
                            watch->push(fast_->cs->ext_oneapi_submit_barrier());
                        }
''')
w.write_text(s, encoding="utf-8", newline="")

d = root / "glm_dflash.dp.cpp"; s = d.read_text(encoding="utf-8")
assert "g_glm_tl_a0_ns" not in s
s = after_includes(s, "#include <atomic>\nextern std::atomic<long long> g_glm_tl_a0_ns;   // glm_window.dp.cpp (STRATA_GLM_DFLASH_TL)\n")
old = '''        if (!D.draft_finish(d, err, stats != nullptr ? &conf : nullptr, explore ? 0 : n_min, explore ? 0.0f : p_cum))
            return false;
'''
assert s.count(old) == 1
s = s.replace(old, old + '''        {   // (diagnostic) STRATA_GLM_DFLASH_DELAY_US: hold the drafts as if the draft took that much longer
            static const int delay_us = [] {
                const char* v = getenv("STRATA_GLM_DFLASH_DELAY_US");
                return v != nullptr ? std::atoi(v) : 0;
            }();
            if (delay_us > 0 && pipe) {
                const auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(delay_us)) {}
            }
        }
''')
old = '''                for (const double v : tl_pick) std::fprintf(tl, " %.3f", v);
                std::fprintf(tl, "\n");'''
assert s.count(old) == 1, "tl print"
s = s.replace(old, '''                for (const double v : tl_pick) std::fprintf(tl, " %.3f", v);
                {   // (diagnostic) card 0's anchor done, ms after t_anchor (-1: the stamp did not arrive within 20 ms)
                    const long long an = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        t_anchor.time_since_epoch()).count();
                    const auto w0 = std::chrono::steady_clock::now();
                    long long a0 = g_glm_tl_a0_ns.load();
                    while (a0 <= an && std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(20)) {
                        std::this_thread::yield();
                        a0 = g_glm_tl_a0_ns.load();
                    }
                    std::fprintf(tl, " a0 %.3f", a0 > an ? (double) (a0 - an) * 1e-6 : -1.0);
                }
                std::fprintf(tl, "\n");''')
d.write_text(s, encoding="utf-8", newline="")
print("patched")

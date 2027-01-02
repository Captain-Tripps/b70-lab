"""GLM winq (2026-11-28): STRATA_GLM_WIN_QCTX=1 - the DFlash pipelined verify window runs the parts but the last on
queues in a context of their own card (glm_winq.hpp) and each window token's hop between parts goes through a host-USM
flag + an ESIMD spin instead of the host wait (fixups13). Off by default: nothing changes without the env.
usage: python glm_winq.py <src/core dir> <glm_winq.hpp>"""
import pathlib, shutil, sys

core = pathlib.Path(sys.argv[1])
shutil.copyfile(sys.argv[2], core / "glm_winq.hpp")


def patch(name, edits):
    p = core / name
    raw = p.read_bytes()
    crlf = b"\r\n" in raw
    s = raw.decode("utf-8").replace("\r\n", "\n")
    if "glm_winq.hpp" in s:
        print(name, "already patched")
        return
    for old, new in edits:
        n = s.count(old)
        if n != 1:
            raise SystemExit("%s: anchor count %d: %r" % (name, n, old[:90]))
        s = s.replace(old, new)
    p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))
    print(name, "patched", "crlf" if crlf else "lf")


INC = ('#include "maya_compat.hpp"\n', '#include "maya_compat.hpp"\n#include "glm_winq.hpp"   // (winq) STRATA_GLM_WIN_QCTX\n')

RECV_OLD = r"""        (prev->fast_->win.ev_tok[sl])->wait(); // SYCL port (fixups13): cross-device barrier aborts on Windows L0 - host wait
"""
RECV_NEW = r"""        GlmWq* xq = (glm_wq_hostwait() || (m->split_next_ == nullptr && glm_wq_tail_host_t(t)))
                         ? nullptr : glm_wq_live(prev->fast_);   // (TAIL_HOST: no spin on the drafter's card)
        if (glm_wq_say())
            std::fprintf(stderr, "wq recv k%d t%d sl%d %s want %u flag %u\n", k, t, sl, xq ? "spin" : "host",
                         xq ? xq->slot_seq[sl] : 0u, xq ? *(volatile unsigned*) xq->flag_h : 0u);
        if (xq != nullptr)   // (winq) the sender's flag: a device spin, no host wait
            glm_wq_spin(F->cs, xq->flag_h, xq->slot_seq[sl]);
        else
""" + RECV_OLD
SEND_OLD = r"""        maya_kcopy(F->cs, W.hop_h + (size_t)sl * hcE, m->state_, hcE * sizeof(float));
        dpct::sync_barrier(W.ev_tok[sl], F->cs);
"""
SEND_NEW = r"""        maya_kcopy(F->cs, W.hop_h + (size_t)sl * hcE, m->state_, hcE * sizeof(float));
        if (GlmWq* xq = glm_wq_hostwait() ? nullptr : glm_wq_live(F)) {   // (winq) the flag carries the hop
            xq->slot_seq[sl] = ++xq->seq;   // (read by the next part's thread after `done`)
            glm_wq_signal(F->cs, xq->flag_h, xq->seq);
            if (glm_wq_say()) std::fprintf(stderr, "wq send k%d t%d sl%d seq %u\n", k, t, sl, xq->seq);
        } else if (glm_wq_say()) {
            std::fprintf(stderr, "wq send k%d t%d sl%d event\n", k, t, sl);
        }
        dpct::sync_barrier(W.ev_tok[sl], F->cs);
"""
PICK_OLD = r"""    while ((e = dpct::sycl_event_query(WT.ev_pick[sl])) == 1)
        std::this_thread::yield();
"""
PICK_NEW = r"""    {
        const auto wq_t0 = std::chrono::steady_clock::now();
        bool wq_told = false;
        int wq_n = 0;
        while ((e = dpct::sycl_event_query(WT.ev_pick[sl])) == 1) {
            std::this_thread::yield();
            if (glm_wq_dbg() > 0 && std::chrono::steady_clock::now() - wq_t0 > std::chrono::seconds(wq_told ? 20 : 3) && wq_n < 2) {
                wq_told = true;
                ++wq_n;   // (winq debug) every part's flag and queue state once
                std::fprintf(stderr, "wq pick t%d sl%d stuck 3 s:", t, sl);
                int kk = 0;
                for (Glm5Model* mm = this; mm != nullptr; mm = mm->split_next_.get(), ++kk) {
                    GlmWq& xx = glm_wq(mm->fast_);
                    std::fprintf(stderr, " k%d swapped %d seq %u flag %u seen %u empty cs %d copy %d ps %d |", kk,
                                 (int) xx.swapped, xx.seq, xx.flag_h ? *(volatile unsigned*) xx.flag_h : 0u,
                                 xx.flag_h ? *(volatile unsigned*) (xx.flag_h + 4) : 0u, (int) mm->fast_->cs->ext_oneapi_empty(),
                                 (int) mm->fast_->copy->ext_oneapi_empty(), (int) mm->fast_->ps->ext_oneapi_empty());
                    std::fprintf(stderr, " route_error %08x |", mm->fast_->route_error_h ? (unsigned) *mm->fast_->route_error_h : 0u);
                }
                std::fprintf(stderr, "\n");
                std::fflush(stderr);
            }
        }
    }
"""
ENTER_OLD = r"""    W.pipe_t = t;
    F->bnd_tokens.fetch_add(1, std::memory_order_relaxed);
"""
ENTER_NEW = r"""    glm_wq_t_part(F, k);
    glm_wq_mark(F, sl, 1, F->cs);   // (debug) rows in
    if (glm_wq_say()) std::fprintf(stderr, "wq part k%d t%d layers\n", k, t);
""" + ENTER_OLD

LAY_OLD = r"""    const bool ok = m->fast_layers(p, prev != nullptr, err);
"""
LAY_NEW = LAY_OLD + r"""    glm_wq_mark(F, sl, 2, F->cs);   // (debug) layers
"""
SPINM_OLD = r"""        maya_kcopy(F->cs, m->state_, prev->fast_->win.hop_h + (size_t)sl * hcE,
"""
SPINM_NEW = r"""        glm_wq_mark(F, sl, 0, F->cs);   // (debug) past the hop wait
""" + SPINM_OLD
OUTM_OLD = r"""            xq->slot_seq[sl] = ++xq->seq;   // (read by the next part's thread after `done`)
"""
OUTM_NEW = r"""            glm_wq_mark(F, sl, 3, F->cs);   // (debug) rows out
            xq->seq = xq->slot_seq[sl];   // (handed out by win_pipe_push)
"""
SIGM_OLD = r"""            if (glm_wq_say()) std::fprintf(stderr, "wq send k%d t%d sl%d seq %u\n", k, t, sl, xq->seq);
"""
SIGM_NEW = r"""            glm_wq_mark(F, sl, 4, F->cs);   // (debug) signal
""" + SIGM_OLD
REP_OLD = r"""                    std::fprintf(stderr, " route_error %08x |", mm->fast_->route_error_h ? (unsigned) *mm->fast_->route_error_h : 0u);
"""
REP_NEW = REP_OLD + r"""                    std::fprintf(stderr, " marks t%d [wait %c in %c layers %c out %c sig %c] t%d [%c %c %c %c %c] |", t,
                                 glm_wq_mk(mm->fast_, sl, 0), glm_wq_mk(mm->fast_, sl, 1), glm_wq_mk(mm->fast_, sl, 2),
                                 glm_wq_mk(mm->fast_, sl, 3), glm_wq_mk(mm->fast_, sl, 4), t - 1,
                                 sl > 0 ? glm_wq_mk(mm->fast_, sl - 1, 0) : '?', sl > 0 ? glm_wq_mk(mm->fast_, sl - 1, 1) : '?',
                                 sl > 0 ? glm_wq_mk(mm->fast_, sl - 1, 2) : '?', sl > 0 ? glm_wq_mk(mm->fast_, sl - 1, 3) : '?',
                                 sl > 0 ? glm_wq_mk(mm->fast_, sl - 1, 4) : '?');
                    char wq_ls[80];
                    glm_wq_lay_str(mm->fast_, t, wq_ls);
                    std::fprintf(stderr, " layers t%d %s |", t, wq_ls);
                    {   // (STRATA_GLM_PROF) the first unfinished phase marker on this part's queue, and the two before it
                        FastState* PF = mm->fast_;
                        size_t first = PF->pn;
                        for (size_t i = 0; i < PF->pn; ++i)
                            if (PF->pev[i]->get_info<sycl::info::event::command_execution_status>() !=
                                sycl::info::event_command_status::complete) { first = i; break; }
                        std::fprintf(stderr, " prof %zu/%zu first-open %s after %s, %s |", first, PF->pn,
                                     first < PF->pn ? PF->pname[first] : "-", first > 0 ? PF->pname[first - 1] : "-",
                                     first > 1 ? PF->pname[first - 2] : "-");
                    }
"""
PUSH_OLD = r"""        m->fast_->win.pick_tok[W0.bank * kPipeMax + t] = token;   // (before token t is queued: its pick reads them)
"""
PUSH_NEW = PUSH_OLD + r"""        if (GlmWq* xq = glm_wq_live(m->fast_))   // (winq) this token's hop seq out of part m, before any part queues it
            xq->slot_seq[W0.bank * kPipeMax + t] = ++xq->seq_push;
"""
CREW_OLD = r"""                        while (before != nullptr && before->done.load(std::memory_order_acquire) <= t &&
"""
CREW_NEW = r"""                        // (winq) a device-spin hop in: no wait for the previous part's thread (WQ_FREE)
                        bool wq_free = false;
                        if (before != nullptr && glm_wq_on() && glm_wq_free_on() && !glm_wq_hostwait()) {
                            Glm5Model* pm = this;
                            for (int i = 0; i + 1 < k; ++i) pm = pm->split_next_.get();
                            Glm5Model* mk = pm->split_next_.get();
                            wq_free = glm_wq_live(pm->fast_) != nullptr && !(mk->split_next_ == nullptr && glm_wq_tail_host_t(t));
                        }
                        while (!wq_free && before != nullptr && before->done.load(std::memory_order_acquire) <= t &&
"""

patch("glm_window.dp.cpp", [INC, (RECV_OLD, RECV_NEW), (SEND_OLD, SEND_NEW), (PICK_OLD, PICK_NEW), (ENTER_OLD, ENTER_NEW),
                            (LAY_OLD, LAY_NEW), (SPINM_OLD, SPINM_NEW), (OUTM_OLD, OUTM_NEW), (SIGM_OLD, SIGM_NEW),
                            (REP_OLD, REP_NEW), (PUSH_OLD, PUSH_NEW), (CREW_OLD, CREW_NEW)])

SWAP = r'''    // (winq) STRATA_GLM_WIN_QCTX=1: the parts but the last on queues in their card's own context for this decode
    // (glm_winq.hpp).  Each swap waits the part's queues idle and re-records its events on the new queue, so no barrier
    // after it waits on an event of the other context.  Restored after the drain (wq_guard: declared before it)
    const auto wq_part = [&](Glm5Model* m, bool on) -> bool {
        FastState* PF = m->fast_;
        GlmWq& x = glm_wq(PF);
        if (on == x.swapped) return true;
        dpct::select_device(m->dev_);
        dpct::queue_ptr* qs[3] = {&PF->cs, &PF->copy, &PF->ps};
        for (auto* q : qs) (*q)->wait();
        if (on) {
            if (x.own[0] == nullptr) {
                const sycl::device dv = PF->cs->get_device();
                const sycl::context c = glm_wq_context(dv);
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < i; ++j)
                        if (*qs[j] == *qs[i]) x.own[i] = x.own[j];
                    if (x.own[i] == nullptr)
                        x.own[i] = new sycl::queue(c, dv, dpct::exception_handler,
                                                   sycl::property_list{sycl::property::queue::enable_profiling(),
                                                                       sycl::property::queue::in_order()});
                }
            }
            if (x.flag_h == nullptr) {
                // in the RECEIVER's context (the next part's: its own, or the shared one for the last part) - a
                // running kernel's invalidate fence did not see a write to a flag of another context (11-28 W3 hang)
                Glm5Model* nx = m->split_next_.get();
                const sycl::context rc = (nx == tail || glm_wq_env("STRATA_GLM_WQ_NOSWAP") != 0) ? nx->fast_->cs->get_context()
                                                    : glm_wq_context(nx->fast_->cs->get_device());
                x.flag_h = sycl::malloc_host<unsigned>(16, rc);
                if (x.flag_h == nullptr) return false;
                std::memset(x.flag_h, 0, 16 * sizeof(unsigned));
                x.seq = 0;
            }
            // the hop rows too, in this (the sender's) context: its kernels' writes to a shared-context buffer were
            // not all out when the flag was (11-28 W3-W7: the next part's layers hung on the rows)
            if (x.hop_own == nullptr) {
                const size_t n = (size_t) 2 * kPipeMax * g_.hc * g_.n_embd;
                x.hop_own = sycl::malloc_host<float>(n, glm_wq_context(PF->cs->get_device()));
                if (x.hop_own == nullptr) return false;
                std::memset(x.hop_own, 0, n * sizeof(float));
            }
            x.hop_shared = PF->win.hop_h;
            for (int i = 0; i < 3; ++i) x.shared[i] = *qs[i];
            if (glm_wq_env("STRATA_GLM_WQ_NOSWAP") == 0) {   // (debug control: =1 keeps the shared queues, flags only)
                PF->win.hop_h = x.hop_own;
                for (int i = 0; i < 3; ++i) *qs[i] = x.own[i];
            }
        } else {
            for (int i = 0; i < 3; ++i) *qs[i] = x.shared[i];
            PF->win.hop_h = x.hop_shared;
        }
        x.swapped = on;
        const auto rr = [&](dpct::event_ptr e) {
            if (e != nullptr) *e = PF->cs->ext_oneapi_submit_barrier();
        };
        for (dpct::event_ptr e : {PF->ev_hop, PF->ev_done, PF->ev_pred, PF->ev_pf, PF->ev_pf_prev, PF->ev_mtp,
                                  PF->ev_mtp_emb, PF->win.ev_hop, m->spec_ev_hop_[0], m->spec_ev_hop_[1]})
            rr(e);
        for (dpct::event_ptr e : PF->win.ev_tok) rr(e);
        for (dpct::event_ptr e : PF->win.ev_pick) rr(e);
        for (dpct::event_ptr e : PF->win.ev) rr(e);
        for (dpct::event_ptr e : PF->ev_free) rr(e);
        for (auto& dr : PF->draining) rr(dr.ev);
        for (auto& bm : PF->bg) rr(bm.ev);
        for (auto& e : m->spec_ev_) rr(e);
        m->spec_ev_live_ = false;
        PF->cs->wait();
        return true;
    };
    struct WqGuard {
        std::function<void()> f;
        ~WqGuard() { if (f) f(); }
    } wq_guard;
    const auto drain = [&] {
'''

ON = r'''    } drain_on_exit{drain};
    if (pipe && glm_wq_on() && !tail->head_split_ready()) {
        wq_guard.f = [&] {
            for (Glm5Model* m = this; m != tail; m = m->split_next_.get()) wq_part(m, false);
            dpct::select_device(dev_);
        };
        int nq = 0;
        for (Glm5Model* m = this; m != tail; m = m->split_next_.get(), ++nq)
            if (!wq_part(m, true)) {
                err = "glm winq: the per-card queues did not create";
                return false;
            }
        dpct::select_device(dev_);
        static bool wq_said = false;
        if (!wq_said) {
            wq_said = true;
            std::fprintf(stderr, "glm winq: %d of %d parts' queues swapped for the pipelined window\n", nq, nq + 1);
        }
    }
'''



FP_INC_OLD = '#include "maya_compat.hpp"\n'
FP_INC_NEW = FP_INC_OLD + '#include "glm_winq.hpp"   // (winq debug) per-layer markers\n'
FP_OLD = r"""        if (const int fe = glmfast::submit_every(); fe > 0 && (il - l0_) % fe == 0) glmfast::submit_queued(s);
"""
FP_NEW = FP_OLD + r"""        if (F->win.pipe_t >= 0) glm_wq_lay(F, F->win.pipe_t, il - l0_, s);   // (winq debug) STRATA_GLM_WQ_DEBUG
"""
patch("glm_fast_path.dp.cpp", [(FP_INC_OLD, FP_INC_NEW), (FP_OLD, FP_NEW)])

# (winq) the drafter's feature capture: plain row copies instead of dpct's 2D copy when STRATA_GLM_WIN_QCTX is on
# (11-28 W22: the pipelined window hung between hc_attn and kda_proj_mv of a captured layer - the capture's 2D copy
#  into the drafter's pinned staging is the only other command there).  STRATA_GLM_WQ_CAP2D=1: the 2D copy (A/B)
CAP_OLD = r"""            dpct::async_dpct_memcpy(
                cap_d_->stage_row(p, k), (size_t)cap_d_->stage_pitch(),
                scratch + (size_t)i * E, (size_t)E * sizeof(float),
                (size_t)E * sizeof(float), (size_t)len, dpct::device_to_host,
                *s);
"""
CAP_NEW = r"""            if (glm_wq_on() && glm_wq_env("STRATA_GLM_WQ_CAP2D") == 0) {
                for (int r = 0; r < len; ++r)
                    s->memcpy((char*) cap_d_->stage_row(p, k) + (size_t) r * cap_d_->stage_pitch(),
                              scratch + (size_t) (i + r) * E, (size_t) E * sizeof(float));
            } else
""" + CAP_OLD
patch("glm_dflash.dp.cpp", [
    ('#include "glm_fast_state.hpp"\n', '#include "glm_fast_state.hpp"\n#include "glm_winq.hpp"   // (winq) STRATA_GLM_WIN_QCTX\n'),
    ("    const auto drain = [&] {\n", SWAP),
    ("    } drain_on_exit{drain};\n", ON),
    (CAP_OLD, CAP_NEW),
])

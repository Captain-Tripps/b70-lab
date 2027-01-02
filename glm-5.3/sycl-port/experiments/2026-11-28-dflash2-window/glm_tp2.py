"""(tp) milestone 3: the batched DFlash verify window (STRATA_GLM_WIN_PIPE=0) on the TP pair of glm_tp.py - the window's
sliced GEMVs + swaps (glm_window.dp.cpp), the batched experts in two phases around the h swap (glm_fast.dp.cpp:
tp_set_win_phase), and the peer mirroring each window (setup, embedding, layers) and commit.
Usage: python glm_tp2.py <src/core dir> <src/kernels/cuda/glm_fast.dp.cpp>"""
import pathlib, sys
core = pathlib.Path(sys.argv[1])
kf = pathlib.Path(sys.argv[2])


def sub(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        raise SystemExit('anchor count %d (want %d): %r' % (c, n, a[:120]))
    return s.replace(a, b)


# ---------------------------------------------------------------- kernels: moe_win_experts in phases
s = kf.read_text(encoding='utf-8')
st = s.index('bool moe_win_experts(int gu_type, int d_type, const MoeWin &w,')
en = s.index('launch_check("moe_win_experts");', st)
body = s[st:en]
body = sub(body, '    if (par_group) {\n', '    if (g_tp_win_phase != 2) {   // (tp) phase 1: groups + gate/up only\n    if (par_group) {\n')
body = sub(body, '    const int G = w.T * w.k;', '    }\n    const int G = w.T * w.k;')
body = sub(body, '    switch (gu_type) {\n', '    if (g_tp_win_phase != 2) switch (gu_type) {\n')
body = sub(body, '    switch (d_type) {\n', '    if (g_tp_win_phase != 1) switch (d_type) {   // (tp) phase 2: down + combine only\n')
i = body.rindex('    {\n        auto exp_props')
body = body[:i] + '    if (g_tp_win_phase != 1) {\n' + body[i + len('    {\n'):]
s = s[:st] + '''// (tp) the pair's batched window: phase 1 = the groups and gate / up (n_ff / 2 rows), phase 2 = down (E / 2 rows) and
// the combine, the h halves swapped in between; 0 = all (the default)
static thread_local int g_tp_win_phase = 0;
void tp_set_win_phase(int p) { g_tp_win_phase = p; }
''' + body + s[en:]
kf.write_text(s, encoding='utf-8')
print('tp2 kernels patched')

# ---------------------------------------------------------------- the window
p = core / 'glm_window.dp.cpp'
s = p.read_text(encoding='utf-8')
s = sub(s, '#include "glm_fast_state.hpp"\n',
        '#include "glm_fast_state.hpp"\n#define GLM_TP_KERNELS\n#include "glm_tp.hpp"   // (tp)\n#include <thread>\n'
        'namespace strata::kernels::glmf { void tp_set_win_phase(int p); }\n')
MV = '[&](const gf::MvJob* c, int n) { return gf::mv(c, n, s); }'
NUL = '(const gf::MvJob*) nullptr, 0'


def tp_mv(s, anchor, ind, sliced, extra, name):
    return sub(s, anchor, '''%sif (GlmTp* TP = glm_tp_on(this)) {   // (tp)
%s    if (!glm_tp_mv(TP, %s, %s, s, %s)) { err = "glm tp: window %s"; return false; }
%s} else
''' % (ind, ind, sliced, extra, MV, name, ind) + anchor)


s = tp_mv(s, '            if (!gf::mv(j, 6, s)) { err = "glm window: kda projections"; return false; }\n', ' ' * 12,
          'j, 3', 'j + 3, 3', 'kda projections')
s = tp_mv(s, '            if (!gf::mv(&o, 1, s)) { err = "glm window: kda output"; return false; }\n', ' ' * 12,
          '&o, 1', NUL, 'kda output')
s = tp_mv(s, '            if (!gf::mv(j, 2, s)) { err = "glm window: dense ffn"; return false; }\n', ' ' * 12,
          'j, 2', NUL, 'dense ffn')
s = tp_mv(s, '            if (!gf::mv(&dn, 1, s)) { err = "glm window: dense ffn down"; return false; }\n', ' ' * 12,
          '&dn, 1', NUL, 'dense ffn down')
s = tp_mv(s, '    if (!gf::mv(&o, 1, s)) { err = "glm window: dsa output"; return false; }\n', ' ' * 4,
          '&o, 1', NUL, 'dsa output')
s = tp_mv(s, '        if (!gf::mv(j, 3, s)) { err = "glm window: router / shared expert"; return false; }\n', ' ' * 8,
          'j + 1, 2', 'j, 1', 'router / shared expert')
# the batched experts on the pair
a = '        const float* sh_out = nullptr;\n        if (Ly.sh_down.q != nullptr) {\n            gf::MvJob jd{'
s = sub(s, a, '''        if (GlmTp* TP = glm_tp_on(this)) {   // (tp) the batched experts by halves
            if (Ly.exl3 || lane) { err = "glm tp: window experts need native types and no CPU lane"; return false; }
            const int he = E / 2, hf = g.n_ff_exp / 2;
            const uint32_t hrow = (uint32_t) (hf / 32) * 36u;
            const float* tsh = nullptr;
            if (Ly.sh_down.q != nullptr) {   // this rank's rows, packed E / 2 a token (the combine's sh_out stride)
                gf::MvJob jd{Ly.sh_down.q, (const uint8_t*) W.sh_hq + (size_t) t0 * W.sh_hq_s, nullptr,
                             W.sh_out + (size_t) t0 * E, nullptr, 1.0f, Ly.sh_down.type, FFs, he};
                jd.ncol = T;
                jd.xq_cstride = (int64_t) W.sh_hq_s;
                jd.y_cstride = he;
                if (TP->wptr.find(jd.w) == TP->wptr.end() || !gf::mv(&jd, 1, s)) { err = "glm tp: window shared down"; return false; }
                tsh = W.sh_out + (size_t) t0 * E;
            }
            gf::MoeWin mw;
            mw.plan_ptr = W.mplan_ptr + 8 * t0;
            mw.plan_w = W.mplan_w + 8 * t0;
            mw.cpu_part = W.mcpu_part + (size_t) E * t0;
            mw.cpu_flag = W.mcpu_flag + t0;
            mw.xq = (const uint8_t*) W.xq + (size_t) t0 * W.xq_s;
            mw.xq_stride = W.xq_s;
            mw.hq = TP->hqh;
            mw.part = W.wpart;
            mw.sh_out = tsh;
            mw.out = W.ffn + (size_t) t0 * E + (size_t) TP->rank * he;
            mw.out_stride = (size_t) E;
            mw.grp_ptr = W.grp_ptr;
            mw.grp_start = W.grp_start;
            mw.grp_ent = W.grp_ent;
            mw.n_groups = W.n_groups;
            mw.T = T;
            mw.k = g.n_exp_used;
            mw.n_embd = E;
            mw.n_ff = hf;
            mw.limit = g.swiglu_exp;
            mw.down_off = Ly.down_off;
            gf::tp_set_win_phase(1);
            bool ok = gf::moe_win_experts(Ly.gu_type, Ly.d_type, mw, s);
            GlmTpSeg hs;
            hs.src = TP->hqh;
            hs.dst = (uint8_t*) W.whq;
            hs.half = hrow;
            hs.count = (uint32_t) (T * 8);
            hs.src_stride = hrow;
            hs.dst_stride = 2 * hrow;
            ok = ok && glm_tp_swap(TP, s, &hs, 1);
            mw.hq = W.whq;
            mw.n_ff = g.n_ff_exp;
            mw.n_embd = he;
            gf::tp_set_win_phase(2);
            ok = ok && gf::moe_win_experts(Ly.gu_type, Ly.d_type, mw, s);
            gf::tp_set_win_phase(0);
            GlmTpSeg fs;
            fs.src = (const uint8_t*) (W.ffn + (size_t) t0 * E + (size_t) TP->rank * he);
            fs.dst = (uint8_t*) (W.ffn + (size_t) t0 * E);
            fs.half = (uint32_t) he * 4;
            fs.count = (uint32_t) T;
            fs.src_stride = (uint32_t) E * 4;
            fs.dst_stride = (uint32_t) E * 4;
            ok = ok && glm_tp_swap(TP, s, &fs, 1);
            if (!ok) { err = "glm tp: the window's batched experts"; return false; }
            if (prof_b) W.mark("moe_experts", s);
            return true;
        }
''' + a)
s = sub(s, '    if (part != 0) {\n        err = "glm window: a staggered group on the token-by-token path";',
        '    if (glm_tp_on(this) != nullptr) {   // (tp)\n        err = "glm tp: the window\'s token-by-token experts";\n'
        '        return false;\n    }\n    if (part != 0) {\n        err = "glm window: a staggered group on the token-by-token path";')
# window(): the peer's setup, embedding and layers
s = sub(s, '    dpct::select_device(dev_);\n    hlap(WH.h_setup);\n', '''    dpct::select_device(dev_);
    Glm5Model* tpP = nullptr;   // (tp) the pair's peer mirrors every window of part 0
    if (GlmTp* T0 = glm_tp_on(this); T0 != nullptr && T0->rank == 0 && T0->peer != nullptr) {
        Glm5Model* m = (Glm5Model*) T0->peer;
        tpP = m;
        dpct::select_device(m->dev_);
        m->fast_->cs->wait();
        if (!m->win_alloc(kWinMax, err)) return false;
        if (!m->fast_boundary(err)) return false;
        if (T > 1 && !m->spec_kda_copy(false)) {
            err = "glm tp: the peer's recurrent-state backup did not allocate";
            return false;
        }
        m->fast_->win.p0 = p0;
        m->fast_->win.T = T;
        m->fast_->win.piped = false;
        m->fast_->win.per_token = false;
        auto& Wm = m->fast_->win;
        if (Wm.scr != nullptr) {
            m->fast_->cs->memset(Wm.scr, 0, 4 * sizeof(unsigned int));
            if (Wm.scr_h != nullptr) {
                Wm.scr_h[8] = 0xF0u | (0x0Fu << 8);
                Wm.scr_h[9] = 0x0Fu | (0xF0u << 8);
                m->fast_->cs->memcpy(Wm.scr + 8, Wm.scr_h + 8, 2 * sizeof(unsigned int));
            }
        }
        dpct::select_device(dev_);
    }
    hlap(WH.h_setup);
''')
s = sub(s, '    if (!fast_window_layers(p0, T, err)) return false;\n', '''    std::thread tp_th;   // (tp)
    bool tp_ok = true;
    std::string tp_err;
    if (tpP != nullptr) {
        if (fast_->win.per_token) { err = "glm tp: a token-by-token window"; return false; }
        std::memcpy(tpP->fast_->win.emb_h, fast_->win.emb_h, (size_t) T * E * sizeof(float));
        tp_th = std::thread([&, tpP] {
            dpct::select_device(tpP->dev_);
            FastState* PF = tpP->fast_;
            auto& PW = PF->win;
            PF->cs->memcpy(PW.emb, PW.emb_h, (size_t) T * E * sizeof(float));
            for (int t = 0; t < T; ++t)
                gf::embed_streams(PW.emb + (size_t) t * E, PW.R[0] + (size_t) t * hcE, E, PF->cs);
            tp_ok = tpP->fast_window_layers(p0, T, tp_err);
            PF->cs->wait();
        });
    }
    const bool tp_ok0 = fast_window_layers(p0, T, err);
    if (tp_th.joinable()) tp_th.join();
    if (!tp_ok0) return false;
    if (!tp_ok) { err = "glm tp peer: " + tp_err; return false; }
''')
# window_commit: the peer's replay and position too
a = '''        m->pos_ = p0 + n_keep;
        m->fast_->win.T = 0;
    }
'''
s = sub(s, a, a + '''    if (GlmTp* T0 = glm_tp_on(this); T0 != nullptr && T0->rank == 0 && T0->peer != nullptr) {   // (tp)
        Glm5Model* m = (Glm5Model*) T0->peer;
        if (n_keep < T) m->win_commit_part(n_keep);
        m->pos_ = p0 + n_keep;
        m->fast_->win.T = 0;
    }
''')
p.write_text(s, encoding='utf-8')
print('tp2 window patched')

"""(tp) GLM tensor-parallel pair, milestone 2 (test tree only): STRATA_GLM_TP_PEER=<device> splits part 0's layers by
output rows between part 0 (rank 0) and a peer model on <device> (rank 1) - the token path only (fast_token /
fast_layers / fast_dsa / fast_moe), the prompt read token by token (STRATA_GLM_NO_PREFILL=1), no MTP / DFlash yet.
Usage: python glm_tp.py <src/core dir> <glm_tp.hpp>"""
import pathlib, shutil, sys
core = pathlib.Path(sys.argv[1])
shutil.copyfile(sys.argv[2], core / 'glm_tp.hpp')


def sub(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        raise SystemExit('anchor count %d (want %d): %r' % (c, n, a[:120]))
    return s.replace(a, b)


# ---------------------------------------------------------------- glm_model.dp.cpp: slicing at load, the peer
p = core / 'glm_model.dp.cpp'
s = p.read_text(encoding='utf-8')
s = sub(s, '#include "glm_fast_state.hpp"\n', '#include "glm_fast_state.hpp"\n#include "glm_tp.hpp"   // (tp)\n')
# the arena: a sliced native tensor takes half its rows
s = sub(s, '        const uint64_t b = pack_row_vram(r.name, r.kind, t, fast_mode_, &how);\n',
        '''        uint64_t b = pack_row_vram(r.name, r.kind, t, fast_mode_, &how);
        if (glm_tp_on(this) != nullptr && glm_tp_sliced(r.name) && how.rfind(" q", 0) == 0)
            b = (b / 2 + 511u) & ~(uint64_t) 255u;   // (tp) half the rows
''')
# the native upload: rank r's rows only
a = '            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;\n'
s = sub(s, a, a + '''            // (tp) a sliced tensor: this rank's half of the rows (row-major blocks: one contiguous range)
            GlmTp* tpm = glm_tp_on(this);
            const bool tps = tpm != nullptr && glm_tp_sliced(r.name);
            const size_t tpb = tps ? nbytes / 2 : nbytes;
            if (tps) {
                if (ti->shape[1] % 2 != 0 || nbytes % (size_t) ti->shape[1] != 0) {
                    err = "glm tp: " + r.name + " does not halve by rows";
                    return false;
                }
                src += (size_t) tpm->rank * tpb;
                ++tpm->sliced;
                tpm->wptr.insert((const void*) ((uint8_t*) w_arena_ + at));
            }
''')
s = sub(s, '.memcpy((uint8_t *)w_arena_ + at, src, nbytes)', '.memcpy((uint8_t *)w_arena_ + at, src, tpb)')
s = sub(s, '            at += (nbytes + 255u) & ~(uint64_t) 255u;\n', '            at += (tpb + 255u) & ~(uint64_t) 255u;\n')
# the split: part 0 is rank 0 before the loads start ...
a = '        std::vector<std::unique_ptr<Glm5Model>> owned((size_t) n);\n'
s = sub(s, a, '''        // (tp) STRATA_GLM_TP_PEER=<device>: part 0 and a peer on <device> share part 0's layers by rows
        const char* tpv = maya_env("STRATA_GLM_TP_PEER");
        const int tp_dev = tpv != nullptr && tpv[0] != '\\0' ? std::atoi(tpv) : -1;
        if (tp_dev >= 0) {
            GlmTp& T0 = glm_tp_make(this);
            T0.rank = 0;
            T0.peer_dev = tp_dev;
        }
''' + a)
# ... and the peer loads after them (alone: its own turns), then the pair's exchange buffers
a = '        for (int i = n - 1; i >= 1; --i) parts[(size_t) i - 1]->split_next_ = std::move(owned[(size_t) i]);\n'
s = sub(s, a, a + '''        if (tp_dev >= 0) {
            Glm5Model* pr = new Glm5Model();   // (tp) the peer: lives as long as the process (test tree)
            {
                GlmTp& T1 = glm_tp_make(pr);
                T1.rank = 1;
                T1.peer = this;
            }
            pr->n_parts_ = n;
            pr->part_ = 0;
            pr->split_devs_ = devs;
            pr->defer_lane_ = true;
            pr->profile_path_ = profile_path_;
            std::string e1;
            if (!pr->load_pack(pack_dir, max_ctx, e1, tp_dev, 0, bounds[0])) {
                err = "glm tp peer: " + e1;
                split_next_.reset();
                return false;
            }
            pr->defer_lane_ = false;
            if (!pr->fast_setup_finish(err)) {
                split_next_.reset();
                return false;
            }
            GlmTp* T0 = glm_tp_on(this);
            GlmTp* T1 = glm_tp_on(pr);
            if (fast_ == nullptr || pr->fast_ == nullptr) {
                err = "glm tp: the pair needs the fast path on both ranks";
                return false;
            }
            T0->peer = pr;
            const size_t cap = (size_t) 1 << 20;
            sycl::queue* q0 = fast_->cs;
            uint8_t* hb = sycl::malloc_host<uint8_t>(4 * cap, q0->get_context());
            unsigned* fl = sycl::malloc_host<unsigned>(64, q0->get_context());
            uint8_t* h0 = sycl::malloc_device<uint8_t>((size_t) 256 << 10, *fast_->cs);
            uint8_t* h1 = sycl::malloc_device<uint8_t>((size_t) 256 << 10, *pr->fast_->cs);
            if (hb == nullptr || fl == nullptr || h0 == nullptr || h1 == nullptr) {
                err = "glm tp: the exchange buffers did not allocate";
                return false;
            }
            std::memset(hb, 0, 4 * cap);
            std::memset(fl, 0, 64 * sizeof(unsigned));
            for (GlmTp* T : {T0, T1}) {
                T->hbuf = hb;
                T->flags = fl;
                T->cap = cap;
                T->seq = 0;
            }
            T0->errw = fl + 48;
            T1->errw = fl + 49;
            T0->hqh = h0;
            T1->hqh = h1;
            std::fprintf(stderr, "glm tp: layers [0, %d) by rows on CUDA%d (rank 0, %d tensors halved) + CUDA%d (rank 1, %d "
                         "tensors halved); experts halved on both\\n", bounds[0], dev_, T0->sliced, tp_dev, T1->sliced);
        }
''')
p.write_text(s, encoding='utf-8')
print('tp glm_model patched')

# ---------------------------------------------------------------- glm_fast_path.dp.cpp
p = core / 'glm_fast_path.dp.cpp'
s = p.read_text(encoding='utf-8')
s = sub(s, '#include "glm_fast_state.hpp"\n',
        '#include "glm_fast_state.hpp"\n#define GLM_TP_KERNELS\n#include "glm_tp.hpp"   // (tp)\n#include <thread>\n')
# expert sizes: a rank keeps half of each part's rows
a = '''                Ly.gu_bytes = (size_t) nl.fmt.gu_row * (size_t) g.n_ff_exp;
                Ly.dn_bytes = (size_t) nl.fmt.d_row * (size_t) g.n_embd;
                Ly.down_off = 2 * Ly.gu_bytes;
                Ly.blob = 2 * Ly.gu_bytes + Ly.dn_bytes;
'''
s = sub(s, a, a + '''                if (GlmTp* T = glm_tp_on(this)) {   // (tp) half the gate / up rows (n_ff / 2) and the down rows (E / 2)
                    if (T->gu_full.size() <= (size_t) il) {
                        T->gu_full.resize((size_t) il + 1, 0);
                        T->dn_full.resize((size_t) il + 1, 0);
                    }
                    T->gu_full[(size_t) il] = Ly.gu_bytes;
                    T->dn_full[(size_t) il] = Ly.dn_bytes;
                    Ly.gu_bytes /= 2;
                    Ly.dn_bytes /= 2;
                    Ly.down_off = 2 * Ly.gu_bytes;
                    Ly.blob = 2 * Ly.gu_bytes + Ly.dn_bytes;
                }
''')
# the expert reads from the pack: a rank's half of each part
s = sub(s, '''            const uint64_t off = role == 0   ? nl.gate_off + (uint64_t) J.e * Ly.gu_bytes
                                 : role == 1 ? nl.up_off + (uint64_t) J.e * Ly.gu_bytes
                                             : nl.down_off + (uint64_t) J.e * Ly.dn_bytes;
''', '''            const uint64_t off = (role == 0 ? nl.gate_off : role == 1 ? nl.up_off : nl.down_off) +
                                 glm_tp_eoff(this, J.il, J.e, role, Ly.gu_bytes, Ly.dn_bytes);   // (tp)
''')
s = sub(s, '''    const uint64_t off = role == 0   ? nl.gate_off + (uint64_t) e * Ly.gu_bytes
                         : role == 1 ? nl.up_off + (uint64_t) e * Ly.gu_bytes
                                     : nl.down_off + (uint64_t) e * Ly.dn_bytes;
''', '''    const uint64_t off = (role == 0 ? nl.gate_off : role == 1 ? nl.up_off : nl.down_off) +
                         glm_tp_eoff(this, il, e, role, Ly.gu_bytes, Ly.dn_bytes);   // (tp)
''')
MV = '[&](const gf::MvJob* c, int n) { return gf::mv(c, n, s); }'
# KDA q / k / v sliced (+ the three small BF16 ones whole, the same launch)
a = '            if (!gf::mv(j, 6, s)) { err = "glm fast: kda projections"; return false; }\n'
s = sub(s, a, '''            if (GlmTp* T = glm_tp_on(this)) {   // (tp)
                if (!glm_tp_mv(T, j, 3, j + 3, 3, s, %s)) { err = "glm tp: kda projections"; return false; }
            } else
''' % MV + a)
a = '            if (!gf::mv(&o, 1, s)) { err = "glm fast: kda output"; return false; }\n'
s = sub(s, a, '''            if (GlmTp* T = glm_tp_on(this)) {   // (tp)
                if (!glm_tp_mv(T, &o, 1, (const gf::MvJob*) nullptr, 0, s, %s)) { err = "glm tp: kda output"; return false; }
            } else
''' % MV + a)
a = '    if (!gf::mv(&o, 1, s)) { err = "glm fast: dsa output"; return false; }\n'
s = sub(s, a, '''    if (GlmTp* T = glm_tp_on(this)) {   // (tp)
        if (!glm_tp_mv(T, &o, 1, (const gf::MvJob*) nullptr, 0, s, %s)) { err = "glm tp: dsa output"; return false; }
    } else
''' % MV + a)
a = '            if (!gf::mv(j, 2, s)) { err = "glm fast: dense ffn"; return false; }\n'
s = sub(s, a, '''            if (GlmTp* T = glm_tp_on(this)) {   // (tp)
                if (!glm_tp_mv(T, j, 2, (const gf::MvJob*) nullptr, 0, s, %s)) { err = "glm tp: dense ffn"; return false; }
            } else
''' % MV + a)
a = '            if (!gf::mv(&dn, 1, s)) { err = "glm fast: dense ffn down"; return false; }\n'
s = sub(s, a, '''            if (GlmTp* T = glm_tp_on(this)) {   // (tp)
                if (!glm_tp_mv(T, &dn, 1, (const gf::MvJob*) nullptr, 0, s, %s)) { err = "glm tp: dense ffn down"; return false; }
            } else
''' % MV + a)
# router whole, shared gate / up sliced (moe_route reads them whole: the swap first)
a = '    if (!gf::mv(j, nj, s)) { err = "glm fast: router / shared expert"; return false; }\n'
s = sub(s, a, '''    if (GlmTp* T = glm_tp_on(this)) {   // (tp)
        gf::MvJob rx[gf::kMaxMvJobs];
        int nx = 0;
        rx[nx++] = j[0];
        for (int i = 3; i < nj; ++i) rx[nx++] = j[i];
        if (!glm_tp_mv(T, j + 1, 2, rx, nx, s, %s)) { err = "glm tp: router / shared expert"; return false; }
    } else
''' % MV + a)
# the shared expert's down: this rank's half of the rows into its half of sh_out (moe_down adds it there)
a = '''        if (!gf::mv(&sd, 1, s)) { err = "glm fast: shared expert down"; return false; }
        if (F->prof_on) F->mark("sh_down_mv");
'''
s = sub(s, a, '''        if (GlmTp* T = glm_tp_on(this)) {   // (tp)
            if (!glm_tp_mv_half(T, sd, %s)) { err = "glm tp: shared expert down"; return false; }
        } else
''' % MV + a)
# routed experts: gate / up on n_ff / 2 rows into the rank's half h, the halves swapped into the whole h; down on
# E / 2 rows into the rank's half of the output, the halves swapped
a = '''    gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, g.n_embd, g.n_ff_exp, g.swiglu_exp, io.xq, F->hq, sh_sep ? nullptr : Ly.sh_down.q,
                    Ly.sh_down.type, F->sh_hq, FFs, F->sh_out, s);
    if (F->prof_on) F->mark("moe_gate_up"); MAYA_SYNC_MARK(F, "moe_gate_up");
    gf::moe_down(Ly.d_type, md, g.n_exp_used, g.n_embd, g.n_ff_exp, Ly.down_off, F->hq,
                 Ly.sh_down.q != nullptr ? F->sh_out : nullptr, io.ffn, s);
    if (F->prof_on) F->mark("moe_down"); MAYA_SYNC_MARK(F, "moe_down");
'''
s = sub(s, a, '''    if (GlmTp* T = glm_tp_on(this)) {   // (tp)
        if (!sh_sep || rows) { err = "glm tp: needs the separate shared down (MAYA_SH_SEP) and the token path"; return false; }
        const int hf = g.n_ff_exp / 2, he = g.n_embd / 2;
        const uint32_t hrow = (uint32_t) (hf / 32) * 36u;   // a half h row: n_ff / 64 q8_1 blocks
        gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, g.n_embd, hf, g.swiglu_exp, io.xq, T->hqh, nullptr,
                        Ly.sh_down.type, F->sh_hq, FFs, F->sh_out, s);
        GlmTpSeg hs;
        hs.src = T->hqh;
        hs.dst = (uint8_t*) F->hq;
        hs.half = hrow;
        hs.count = (uint32_t) g.n_exp_used;
        hs.src_stride = hrow;
        hs.dst_stride = 2 * hrow;
        if (!glm_tp_swap(T, s, &hs, 1)) { err = "glm tp: h swap"; return false; }
        gf::moe_down(Ly.d_type, md, g.n_exp_used, he, g.n_ff_exp, Ly.down_off, F->hq,
                     Ly.sh_down.q != nullptr ? F->sh_out + (size_t) T->rank * he : nullptr, io.ffn + (size_t) T->rank * he, s);
        GlmTpSeg fs;
        fs.src = (const uint8_t*) (io.ffn + (size_t) T->rank * he);
        fs.dst = (uint8_t*) io.ffn;
        fs.half = (uint32_t) he * 4;
        if (!glm_tp_swap(T, s, &fs, 1)) { err = "glm tp: ffn swap"; return false; }
    } else {
''' + a + '''    }
''')
# the token: the peer runs its embedding and the same layers from its own host thread, in lockstep on the devices
a = '    if (!fast_layers(p, false, err)) return false;\n    // each later part of a split'
s = sub(s, a, '''    GlmTp* tpT = glm_tp_on(this);   // (tp)
    if (tpT != nullptr && tpT->rank == 0 && tpT->peer != nullptr) {
        Glm5Model* P = (Glm5Model*) tpT->peer;
        tpT->th = std::thread([this, P, token, p, tpT] {
            dpct::select_device(P->dev_);
            std::string e;
            bool ok = P->fast_boundary(e);
            if (ok) {
                FastState* PF = P->fast_;
                P->pos_ = p + 1;
                const ggml_type_traits* pt = ggml_get_type_traits((ggml_type) P->pack_emb_type_);
                if (pt == nullptr || pt->to_float == nullptr || P->pack_emb_src_ == nullptr) {
                    e = "glm tp peer: no embedding dequantizer";
                    ok = false;
                } else {
                    pt->to_float(P->pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) P->pack_emb_type_, g_.n_embd),
                                 PF->emb_h, g_.n_embd);
                    PF->cs->memcpy(PF->emb, PF->emb_h, (size_t) g_.n_embd * sizeof(float));
                    gf::embed_streams(PF->emb, P->state_, g_.n_embd, PF->cs);
                    ok = P->fast_layers(p, false, e);
                }
                PF->cs->wait();
            }
            tpT->peer_ok = ok;
            tpT->peer_err = e;
        });
    }
    const bool tp_ok0 = fast_layers(p, false, err);
    if (tpT != nullptr && tpT->th.joinable()) {
        tpT->th.join();
        if (!tpT->peer_ok) {
            err = "glm tp peer: " + tpT->peer_err;
            return false;
        }
        const unsigned to = tpT->errw[0] + tpT->errw[1];
        if (to != tpT->said_timeouts) {
            std::fprintf(stderr, "glm tp: %u swap spin timeouts so far (the pair fell out of step)\\n", to);
            tpT->said_timeouts = to;
        }
    }
    if (!tp_ok0) return false;
    // each later part of a split''')
p.write_text(s, encoding='utf-8')
print('tp fast_path patched')

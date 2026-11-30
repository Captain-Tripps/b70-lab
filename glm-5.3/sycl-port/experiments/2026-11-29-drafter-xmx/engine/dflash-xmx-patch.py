# Wires src/core/glm_dflash_xmx.hpp into the DFlash2 drafter (STRATA_GLM_DFLASH_XMX=1; off: the engine as it was).
#   load:   the drafter's layer matrices and fc, when Q8_0, are repacked to the tile layout on the host before upload
#           (same bytes); every one of them must take it, or the load fails (nothing runs half-converted);
#   quantize: the activations those products read are written dense instead of q8_1 (same buffers, same strides);
#   mv:     jobs whose weights are tiles go to dflash_xmx::mv, the rest to glmf::mv as before.
# The head (Q6_K) and the selector keep q8_1 and glmf::mv.
# usage: python dflash-xmx-patch.py <tree>   (copies glm_dflash_xmx.hpp next to glm_dflash.dp.cpp)
import pathlib, shutil, sys

root = pathlib.Path(sys.argv[1]) / "src" / "core"
here = pathlib.Path(__file__).resolve().parent
shutil.copyfile(here / "glm_dflash_xmx.hpp", root / "glm_dflash_xmx.hpp")
f = root / "glm_dflash.dp.cpp"
raw = f.read_bytes()
crlf = b"\r\n" in raw   # keep the file's line endings
s = raw.decode("utf-8").replace("\r\n", "\n")
assert "dflash_xmx" not in s

def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:120])
    s = s.replace(old, new)

rep('#include "strata/kernels/iq_kernels.hpp"\n',
    '#include "strata/kernels/iq_kernels.hpp"\n#include "glm_dflash_xmx.hpp"   // STRATA_GLM_DFLASH_XMX\n')
rep('#include <thread>\n', '#include <thread>\n#include <unordered_set>\n')

# Impl: the switch and the set of tile-layout weights
rep('''    void* arena = nullptr;
    size_t arena_bytes = 0;
''', '''    void* arena = nullptr;
    size_t arena_bytes = 0;
    // STRATA_GLM_DFLASH_XMX=1: these weights (the layers' and fc, Q8_0) hold dflash_xmx's tile layout, and the
    // activations their products read are dense (dflash_xmx::quantize_dense)
    bool xmx = false;
    std::unordered_set<const void*> xw;
''')

# mv_cols and a dispatcher: tile-layout jobs to the matrix engine, the rest to glmf::mv
rep('''// mv over `cols` columns in pieces of kMaxMvCols
static bool mv_cols(gf::MvJob j, int cols, size_t xq_s, size_t xf_s, size_t y_s,
                    dpct::queue_ptr s) {''', '''// glmf::mv, except jobs whose weights are in `xw` (dflash_xmx's tile layout, dense activations): those go to the
// matrix engine in one launch.  No skip flag: drafts are enqueued from the drafter's own thread (and decode_dflash's),
// which never set one, so glmf::mv reads none for them either.
static bool dmv(const std::unordered_set<const void*>* xw, const gf::MvJob* jobs, int n, dpct::queue_ptr s) {
    if (xw == nullptr || xw->empty()) return gf::mv(jobs, n, s);
    gf::MvJob rest[gf::kMaxMvJobs];
    strata::dflash_xmx::Job xj[strata::dflash_xmx::kMaxJobs];
    int nr = 0, nx = 0;
    for (int i = 0; i < n; ++i) {
        const gf::MvJob& j = jobs[i];
        if (xw->count(j.w) != 0) {
            strata::dflash_xmx::Job& x = xj[nx++];
            x.w = (const uint8_t*) j.w;
            x.xq = (const uint8_t*) j.xq;
            x.y = j.y;
            x.bias = j.bias;
            x.alpha = j.alpha;
            x.n_in = j.n_in;
            x.n_out = j.n_out;
            x.ncol = j.ncol;
            x.xq_cs = j.ncol > 1 ? j.xq_cstride : (int64_t) j.n_in / 32 * 36;
            x.y_cs = j.ncol > 1 ? j.y_cstride : (int64_t) j.n_out;
        } else
            rest[nr++] = j;
    }
    if (nx > 0) strata::dflash_xmx::mv(xj, nx, nullptr, *s);
    return nr == 0 || gf::mv(rest, nr, s);
}

// q8_1 of ncol rows of K values, or dflash_xmx's dense layout (the same bytes) for tile-layout products
static void qz(bool dense, const float* x, void* xq, int ncol, int K, dpct::queue_ptr s) {
    if (dense)
        strata::dflash_xmx::quantize_dense(x, xq, ncol, K, *s);
    else
        gf::quantize_q8_1(x, xq, ncol * K, s);
}

// mv over `cols` columns in pieces of kMaxMvCols
static bool mv_cols(gf::MvJob j, int cols, size_t xq_s, size_t xf_s, size_t y_s,
                    dpct::queue_ptr s, const std::unordered_set<const void*>* xw = nullptr) {''')
rep('''        if (!gf::mv(&jj, 1, s)) return false;
    }
    return true;
}''', '''        if (!dmv(xw, &jj, 1, s)) return false;
    }
    return true;
}''')

# load: which tensors take the tile layout, the repack on upload, and the check after binding
rep('''    for (const auto& t : G.tensors()) {
        ts.push_back(&t);
        total += al(tbytes(t));
    }''', '''    for (const auto& t : G.tensors()) {
        ts.push_back(&t);
        total += al(tbytes(t));
    }
    // STRATA_GLM_DFLASH_XMX=1: the layers' matrices and fc (every product that reads them takes dense activations)
    m.xmx = [] {
        const char* v = getenv("STRATA_GLM_DFLASH_XMX");
        return v != nullptr && std::atoi(v) != 0;
    }();
    std::unordered_set<std::string> xnames;
    if (m.xmx) {
        xnames.insert("fc.weight");
        for (int il = 0; il < m.n_layer; ++il)
            for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_output", "attn_conv_proj", "ffn_conv_proj",
                                  "ffn_gate", "ffn_up", "ffn_down"})
                xnames.insert("blk." + std::to_string(il) + "." + n + ".weight");
    }''')
rep('''            if (!ck(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                        p, G.tensor_data(*t), b).wait()),
                    "weights upload", err)) return false;
            at[t->name] = {p, t};''', '''            const void* src = G.tensor_data(*t);
            std::vector<uint8_t> tiles;
            if (m.xmx && xnames.count(t->name) != 0 && (int) t->type == 8 && t->shape.size() == 2 &&
                strata::dflash_xmx::packable((int64_t) t->shape[0], (int64_t) t->shape[1])) {
                tiles.resize(b);
                strata::dflash_xmx::repack_q8_0((const uint8_t*) src, tiles.data(), (int) t->shape[0],
                                                (int) t->shape[1]);
                src = tiles.data();
                m.xw.insert(p);
            }
            if (!ck(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                        p, src, b).wait()),
                    "weights upload", err)) return false;
            at[t->name] = {p, t};''')
rep('''    // ---- the ring
    const size_t ring_b''', '''    if (m.xmx) {   // every product that will read dense activations must have taken the tile layout
        std::vector<std::pair<std::string, const Impl::Mat*>> need{{"fc.weight", &m.fc}};
        for (int il = 0; il < m.n_layer; ++il) {
            const auto& Ly = m.L[(size_t) il];
            const std::string P = "blk." + std::to_string(il) + ".";
            for (const auto& [n, w] : std::initializer_list<std::pair<const char*, const Impl::Mat*>>{
                     {"attn_q", &Ly.q}, {"attn_k", &Ly.k}, {"attn_v", &Ly.v}, {"attn_output", &Ly.o},
                     {"attn_conv_proj", &Ly.attn_conv}, {"ffn_conv_proj", &Ly.ffn_conv}, {"ffn_gate", &Ly.gate},
                     {"ffn_up", &Ly.up}, {"ffn_down", &Ly.down}})
                need.push_back({P + n + ".weight", w});
        }
        for (const auto& [n, w] : need)
            if (m.xw.count(w->w) == 0) {
                err = "glm dflash: STRATA_GLM_DFLASH_XMX=1 needs " + n + " in Q8_0 (n_in % 32, n_out % 16)";
                return false;
            }
    }
    // ---- the ring
    const size_t ring_b''')
rep('''                  (double) bytes() / 1048576.0, m.dev);
    return b;''', '''                  (double) bytes() / 1048576.0, m.dev);
    return std::string(b) + (m.xmx ? "; Q8_0 products on XMX (" + std::to_string(m.xw.size()) + " matrices)" : "");''')

# the injection: fc, then each layer's context K / V
rep('''        gf::quantize_q8_1(m.feat, m.fq, n * KE, s);
        if (!mv_cols({m.fc.w, m.fq, xf_for(m.fc.type, m.feat), m.g, nullptr, 1.0f, m.fc.type, KE, m.E}, n, m.q8(KE),
                     KE, m.E, s)) {''', '''        qz(m.xmx, m.feat, m.fq, n, KE, s);
        if (!mv_cols({m.fc.w, m.fq, xf_for(m.fc.type, m.feat), m.g, nullptr, 1.0f, m.fc.type, KE, m.E}, n, m.q8(KE),
                     KE, m.E, s, &m.xw)) {''')
rep('        gf::quantize_q8_1(m.gn, m.gq, n * m.E, s);\n', '        qz(m.xmx, m.gn, m.gq, n, m.E, s);\n')
rep('''            if (!mv_cols({Ly.k.w, m.gq, xf_for(Ly.k.type, m.gn), m.kc, nullptr, 1.0f, Ly.k.type, m.E, kvd}, n,
                         m.q8(m.E), m.E, kvd, s) ||
                !mv_cols({Ly.v.w, m.gq, xf_for(Ly.v.type, m.gn), m.vc, nullptr, 1.0f, Ly.v.type, m.E, kvd}, n,
                         m.q8(m.E), m.E, kvd, s)) {''', '''            if (!mv_cols({Ly.k.w, m.gq, xf_for(Ly.k.type, m.gn), m.kc, nullptr, 1.0f, Ly.k.type, m.E, kvd}, n,
                         m.q8(m.E), m.E, kvd, s, &m.xw) ||
                !mv_cols({Ly.v.w, m.gq, xf_for(Ly.v.type, m.gn), m.vc, nullptr, 1.0f, Ly.v.type, m.E, kvd}, n,
                         m.q8(m.E), m.E, kvd, s, &m.xw)) {''')

# the draft's layers
rep('''        gf::quantize_q8_1(m.x, m.xq, B * E, s);
        gf::MvJob jc = cols(job(Ly.attn_conv, m.xq, m.x, m.cbuf), B, m.q8(E), cd);
        if (!gf::mv(&jc, 1, s))''', '''        qz(m.xmx, m.x, m.xq, B, E, s);
        gf::MvJob jc = cols(job(Ly.attn_conv, m.xq, m.x, m.cbuf), B, m.q8(E), cd);
        if (!dmv(&m.xw, &jc, 1, s))''')
rep('''        gf::quantize_q8_1(m.xc, m.xq, B * E, s);
        gf::MvJob j3[3]''', '''        qz(m.xmx, m.xc, m.xq, B, E, s);
        gf::MvJob j3[3]''')
rep('        if (!gf::mv(j3, 3, s))', '        if (!dmv(&m.xw, j3, 3, s))')
rep('''        gf::quantize_q8_1(m.a, m.aq, B * qd, s);
        gf::MvJob jo = cols(job(Ly.o, m.aq, m.a, m.o), B, m.q8(qd), E);
        if (!gf::mv(&jo, 1, s))''', '''        qz(m.xmx, m.a, m.aq, B, qd, s);
        gf::MvJob jo = cols(job(Ly.o, m.aq, m.a, m.o), B, m.q8(qd), E);
        if (!dmv(&m.xw, &jo, 1, s))''')
rep('''        gf::quantize_q8_1(m.x, m.xq, B * E, s);
        gf::MvJob jf = cols(job(Ly.ffn_conv, m.xq, m.x, m.cbuf), B, m.q8(E), cd);
        if (!gf::mv(&jf, 1, s))''', '''        qz(m.xmx, m.x, m.xq, B, E, s);
        gf::MvJob jf = cols(job(Ly.ffn_conv, m.xq, m.x, m.cbuf), B, m.q8(E), cd);
        if (!dmv(&m.xw, &jf, 1, s))''')
rep('''        gf::quantize_q8_1(m.xc, m.xq, B * E, s);
        gf::MvJob j2[2]''', '''        qz(m.xmx, m.xc, m.xq, B, E, s);
        gf::MvJob j2[2]''')
rep('        if (!gf::mv(j2, 2, s))', '        if (!dmv(&m.xw, j2, 2, s))')
rep('''        gf::quantize_q8_1(m.act, m.actq, B * m.n_ff, s);
        gf::MvJob jd = cols(job(Ly.down, m.actq, m.act, m.o), B, m.q8(m.n_ff), E);
        if (!gf::mv(&jd, 1, s))''', '''        qz(m.xmx, m.act, m.actq, B, m.n_ff, s);
        gf::MvJob jd = cols(job(Ly.down, m.actq, m.act, m.o), B, m.q8(m.n_ff), E);
        if (!dmv(&m.xw, &jd, 1, s))''')

f.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))
print("patched", f)

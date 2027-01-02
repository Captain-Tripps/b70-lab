"""In-engine GEMV microbench (test tree only): STRATA_GLM_MVBENCH=1 times the decode path's KDA projection mv() on
the real loaded weights, once per part (first KDA layer it runs): all 6 jobs, the 3 Q6_K jobs, the 3 BF16 jobs,
200 back-to-back launches each (host clock around a queue wait). Usage: python glm_mvb.py <src/core dir>"""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'glm_fast_path.dp.cpp'
s = p.read_text(encoding='utf-8')
a = '            if (!gf::mv(j, 6, s)) { err = "glm fast: kda projections"; return false; }\n'
if s.count(a) != 1: raise SystemExit('anchor count %d' % s.count(a))
B = chr(92)
s = s.replace(a, '''            {   // (mvb) in-engine GEMV microbench
                static const bool mvb = maya_env("STRATA_GLM_MVBENCH") != nullptr;
                static std::atomic<int> mvb_done{0};
                const int bit = 1 << (dev_ & 15);
                if (mvb && !(mvb_done.fetch_or(bit) & bit)) {
                    const auto tm = [&](const gf::MvJob* jj, int nn) {
                        for (int r = 0; r < 20; ++r) gf::mv(jj, nn, s);
                        s->wait();
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 200; ++r) gf::mv(jj, nn, s);
                        s->wait();
                        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
                    };
                    const double t6 = tm(j, 6), t3 = tm(j, 3), tb = tm(j + 3, 3), tq = tm(j, 1);
                    std::fprintf(stderr, "glm mvb: dev %d layer %d types %d/%d/%d: all6 %.1f us, q6 x3 %.1f us, bf16 x3 %.1f us, q alone %.1f us (q ptr mod 64 = %d) usm w/xq/x/y %d/%d/%d/%dBSn",
                                 dev_, il, (int) j[0].type, (int) j[1].type, (int) j[2].type, t6, t3, tb, tq,
                                 (int) (((uintptr_t) j[0].w) & 63),
                                 (int) sycl::get_pointer_type(j[0].w, s->get_context()), (int) sycl::get_pointer_type(j[0].xq, s->get_context()),
                                 (int) sycl::get_pointer_type(j[0].xf, s->get_context()), (int) sycl::get_pointer_type(j[0].y, s->get_context()));
                    // (tp) quarter slices: rows / 4 (column-parallel) and inputs / 4 (row-parallel; garbage sums,
                    // the same bytes), at 1 and 4 columns (y stride = the slice: fits the full buffer)
                    gf::MvJob qr[6], qk[6], q4[6];
                    for (int i = 0; i < 6; ++i) {
                        qr[i] = j[i]; qr[i].n_out = j[i].n_out / 4;
                        qk[i] = j[i]; qk[i].n_in = j[i].n_in / 4;
                        q4[i] = qr[i]; q4[i].ncol = 4; q4[i].xq_cstride = 0; q4[i].xf_cstride = 0; q4[i].y_cstride = qr[i].n_out;
                    }
                    gf::MvJob f4[3];
                    for (int i = 0; i < 3; ++i) { f4[i] = qr[i]; f4[i].n_out = j[i].n_out / 4; }
                    const double r6 = tm(qr, 6), r3 = tm(qr, 3), rq = tm(qr, 1), k3 = tm(qk, 3), kq = tm(qk, 1);
                    const double c6 = tm(q4, 6), c3 = tm(q4, 3), cq = tm(q4, 1);
                    std::fprintf(stderr, "glm mvb tp: dev %d rows/4: all6 %.1f q6x3 %.1f q %.1f | in/4: q6x3 %.1f q %.1f | rows/4 x4 cols: all6 %.1f q6x3 %.1f q %.1f us (n_in %d n_out %d)BSn",
                                 dev_, r6, r3, rq, k3, kq, c6, c3, cq, j[0].n_in, j[0].n_out);
                    (void) f4;
                    // (tp exact) q/k/v: the full GEMV vs its row halves / quarters at the weight offset, 1 and 4
                    // columns - must be byte-identical for a bit-exact row-slice TP
                    for (int i = 0; i < 3; ++i) {
                        const int N = j[i].n_out;
                        const size_t rb = ggml_row_size((ggml_type) j[i].type, j[i].n_in);
                        float* yf = sycl::malloc_device<float>((size_t) N * 4, *s);
                        float* yh = sycl::malloc_device<float>((size_t) N * 4, *s);
                        int bad[2][2] = {{0, 0}, {0, 0}};
                        for (int nc = 1; nc <= 4; nc += 3)
                            for (int parts = 2; parts <= 4; parts += 2) {
                                gf::MvJob jf = j[i];
                                jf.y = yf; jf.ncol = nc; jf.xq_cstride = 0; jf.xf_cstride = 0; jf.y_cstride = N;
                                gf::mv(&jf, 1, s);
                                for (int r = 0; r < parts; ++r) {
                                    gf::MvJob jh = jf;
                                    jh.w = (const uint8_t*) j[i].w + (size_t) r * (N / parts) * rb;
                                    jh.n_out = N / parts;
                                    jh.y = yh + (size_t) r * (N / parts);
                                    gf::mv(&jh, 1, s);
                                }
                                std::vector<float> a((size_t) N * nc), b((size_t) N * nc);
                                s->memcpy(a.data(), yf, a.size() * 4).wait();
                                s->memcpy(b.data(), yh, b.size() * 4).wait();
                                int nb = 0;
                                for (size_t e = 0; e < a.size(); ++e) nb += std::memcmp(&a[e], &b[e], 4) != 0;
                                bad[nc == 4][parts == 4] = nb;
                            }
                        std::fprintf(stderr, "glm mvb tpx: dev %d job %d type %d rows %d: mismatches halves %d/%d (1/4 col), quarters %d/%dBSn",
                                     dev_, i, (int) j[i].type, N, bad[0][0], bad[1][0], bad[0][1], bad[1][1]);
                        sycl::free(yf, *s);
                        sycl::free(yh, *s);
                    }
                }
            }
'''.replace('BSn', B + 'n') + a)
if '#include <atomic>' not in s: s = '#include <atomic>\n#include <chrono>\n' + s
p.write_text(s, encoding='utf-8')
print('mvb patched')

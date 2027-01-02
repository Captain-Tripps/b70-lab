"""TP probe microbench part 2 (test tree only, STRATA_GLM_MVBENCH=1): once per device, in the token path,
times the MoE gate_up / down launches at the full expert width and at n_ff / 4 (a tensor-parallel slice: the same
kernels, a quarter of each expert's rows / inputs - sums are garbage, the bytes right), and the hyper-connection
gf::hc launch alone. Repeating hc rewrites its own post/comb rows: the run's output is not usable (bench only).
Usage: python glm_mvb2.py <src/core dir>"""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / 'glm_fast_path.dp.cpp'
s = p.read_text(encoding='utf-8')
B = chr(92)
TM = '''                    const auto tmf = [&](auto&& f) {
                        for (int r = 0; r < 20; ++r) f();
                        s->wait();
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 200; ++r) f();
                        s->wait();
                        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
                    };
'''
a = '    gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, g.n_embd, g.n_ff_exp, g.swiglu_exp, io.xq, F->hq, sh_sep ? nullptr : Ly.sh_down.q,\n'
if s.count(a) != 1: raise SystemExit('moe anchor count %d' % s.count(a))
s = s.replace(a, '''    {   // (mvb2) TP probe: the routed experts at full width and n_ff / 4
        static const bool mvb = maya_env("STRATA_GLM_MVBENCH") != nullptr;
        static std::atomic<int> mvb_done{0};
        const int bit = 1 << (dev_ & 15);
        if (mvb && !(mvb_done.fetch_or(bit) & bit)) {
''' + TM + '''            const int ff = g.n_ff_exp, f4 = g.n_ff_exp / 4;
            const double gu = tmf([&] { gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, g.n_embd, ff, g.swiglu_exp, io.xq, F->hq, nullptr, Ly.sh_down.type, F->sh_hq, FFs, F->sh_out, s); });
            const double gu4 = tmf([&] { gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, g.n_embd, f4, g.swiglu_exp, io.xq, F->hq, nullptr, Ly.sh_down.type, F->sh_hq, FFs, F->sh_out, s); });
            const double dn = tmf([&] { gf::moe_down(Ly.d_type, md, g.n_exp_used, g.n_embd, ff, Ly.down_off, F->hq, nullptr, io.ffn, s); });
            const double dn4 = tmf([&] { gf::moe_down(Ly.d_type, md, g.n_exp_used, g.n_embd, f4, Ly.down_off, F->hq, nullptr, io.ffn, s); });
            std::fprintf(stderr, "glm mvb moe: dev %d layer %d types %d/%d n_ff %d k %d: gate_up %.1f us, /4 %.1f | down %.1f us, /4 %.1fBSn",
                         dev_, il, (int) Ly.gu_type, (int) Ly.d_type, ff, g.n_exp_used, gu, gu4, dn, dn4);
        }
    }
'''.replace('BSn', B + 'n') + a)
h = '        gf::hc(h, s);\n        if (F->prof_on) F->mark("hc_attn");'
if s.count(h) != 1: raise SystemExit('hc anchor count %d' % s.count(h))
s = s.replace(h, '''        {   // (mvb2) the hyper-connection launch alone
            static const bool mvb = maya_env("STRATA_GLM_MVBENCH") != nullptr;
            static std::atomic<int> mvb_done{0};
            const int bit = 1 << (dev_ & 15);
            if (mvb && il == l0_ + 1 && !(mvb_done.fetch_or(bit) & bit)) {
''' + TM.replace('                    ', '                ') + '''                const double th = tmf([&] { gf::hc(h, s); });
                std::fprintf(stderr, "glm mvb hc: dev %d layer %d: hc %.1f usBSn", dev_, il, th);
            }
        }
'''.replace('BSn', B + 'n') + h)
p.write_text(s, encoding='utf-8')
print('mvb2 patched')

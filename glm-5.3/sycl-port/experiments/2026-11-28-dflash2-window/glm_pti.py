"""Opt-in PTI device timeline for GLM DFlash rounds (test tree only). STRATA_GLM_PTI=<csv> traces pipelined rounds
STRATA_GLM_PTI_FROM (default 24) .. +STRATA_GLM_PTI_N (default 8); round marks (system_clock ns = PTI time base)
go to <csv>.rounds.csv. Unset = no PTI load. Usage: python glm_pti.py <src/core dir>"""
import pathlib, shutil, sys
core = pathlib.Path(sys.argv[1])
ds4 = pathlib.Path(r'D:\maya-sycl\ds4-pti\src\ds4')
shutil.copy(ds4 / 'pti_tl.hpp', core / 'pti_tl.hpp')
shutil.copytree(ds4 / 'pti', core / 'pti', dirs_exist_ok=True)
p = core / 'glm_dflash.dp.cpp'
s = p.read_text(encoding='utf-8')
def rep(a, b):
    global s
    if s.count(a) != 1:
        raise SystemExit('anchor count %d: %r' % (s.count(a), a[:80]))
    s = s.replace(a, b)
rep('#include "glm_winq.hpp"   // (winq) STRATA_GLM_WIN_QCTX\n',
    '#include "glm_winq.hpp"   // (winq) STRATA_GLM_WIN_QCTX\n#include "pti_tl.hpp"   // (gpti) STRATA_GLM_PTI\n'
    'namespace { struct GlmPtiBoot { GlmPtiBoot() { if (std::getenv("STRATA_GLM_PTI")) pti_tl::load(); } } glm_pti_boot_; }\n')
rep('        y = y2;\n        if (pipe) {\n',
    '        y = y2;\n'
    '            {   // (gpti) round marks + PTI window (both window modes)\n'
    '                static const char* po = std::getenv("STRATA_GLM_PTI");\n'
    '                static const int pf = std::getenv("STRATA_GLM_PTI_FROM") ? std::atoi(std::getenv("STRATA_GLM_PTI_FROM")) : 24;\n'
    '                static const int pn = std::getenv("STRATA_GLM_PTI_N") ? std::atoi(std::getenv("STRATA_GLM_PTI_N")) : 8;\n'
    '                static int pr = 0;\n'
    '                static FILE* pm = nullptr;\n'
    '                if (po) {\n'
    '                    const long long ns = (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(\n'
    '                        std::chrono::system_clock::now().time_since_epoch()).count();\n'
    '                    if (pr == pf) { pti_tl::start(); pm = std::fopen((std::string(po) + ".rounds.csv").c_str(), "w"); }\n'
    '                    if (pm && pr >= pf && pr <= pf + pn) std::fprintf(pm, "%d,%lld,%d\\n", pr, ns, (int) keep);\n'
    '                    if (pr == pf + pn) {\n'
    '                        if (pm) { std::fclose(pm); pm = nullptr; }\n'
    '                        const size_t rows = pti_tl::stop(po);\n'
    '                        std::fprintf(stderr, "gpti: rounds %d..%d: %zu records -> %s\\n", pf, pf + pn - 1, rows, po);\n'
    '                    }\n'
    '                    ++pr;\n'
    '                }\n'
    '            }\n'
    '        if (pipe) {\n')
p.write_text(s, encoding='utf-8')
print('gpti patched')

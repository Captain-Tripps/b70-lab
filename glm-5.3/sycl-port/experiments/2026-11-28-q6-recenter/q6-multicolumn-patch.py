"""Stage an independent packed-recenter arm for only the Q6_K multicolumn launch."""

import shutil
import sys
from pathlib import Path


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Unexpected kernel source around {before[:100]!r}")
    return text.replace(before, after, 1)


def update_region(text, start, stop, edit):
    begin = text.index(start)
    end = text.index(stop, begin)
    return text[:begin] + edit(text[begin:end]) + text[end:]


def packed_loader(text):
    text = once(text, "    __dpct_inline__ void load(",
                "    template <bool PACKED_RECENTER = false>\n    __dpct_inline__ void load(")
    return once(text, """            vi[i] = dpct::vectorized_binary<sycl::char4>(vil | vih, 0x20202020,
                                                         dpct::sub_sat());""", """            if constexpr (PACKED_RECENTER) {
                const uint32_t q = static_cast<uint32_t>(vil | vih);
                vi[i] = static_cast<int>((q + 0x60606060u) ^ 0x80808080u);
            } else {
                vi[i] = dpct::vectorized_binary<sycl::char4>(vil | vih, 0x20202020, dpct::sub_sat());
            }""")


def packed_kernel(text):
    text = once(text, "int R = mvc_rows(T, NC)>", "int R = mvc_rows(T, NC), bool PACKED_RECENTER = false>")
    return once(text, "        for (int r = 0; r < R; ++r) dw[r].load(w[r], kbx, iqs);", """        for (int r = 0; r < R; ++r) {
            if constexpr (T == 14 && PACKED_RECENTER) dw[r].template load<true>(w[r], kbx, iqs);
            else dw[r].load(w[r], kbx, iqs);
        }""")


def packed_launch(text):
    text = once(text, "template <int T>", "template <int T, bool PACKED_RECENTER = false>")
    for cols in (2, 4, 8, 16):
        text = once(text, f"mvc_kernel_t<T, {cols}>(b)",
                    f"mvc_kernel_t<T, {cols}, mvc_rows(T, {cols}), PACKED_RECENTER>(b)")
    return text


def main():
    source, target = map(Path, sys.argv[1:3])
    relative = Path("src/kernels/cuda/glm_fast.dp.cpp")
    text = (source / relative).read_text(encoding="utf-8")
    text = update_region(text, "template<> struct DecW<14>", "    __dpct_inline__ static X load_x(", packed_loader)
    text = update_region(text, "template <int T, int NC, int R = mvc_rows(T, NC)>",
                         "template <int T>\nvoid mvc_launch(", packed_kernel)
    begin = text.index("template <int T>\nvoid mvc_launch(")
    end = text.index("\n}", begin) + len("\n}")
    text = text[:begin] + packed_launch(text[begin:end]) + text[end:]
    text = once(text, """            else if (T == 14)
                mvc_launch<14>(b, acc, nc, s);
            else {""", """            else if (T == 14) {
                static const bool packed_mvc = [] {
                    const char* v = maya_env("STRATA_GLM_Q6_PACKED_MVC");
                    const bool enabled = v != nullptr && std::atoi(v) == 1;
                    if (enabled) std::fprintf(stderr, "glm Q6: packed multicolumn launch active\\n");
                    return enabled;
                }();
                if (packed_mvc) mvc_launch<14, true>(b, acc, nc, s);
                else mvc_launch<14>(b, acc, nc, s);
            } else {""")
    target.mkdir()
    for directory in ("src", "include", "third_party", "compile"):
        shutil.copytree(source / directory, target / directory)
    (target / relative).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

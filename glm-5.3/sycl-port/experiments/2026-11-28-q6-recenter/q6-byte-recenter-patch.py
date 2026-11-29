"""Stage an opt-in packed recenter for the aligned Q6_K SYCL kernel."""

import shutil
import sys
from pathlib import Path


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"Expected one source match for {before[:100]!r}")
    return text.replace(before, after, 1)


source, target = map(Path, sys.argv[1:3])
relative_path = Path("src/kernels/cuda/glm_fast.dp.cpp")
text = (source / relative_path).read_text(encoding="utf-8")
kernel_start = "template <int R>\n__dpct_inline__ void mv_q6_al_kernel("
begin = text.index(kernel_start)
end = text.index("\n#endif", begin)
kernel = replace_once(
    text[begin:end], kernel_start,
    kernel_start.replace("int R", "int R, bool PACKED_RECENTER = false"),
)
kernel = replace_once(
    kernel,
    "                const int vi = dpct::vectorized_binary<sycl::char4>(vil | vih, 0x20202020, dpct::sub_sat());",
    """                int vi;
                if constexpr (PACKED_RECENTER) {
                    // Each byte is at most 63, so adding 96 cannot carry to its neighbor.
                    const uint32_t q = static_cast<uint32_t>(vil | vih);
                    vi = static_cast<int>((q + 0x60606060u) ^ 0x80808080u);
                } else {
                    vi = dpct::vectorized_binary<sycl::char4>(vil | vih, 0x20202020, dpct::sub_sat());
                }""",
)
text = text[:begin] + kernel + text[end:]

dispatch = """                if (al == 2)
                    s->parallel_for(
                        sycl::nd_range<3>(sycl::range(1, 1, acc) * sycl::range(1, 1, 256), sycl::range(1, 1, 256)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] { mv_q6_al_kernel<2>(b); });
                else
                    s->parallel_for(
                        sycl::nd_range<3>(sycl::range(1, 1, acc) * sycl::range(1, 1, 256), sycl::range(1, 1, 256)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] { mv_q6_al_kernel<4>(b); });
                continue;
"""
packed_dispatch = dispatch.replace("<2>(b)", "<2, true>(b)").replace("<4>(b)", "<4, true>(b)")
packed_dispatch = "".join("    " + line for line in packed_dispatch.splitlines(keepends=True))
text = replace_once(
    text, dispatch,
    """                static const bool packed_recenter = [] {
                    const char* v = maya_env("STRATA_GLM_Q6_PACKED_CENTER");
                    const bool enabled = v != nullptr && std::atoi(v) == 1;
                    if (enabled) std::fprintf(stderr, "glm Q6: packed recenter launch active\\n");
                    return enabled;
                }();
                if (packed_recenter) {
""" + packed_dispatch + "                }\n" + dispatch,
)

target.mkdir()
for directory in ("src", "include", "third_party", "compile"):
    shutil.copytree(source / directory, target / directory)
(target / relative_path).write_text(text, encoding="utf-8")

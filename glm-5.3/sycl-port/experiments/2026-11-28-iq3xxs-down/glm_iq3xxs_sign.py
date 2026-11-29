"""IQ3_XXS sign expansion as integer bit tricks in the decode experts' dot (dw<18>), the form fixups16 gave IQ2_S / IQ3_S.

dw<18> (routed experts' down projection on layers 13-44 of Maya-M) still had SYCLomatic's byte-vector compare +
subtract (`dpct::vectorized_binary<sycl::uchar4>` with `std::not_equal_to` / `std::minus`). Replaced by: 4 sign bits ->
0xFF bytes with one multiply, then a per-byte negate (g ^ m) + (m & 0x01010101). Exact: every iq3xxs_grid byte is
nonzero (4..62), so the +1 never carries into the next byte; check_iq3xxs_sign.py proves it over all 131,072 cases.
`-DSTRATA_IQ3XXS_OLDSIGN` builds the old form.

Usage: python glm_iq3xxs_sign.py <tree>   (patches src/kernels/cuda/glm_fast.dp.cpp in place; idempotent)
"""

import sys
from pathlib import Path

path = Path(sys.argv[1]) / "src" / "kernels" / "cuda" / "glm_fast.dp.cpp"
with open(path, encoding="utf-8", newline="") as f:   # keep the file's own line endings (also on Windows)
    s = f.read()
if "(iq3xxs-sign)" in s:
    print("already patched", path)
    sys.exit(0)
i = s.index("__dpct_inline__ float dw<18>(")
j = s.index("__dpct_inline__ float dw<23>(", i)
seg = s[i:j]
old = """        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        sumi = strata::dp4a((int)dpct::vectorized_binary<sycl::uchar4>(
                              grid_pos.x() ^ signs0, signs0, std::minus<>()),
                          x.u[l0 + 0], sumi);
        sumi = strata::dp4a((int)dpct::vectorized_binary<sycl::uchar4>(
                              grid_pos.y() ^ signs1, signs1, std::minus<>()),
                          x.u[l0 + 1], sumi);
"""
new = """#if !defined(STRATA_IQ3XXS_OLDSIGN)
        // (iq3xxs-sign) the IQ2_S fixups16 form: 4 sign bits -> 0xFF bytes with one multiply, then a per-byte negate of
        // the grid bytes (positive, nonzero: never carries across bytes) - not the byte-vector compare + subtract
        const uint32_t sgm_ = unpack_ksigns(aux32 >> (7 * l0 / 2)) & 0xFFu;
        const uint32_t sm0_ = (((sgm_ & 0x0Fu) * 0x00204081u) & 0x01010101u) * 0xFFu;
        const uint32_t sm1_ = ((((sgm_ >> 4) & 0x0Fu) * 0x00204081u) & 0x01010101u) * 0xFFu;
        sumi = strata::dp4a((int) (((uint32_t) grid_pos.x() ^ sm0_) + (sm0_ & 0x01010101u)), x.u[l0 + 0], sumi);
        sumi = strata::dp4a((int) (((uint32_t) grid_pos.y() ^ sm1_) + (sm1_ & 0x01010101u)), x.u[l0 + 1], sumi);
#else
""" + old + """#endif
"""
if "\r\n" in seg:
    old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
if seg.count(old) != 1:
    raise RuntimeError("dw<18> sign block not found exactly once")
s = s[:i] + seg.replace(old, new, 1) + s[j:]
with open(path, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("iq3xxs-sign patched", path)

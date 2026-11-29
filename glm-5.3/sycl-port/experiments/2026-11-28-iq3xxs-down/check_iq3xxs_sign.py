"""Exhaustive check: the old (dpct byte-vector) and new (multiply-mask) IQ3_XXS sign decode give the same 32-bit words.

Usage: python check_iq3xxs_sign.py <path to third_party/ggml/ggml-common.h>
Run on Zeus 2026-11-28 against the K tree's copy: "cases 131072 mismatches 0", grid bytes {4,12,20,28,36,44,52,62}.
"""
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()
i = src.index("GGML_TABLE_BEGIN(uint32_t, iq3xxs_grid, 256)")
j = src.index("GGML_TABLE_END", i)
grid = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", src[i:j])]
assert len(grid) == 256, len(grid)
gb = {(g >> (8 * k)) & 0xFF for g in grid for k in range(4)}
print("grid bytes", sorted(gb), "zero present:", 0 in gb)
M = 0xFFFFFFFF


def old(g, signs, mask):   # vectorized_binary<uchar4>(signs & mask, 0, !=) then (g ^ m) - m per byte
    m = 0
    for k in range(4):
        if (signs & mask) >> (8 * k) & 0xFF:
            m |= 0xFF << (8 * k)
    x, r = g ^ m, 0
    for k in range(4):
        r |= ((((x >> (8 * k)) & 0xFF) - ((m >> (8 * k)) & 0xFF)) & 0xFF) << (8 * k)
    return r


def new(g, nib):           # the patched form
    sm = ((((nib & 0xF) * 0x00204081) & 0x01010101) * 0xFF) & M
    return ((g ^ sm) + (sm & 0x01010101)) & M


def unpack(v):             # unpack_ksigns(uint8_t v) in glm_fast.dp.cpp
    v &= 0xFF
    p = bin(v).count("1") & 1
    return ((v ^ (p << 7)) * 0x01010101) & M


bad = n = 0
for v in range(256):
    signs = unpack(v)
    s8 = signs & 0xFF
    for g in grid:
        n += 2
        bad += old(g, signs, 0x08040201) != new(g, s8)
        bad += old(g, signs, 0x80402010) != new(g, s8 >> 4)
print("cases", n, "mismatches", bad)
sys.exit(1 if bad else 0)

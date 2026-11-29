# IQ2_S gate/up, one row a lane without spills (2026-11-29, fixture only): rejected

**The spill-free rewrite of the row-per-lane IQ2_S gate/up kernel is correct but runs at 0.56-0.63x of the live kernel
(204-229 us a call against 127).** Removing the spills fixed what the [first attempt](../2026-11-15-moe-gateup-kernels/#row-per-lane)
got wrong, and it still loses. This closes the row-per-lane idea for L7. An ESIMD kernel with 2D block loads is the
remaining structural option.

## The change

The first row-per-lane kernel (`launch_rpl`) held a row's whole block pair, 41 words, live per lane, and spilled.
`launch_rpl2` ([`rpl2.inc`](rpl2.inc), spliced into `gu2.cpp` before the read-floor kernel) keeps one 82-byte block,
21 words:

- Even blocks start on a word. Odd blocks start 2 bytes past one, so they are words 20-40 of the pair with a 2-byte
  phase, a template constant.
- Gate and up are loaded and used one block at a time, so only one 21-word buffer is live.
- The block's fp16 scale is applied once per block, not per sub-block.

Same integer math as `launch_rpl`. The float order differs from the live kernel, so the results are not bit for bit.

## ISA (offline, `ocloc` for `bmg-g31`)

| Kernel | Lines | dp4a | Loads | Stores |
|---|---:|---:|---:|---:|
| live (`launch<0, 2, 1>`, one 4-row step) | 1,387 | 32 | 55 | 8 |
| `launch_rpl` sub-group 16, K split 1 | 7,542 | 256 | 427 | 86 |
| `launch_rpl2` sub-group 16, K split 1 | 6,696 | 256 | 251 | 3 |
| `launch_rpl2` sub-group 32, K split 1 | 9,234 | 256 | 486 | 169 |

At sub-group 16 the spills are gone. Per row and 32-weight sub-block, that is ~210 instructions against the live
kernel's ~275. Sub-group 32 still spills.

## Bench

`gu2.cpp` as in the 2026-11-15 run: card 2 (`level_zero:2`), beside the idle GLM server, 8 experts of 4096 x 2048
gate + up, experts rotated through a 258 MB pool, 400 launches an arm, median, each arm timed twice.
[Raw](raw/bench-card2.txt).

| Arm | us a call | vs live | Max diff vs live / max value |
|---|---:|---:|---:|
| live replica | 127.3 | 1.000x | - |
| RPL2, sub-group 16, K split 1 | 228.8 | 0.557x | 1.87e-7 |
| RPL2, sub-group 16, K split 2 | 214.4 | 0.594x | 1.40e-7 |
| RPL2, sub-group 16, K split 4 | 203.5 | 0.626x | 1.24e-7 |
| RPL2, sub-group 32, K split 1 | 350.1 | 0.364x | 1.87e-7 |
| RPL, sub-group 16, K split 1 (the first attempt) | 302.6 | 0.421x | 1.87e-7 |
| Read the same bytes with 16-byte loads, nothing else | 82.2 | 1.548x | - |

Every arm is within 2.03e-4 of the CPU reference, the same as the live replica. The bench exits 1 because the IMM arm
is not bit-exact (known, float contraction).

## Why it still loses

Fewer instructions than the live kernel, yet 1.6x slower, so the cost is in the memory access, not the issue rate.
One row a lane means each of a sub-group's 16 lanes reads a different row, 1,312 bytes apart. Every load is then a
16-address gather touching 16 cache lines, and every grid lookup is a 16-address gather from local memory. The live
kernel's lanes walk along one row together, so its loads are contiguous.

## Next, if L7 stays open

An ESIMD kernel that reads a tile of rows with one 2D block load (rows x bytes into registers), then works on it per
row. It keeps the uniform activation and the low instruction count of one row a lane, with contiguous reads. The
ceiling is unchanged: at the read floor it saves ~45 us a call, ~0.45 ms a token a card.

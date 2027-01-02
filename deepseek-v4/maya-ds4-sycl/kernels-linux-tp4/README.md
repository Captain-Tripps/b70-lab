# DeepSeek V4.1 Flash kernels for 4x Arc Pro B70 (live on Linux, updated 2026-12-29)

The hand-written ESIMD kernels behind the [Linux DeepSeek numbers](../../../linux-port/#deepseek-v41-flash-ds4): ten prompts run twice
~131 tok/s, ~4,030 tok/s reading a 32k prompt, 407k tokens to the first word in 83 s.

**Not a build.** These files are included by a SYCL port of Project Maya's `ds4` engine, and that ported engine is not in this repo yet.
They are here to read, reuse and check against the numbers.

They are written for one setup and check for it: four cards, width 5,120, experts of 2,304 columns split 768 / 512 / 512 / 512 (576 each while reading), and the
Maya-XS IQ1_S / IQ2_XXS weights. Another model or card count needs its own constants.

| File | What it does | Switch | Result |
|---|---|---|---|
| `ds4_busy.inc`, `ds4_busy_api.inc` | All busy experts of a prompt layer in one job, weights unpacked once for up to 64 rows (128 on the way down) | `DS4_BUSY1=1` | Reading +4.7% at 32.5k, +6% at 8.4k. Within 4e-4 of the old path |
| the same two files | FP16 lookup tables and rows read once a team (gate / up) | `DS4_BUSY_TAB=3` | Gate / up at 64 rows: 5,370 -> 3,703 us in a bench, same bytes. Live since update 6 |
| `ds4_ixx.inc` | Index search scores on the matrix units | `DS4_IX_X=1` | 744 -> 81 us at 200k keys, two tokens. Exact |
| `ds4_ixp.inc` | Index search top-k, one job a row | `DS4_IX_P=1` | 178 -> 121 us. Exact |
| `ds4_sax.inc` | Sparse attention of a writing step in one job | `DS4_SA_X=1` | 83-106 -> about 30 us a layer. Not bit-identical, worst head 2.1e-05 off |
| `ds4_sap.inc` | Sparse attention of a prompt chunk, one job a query | `DS4_SA_PF=1` | 8.4-8.6 -> 3.6-3.7 ms for 3,072 rows; 32.5k prompt 11.07 -> 10.07 s. 5-7x closer to FP64 than the old kernel |
| `ds4_one.inc` | Nine attention-input jobs as one, and the experts' input as one, 1-4 tokens | `DS4_ONE=3` | Nine jobs 92-93 -> 55-57 us with cold caches. Same bytes |
| the same file | Attention output as one job, and no more waits for single threads | `DS4_ONE=7`, `DS4_ONEB=7` | Output ~56 -> 37 us at two tokens. Same bytes |
| the same file | Sparse attention and its output as one job | `DS4_ONE=15`, `DS4_ONEB=71` | A round 0.5-3% shorter. Same bytes |
| the same file | The merged input job also hands the index search its rounded rows, so the four sparse layers that had kept the old jobs (2, 8, 14, 20) can use it | `DS4_ONE_KV=1` | Live since 2026-12-29 as part of [fast11](../../../linux-port/#merged-jobs-third-round-2026-12-29), +1.4% sampled for the set |
| the same file | Expert grouping and 8-bit rows inside the experts' input job | `DS4_ONE_EXP=3` | [Not live](../../../linux-port/#expert-jobs-merged-into-one_go2-and-down-kernel-ceiling-2026-12-29) |
| `ds4_hcx.inc` | The mixing step between two sublayers as two fixed jobs | `DS4_HCX=1` | No separate number published |
| `ds4_xgu.inc`, `ds4_xdn.inc` | Token-path experts on the matrix units: gate / up and down | `DS4_XGU=1`, `DS4_XDN=1` | No separate number published |

`ds4_busy.inc` takes IQ1_S and IQ2_XXS down weights, and the even split (`DS4_FF_EVEN=1`). `ds4_one.inc` can take 6 tokens a pass, but 6 was slower,
so the live limit is 4.

## Where the ideas came from

The code here is ours. Several ideas are not: running all busy experts in one job, and splitting the index search over the cards, follow
[Radiance](https://codeberg.org/StillDeadcode/radiance) (StillDeadcode) and the
[RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab) notes (Pearcenator) for AMD cards. No Radiance code is included.
The engine, its quant formats and the original kernels these replace are
[Project Maya](https://github.com/mw00/project-maya)'s, which builds on Strata. The IQ1_S and IQ2_XXS formats are from ggml / llama.cpp.

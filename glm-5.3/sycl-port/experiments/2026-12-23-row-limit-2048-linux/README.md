# Row limit lifted, 2048-token prompt chunks on Linux - 2026-12-23

**Live on both GLM-5.3-Flash models (stock and abliterated), Linux.** `STRATA_GLM_ROWS_ANY=1` with
[`row-limit.patch`](row-limit.patch), and `--prefill 2048` instead of 1536. Four Arc Pro B70s, Maya-M, layer split
13,24,35, 128k context. Prompt reads take 5-8% less time on ordinary text from about 32k tokens up, about 2% less at
14k. Decode is unchanged.

## Why bigger chunks were slow

The prompt path's grouped expert GEMM checks its shape first and declines a set of experts that averages more than
64 rows each. The fallback runs one expert at a time, 64 rows a launch. A bigger chunk puts more rows on each expert, so
it reaches that limit more often, and a prompt that keeps calling on the same few experts reaches it even at 1536.

The limit is only in the check: the launch cuts every active expert into tiles by its offsets, whatever it owns. The
patch hands the check at most 64 rows an expert. The products are the same - at `--prefill 1536` the patched build gives
the live build's logits byte for byte.

## Speed

Served, one cold read each, seconds to the first word. "Ordinary text" is READMEs and Python source; "log" is a
generated log of near-identical lines.

| Prompt | 1536, live before | 2048, patched |
|---|---:|---:|
| Ordinary text, 14.4-14.7k tokens | 8.62 / 8.63 | 8.44 / 8.42 |
| Ordinary text, 78k tokens | 38.4 / 37.6 | 35.5 / 35.6 |
| Log, 50k tokens, stock | 24.2 | 22.5 |
| Log, 50k tokens, abliterated | 25.4 | 22.7 |
| Log, 127k tokens | 107.8 / 110.7 | 57.1 / 57.9 |

**The 127k row is not the typical gain.** That log falls off the 64-row limit on the old build and the new one stays
fast. Expect the ordinary-text rows; the log row is what the patch saves on repetitive input.

3,072 is rejected: 0.1-0.2 GB of VRAM free, 76.7 s on the 127k log and a reply at 4 tok/s.

## Is it repeatable?

2048 was [rejected on Windows](../2026-11-16-chunk-sweep-and-profile/) in November because two runs of the same input
gave different logits. Same two inputs on Linux, last 64 positions teacher-forced, two runs each in mirrored order
([`glmdet.py`](glmdet.py)):

| Input | Setting | Run to run | Log-loss | Top pick as 1536 | Read, s |
|---|---|---|---:|---:|---:|
| 32k | 1536, live before | same bytes | 1.0319 | - | 16.23 / 16.10 |
| 32k | 1536, patched | same bytes as live | 1.0319 | 64 of 64 | 16.17 / 16.08 |
| 32k | 2048, patched | same bytes | 1.0174 | 62 of 64 | 15.25 / 15.23 |
| 115k | 1536, live before | same bytes | 0.2258 | - | 51.93 / 52.25 |
| 115k | 1536, patched | same bytes as live | 0.2258 | 64 of 64 | 52.23 / 52.25 |
| 115k | 2048, patched | same bytes | 0.2168 | 63 of 64 | 48.70 / 48.97 |

What this does not show: why Windows differed. Windows was not retested, so its setting stays at 1536. The loss
differences are within what 63 tokens can show.

## Checked before going live, both models

Mixed chat soak (24 rounds stock, 8 abliterated), a 111k-token chat with a second chat beside it, a restart: 0 problems.
Decode on ten prompts 60.6 -> 60.2 tok/s stock, 57.6 -> 57.6 abliterated. Five seeded replies a model, word for word the
same as before.

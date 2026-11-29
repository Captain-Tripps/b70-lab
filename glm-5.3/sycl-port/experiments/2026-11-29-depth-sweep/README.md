# Decode against context depth, same request, live DFlash2 config (2026-11-29)

**One EIC copy-edit request, padded from 2.8k to 126k tokens of input, on the live exe and config. A round costs
~0.07 ms more per 1k tokens of context: ~+8.6 ms at 126k (~14% of a round), ~+2 ms at 32k, nothing worth chasing at
copy-edit's ~3k. Decode tokens a second did not fall with depth on this request, because the padded runs accepted
more drafts a round.** So the DSA scorer and selection (L2 / L5) only matter for the long EIC passes, and by at most
~14% of a round there. That justifies keeping it parked for copy-edit, and a per-round measurement (below) before any
kernel work for the long passes.

This is item 1 of the 2026-11-29 re-evaluation. The earlier evidence conflicted: a 127k source review at 35.3 tok/s
against 54.8 short (different prompts), and a padded copy-edit at 20.15 against 20.44 ms/tok short.

## Run

[`depth-sweep.py`](depth-sweep.py) on Zeus, GLM unloaded from llama-swap and restored after. Live exe
(`rt-glm-dflash-q6recenter-20261128`, MD5 `1bf4dbc5`) and live config. Request `edit_04` (EIC copy-edit, temperature
0.2, seed fixed, max 768 tokens out). The padding is the first 0 / 16k / 32k / 64k / 96k / 123k tokens of Codex's
long-context reference text, wrapped in a tag ahead of the edit target, with a line telling the model to edit only
the target. One server start with the depths ascending, then one descending.

Each depth gave the same content, reasoning, token count and accepted drafts in both passes. Two of the twelve runs
hit the prompt cache (65,536 tokens of the previous depth's prefix): 96k descending and 123k ascending. Their decode
matched the cold run within 0.3%.

## Results

From the engine's DFlash2 profile ([raw](raw/dflash-prof.txt)) and the served timings
([raw](raw/depth-results.jsonl)), averaged over the two passes:

| Input tokens | Tokens out | Rounds | Decode ms/tok | Round, ms | Tokens a round | Drafts a round | Verify window, ms | Draft, ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,818 | 631 | 254 | 20.73 | 51.50 | 2.48 | 2.55 | 36.76 | 13.96 |
| 18,844 | 613 | 226 | 19.94 | 54.09 | 2.71 | 2.62 | 40.15 | 13.53 |
| 34,845 | 764 | 257 | 19.40 | 57.68 | 2.97 | 2.78 | 43.49 | 13.28 |
| 66,844 | 768 | 283 | 21.12 | 57.30 | 2.71 | 2.65 | 42.51 | 14.15 |
| 98,845 | 395 | 129 | 20.61 | 63.11 | 3.06 | 2.81 | 48.37 | 14.08 |
| 125,845 | 768 | 223 | 19.70 | 67.84 | 3.44 | 3.05 | 54.21 | 13.17 |

The padding changes what the model writes, so the outputs differ by depth. The cost of depth shows in the round, not
in ms/tok: deeper runs here accepted more drafts a round (2.48 -> 3.44 tokens), which hid it.

A least-squares fit over the six depths (residuals at most 0.62 ms):

`round ms = 11.16 + 15.82 x drafts a round + 0.0697 x (input tokens / 1000)`

Removing the depth term entirely (a free DSA scorer and selection) would save ~0.2 ms a round at 3k, ~2.4 ms at 35k
and ~8.6 ms at 126k: 0.4%, ~4% and ~14% of the round at those depths. The draft time doesn't move with depth (13.2-14.2
ms).

## Caveats

- Drafts a round and depth rise together in this sample (2.55 -> 3.05), so the fit's split between them is only
  approximate. The depth slope could be off by a good fraction either way.
- One request. EIC's long passes read different text.

A cleaner number would come from the per-round timeline (`STRATA_GLM_DFLASH_TL`, the
[draft-wait](../2026-11-29-draft-wait/) build): fit round time against the drafts in each round within each depth,
then compare the depths at a fixed draft count. That is one more ~15-minute run.

## Files

- [`depth-sweep.py`](depth-sweep.py): the sweep. It uses Codex's `glm-iq3xxs-prefill-ab.py` harness and the request
  fixture, neither in this repo.
- `raw/depth-results.jsonl`: per-run timings and output hashes (no text).
- `raw/dflash-prof.txt`: the engine's DFlash2 round profile per run. The first line of each pass is the warm-up.
- `raw/run.log`: prompt and decode time per run.

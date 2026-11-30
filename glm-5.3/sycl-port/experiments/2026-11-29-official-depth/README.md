# Official numbers at 32K, 64K and 128K: prompt read, drafted and plain decode (2026-11-29)

**On the live config, served through llama-swap: prompt read ~2,080-2,170 tok/s at every depth, drafted decode 46.6 /
45.8 / 41.0 tok/s and plain decode 28.4 / 27.4 / 25.6 tok/s at 32K / 64K / 127K tokens in. Drafting is 1.60-1.67x
plain at every depth.**

| Input tokens | Prompt read, tok/s | Prompt read, s | Drafted decode, tok/s | Plain decode, tok/s | Drafted / plain | Accepted drafts |
|---:|---:|---:|---:|---:|---:|---:|
| 32,760 | 2,082 | 15.7 | 46.6 (46.3 / 46.9) | 28.4 (28.4 / 28.3) | 1.64x | 57.5% |
| 65,527 | 2,165 | 30.3 | 45.8 (47.1 / 44.5) | 27.4 (27.3 / 27.4) | 1.67x | 60.6% |
| 126,991 | 2,099 | 60.5 | 41.0 (41.3 / 40.7) | 25.6 (25.6 / 25.5) | 1.60x | 55.8% |

Prompt read is the mean of four cold reads a depth (all four within 0.4%). Decode is two runs an arm, 1,024 tokens
each.

## Setup

- **Engine:** the live config at 03:02 CT, 2026-11-29: `rt-glm-dflash-xmx-20261129` (MD5 `a714cca9`), DFlash2 with
  the pipelined verify window, the drafter's Q8_0 products on XMX, Q6_K recentering, IQ3_XXS down fix, split 13,24,35,
  `--prefill 1536`, 128k context ([config](../../configs/glm-maya-sycl-128k.json)).
- **Path:** requests through llama-swap (`:8080`), as served. GLM was not unloaded.
- **Arms:** drafted is the request as served. Plain is the same request with `"strata_tune": {"spec": 1}`, which
  switches drafting off for that request only (the engine's plain token loop). Order D P P D at each depth, depths
  ascending.
- **Input:** the same book prose at each depth (public-domain novels, cut with Maya's tokenizer), wrapped in a short
  editor-in-chief instruction (list the manuscript's five worst continuity problems). Each request starts with its own
  run id, so no request could reuse another's cached prompt: `cache_n` was 0 in all twelve.
- **Sampling:** thinking on (the config's default), temperature 0.2, seed fixed, `max_tokens` 1,024. All twelve ran to
  the 1,024-token limit, so every decode covers the same length.

The run id makes each prompt different, so the outputs differ run to run. This measures speed, not output stability
(that is checked in every A/B in this directory).

## Compared with earlier numbers

- Prompt read: the older CLI numbers in the [README](../../README.md) were ~1,960 tok/s at 32k and ~2,150 at 115k, so
  it is where it was. It peaks at 64K and dips 3% at 127K.
- Drafted decode falls 12% from 32K to 127K, plain decode 10%. The short copy-edit requests (~3k in) decode at ~52 tok/s
  drafted ([drafter XMX, live](../2026-11-29-drafter-xmx/#live)).
- This is one prompt type, prose. Drafted speed depends on the text: code drafts far better.

## Files

- [`official-bench.py`](official-bench.py): the run (the prose corpus is not in this repo).
- [`official-table.py`](official-table.py): the table; it fails if any prompt hit the cache or any plain run drafted.
- `raw/official-results.jsonl`: per-run timings and output hashes (no text).
- `raw/run.log`: one line a run.

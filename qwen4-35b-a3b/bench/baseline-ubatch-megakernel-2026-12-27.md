# Qwen4-35B-A3B one-card baseline benchmark: ubatch and megakernel (2026-12-27)

One-card baseline benchmark on the live Qwen4-35B-A3B setup, planned and written up by a remote tuner model over
HTTP. This round measured three configurations to get baseline numbers; it was not a tuning loop, and it did not
yet chase a mechanism through follow-up tests.
**Turning the megakernel off halved decode** (97.2 -> 50.1 tok/s on the short code prompt, 90.0 -> 49.7 on a 30k
prompt). **Dropping `-ub 2048` to `-ub 1024` raised decode but lowered long-prompt read speed:** decode
97.2 -> 111.1 tok/s (+14.3%) on the code prompt and 90.0 -> 97.4 (+8.2%) on the 30k prompt, while prompt read on
the 30k prompt fell 2,682 -> 2,495 tok/s (-7.0%). None of the three pre-registered rules counted as passed: the
server timings did not report draft acceptance, and the code prompt hit its 256-token output cap and came back
unstable.

## Run conditions

| Item | Value |
|---|---|
| Model | unsloth `Qwen4-35B-A3B-UD-Q5_K_XL` (2 shards); engram table `Qwen4-35B-A3B-ngram-BF16.gguf` on the CPU (`--ple ... -ot per_layer_token_embd=CPU`); MTP file `mtp-Qwen4-35B-A3B-Q8_0.gguf` |
| Runtime | local llama.cpp Qwen4 SYCL fork (`build-linux`, upstream base `59b716523` plus the SYCL / megakernel changes), IntelLLVM 2026.1.1 on Ubuntu 24.04.5 (kernel `7.0.0-44-generic`, `xe` driver) |
| Card | one Arc Pro B70, `ONEAPI_DEVICE_SELECTOR=level_zero:0`; llama-swap's resident model was stopped for the round, so the cards were otherwise idle |
| Server flags | `-ngl 999 -fa on -c 131072 -ub 2048 -np 1 --no-reasoning-preserve --spec-type ngram-mod`, bound to `127.0.0.1` |
| Base env | `LLAMA_QWEN4_MK=1`, `QWEN4MK_MTP=<MTP gguf>`, `GGML_SYCL_LI_TILED=1`, `GGML_SYCL_TOPK_MASK=1`, `GGML_SYCL_FA_BSPARSE=8`, `GGML_SYCL_FA_BS_MINKV=24576`, `SYCL_CACHE_PERSISTENT=0` |
| Variants | `base` (`-ub 2048`, megakernel on); `ub1024` (`-ub 1024`); `mk_off` (`LLAMA_QWEN4_MK=0`) |
| Harness | 3 reps per variant; each rep started a fresh scratch `llama-server` (9 loads) and ran both prompts |
| Prompts | `code`: 73 prompt tokens, `max_tokens` 256, expects `def merge_sorted`; `long30k`: 39,859 prompt tokens, `max_tokens` 128, expects `ZEBRA-7741` |

## Results (median of 3 reps)

| Variant | Decode, code (tok/s) | Decode, 30k (tok/s) | Prompt, code (tok/s) | Prompt, 30k (tok/s) | Load (s) |
|---|---:|---:|---:|---:|---:|
| `base` | 97.2 | 90.0 | 213.9 | 2,682.2 | 17.2 |
| `ub1024` | 111.1 (**+14.3%**) | 97.4 (+8.2%) | 214.4 (+0.2%) | 2,495.4 (**-7.0%**) | 17.2 (0.0%) |
| `mk_off` | 50.1 (**-48.5%**) | 49.7 (**-44.8%**) | 217.1 (+1.5%) | 2,681.6 (-0.02%) | 16.2 (-5.8%) |

Run-to-run ranges (min - max, 3 reps):

| Variant | Decode code | Decode 30k | Prompt code | Prompt 30k | Load (s) |
|---|---|---|---|---|---|
| `base` | 88.0 - 100.4 | 87.0 - 100.4 | 115.0 - 218.0 | 2,678.9 - 2,682.7 | 17.0 - 30.4 |
| `ub1024` | 108.7 - 117.0 | 86.8 - 99.5 | 211.6 - 217.0 | 2,494.1 - 2,496.5 | 17.1 - 17.3 |
| `mk_off` | 41.0 - 50.9 | 49.2 - 49.8 | 215.3 - 220.4 | 2,681.2 - 2,682.0 | 16.0 - 16.2 |

The `ub1024` code-decode gain is clean across reps (108.7 - 117.0 against `base` 88.0 - 100.4); the 30k-prompt
decode gain is inside the run-to-run spread (86.8 - 99.5 against 87.0 - 100.4). The megakernel-off drop is far
outside the spread on both prompts.

## Rules and expectations

Pre-registered rules: `decode_code >= 40`, `prefill_long >= 150`, `accept_pct >= 40`.

All three variants cleared `decode_code` and `prefill_long`. `accept_pct` was empty for every row, so that rule
failed and **no variant counted as passing**.

Expected for `ub1024`: `prefill_long` +10-20% and `decode_code` within +/-10%. It came out the other way on
prompt read (-7.0%) and higher on decode (+14.3%). Expected for `mk_off`: decode -10-30%; it fell 44.8-48.5%
while prompt read stayed flat. The megakernel is the dominant decode factor here, and `-ub 1024` trades a small
long-prompt read loss for a decode gain. Those two deltas are the open mechanism questions the next round starts
from, not conclusions.

## Caveats and data quality

- **Draft acceptance was not measured.** The server timings carried no `accept_pct` for any row, and VRAM
  (`vram_mib`) was not collected. The speculative-decoding rule could not be judged, and memory pressure is
  unknown.
- **The code prompt was unreliable.** It is only 73 prompt tokens and capped at `max_tokens` 256. Correct answers
  hit `finish=length` (`base` rep 1, `ub1024` reps 2-3); `base` reps 2-3 and `mk_off` reps 1-2 came back empty
  (`expect_mismatch`). Every variant was flagged `hash_unstable` for `code`, so the code decode medians mix
  correct and empty answers.
- **The 30k prompt was stable.** All `long30k` reps passed the `ZEBRA-7741` check with the same hash and output,
  and prompt-read spreads were tight (0.8 - 3.8 tok/s).
- **One warm-up outlier.** `base` rep 1 loaded in 30.4 s against 17.0 - 17.2 s later, and its `prefill_code` was
  115.0 against 213.9 - 218.0, which inflates the `base` prompt-code range to 103 tok/s.

## Next

1. **Fix the measurement first.** Capture draft acceptance and VRAM, and lengthen the `code` prompt (or raise its
   `max_tokens`) so the short-prompt decode median stops mixing correct and empty answers.
2. **Next: a real tuning round, not another batch of configs.** Start from the mechanism question this benchmark
   raised: why does prompt read on the 30k prompt drop ~7% when `-ub` goes from 2048 to 1024? The next
   single-variable test (`-ub 512` or `-ub 1024` with a stable long code prompt) should follow from that answer,
   with a predicted result. A tensor split across the 4 B70s (megakernel on) is the other candidate, but it is
   not a substitute for explaining the ubatch trade-off first.

## How the benchmark ran

A remote tuner model (`Muse-Glimmer-1.5-30B`, served over HTTP on another box) planned the round from a read-only
recon of the test box: variants, hypotheses, pre-registered rules and rep count as strict JSON. A local
conductor on the test box held a lease, paused llama-swap, ran the scratch servers, resumed llama-swap and
restored the previously resident model with a real completion probe. A separate watchdog on a systemd user timer
restores the model if the conductor dies. After the round the tuner wrote the findings report. The conductor,
watchdog and prompts are local tooling and are not in this repo yet.

# DeepSeek-V4.1-Flash-1214 EXL3 on 4x B70 (`xe-serve`, `--ep 4`)

> **Correction (2026-12-18, same day):** The tables below were measured with greedy decoding (`temperature=0`)
> and overstate what `--ep 4` gives at normal sampling. "Bit-exact" below refers only to the fused vs unfused
> FP32 all-reduce. A sampled re-measure and the correctness checks follow. The original tables are kept for the
> record.

### Sampled re-measure (2026-12-18)

Run conditions: 4x Arc Pro B70, Ubuntu 24.04.5, kernel `7.0.0-44-generic`, cards idle (`llama-swap` unloaded,
`{"running":[]}`). `2.50 bpw` EXL3 checkpoint, served HTTP, `--dspark 5 --moe-host-gb 64 --max-seq 26000
--yoco-prefill-keep auto --yoco-prefill-mode exact`. Sampling `T=1.0, P=0.95, K=20`, one warm-up request, then 3
requests of 256 tokens with different seeds. Stock is `xe-serve` `v0.16.1` (`af54ae1`) with `--pp 4`. The
candidate is the cleaned `--ep 4` port onto `v0.16.1` (rejected A/B kernels removed, `XE_EP_PIN` on,
`XE_EP_SPIN_MS=25`). Build H itself was not re-run.

| Workload | Stock `--pp 4` (tok/s) | `--ep 4` (tok/s) | Change |
|---|---:|---:|---:|
| Code decode, short prompt (median, n=3) | 54.4 (40.2 - 57.1) | 65.0 (56.2 - 71.4) | +19% |
| Prose decode, short prompt (median, n=3) | 37.7 (36.1 - 40.3) | 44.1 (42.6 - 45.2) | +17% |
| 22.5k prompt read, cold (n=1) | 1,535 | 1,651 | +8% |
| 22.5k decode (n=2) | 35.7 (34.8 - 36.5) | 47.2 (46.7 - 47.7) | +32% |

The code ranges overlap at n=3, so +19% is an estimate, not a bound. The prose and 22.5k decode ranges do not
overlap. `--ep 4` with all three TP4 switches off (`XE_EP_SHARD_ATTN=0 XE_EP_SHARD_SHARED=0
XE_EP_SHARD_ENGRAM=0`) ran 49.1 code / 38.4 prose, about the same as stock, so the TP4 sharding is where the
gain comes from.

### Correctness (2026-12-18)

- **`--ep 4` with TP4 off is bit-exact against stock.** First-token logits (129,280 FP32 values) are identical
  to stock `--pp 4` and stock `--ep 2`.
- **Default `--ep 4` is not bit-exact against stock, as expected for TP.** First-token logits differ, and greedy
  text drifts from stock after about 100 characters. For scale: stock `--pp 4` with only `XE_EXL3_NO_SK=1` (a
  pure change in summation order) moves the same logits just as far (cosine 0.908). Short greedy prompts on
  this model sit on MoE routing near-ties, so a text diff by itself is not evidence of a bug.
- **Quality is unchanged on what we checked.** Stock, default `--ep 4` and TP4-off `--ep 4` all pass the
  `tests/quality_gate_suite.py --serve-url` battery (JSON classification, needle in a haystack at 10% / 50% /
  90%, tool calling, multi-turn tag leak) and 8 of 8 short known-answer prompts. Full-vocabulary KL could not
  be run: `--eval-seq-logits` does not support DeepSeek-V4.1 in `v0.16.1`.
- **Speculative parity holds.** Greedy `--dspark 5` and `--dspark 10` match greedy serial token for token on
  `--ep 4` (160 tokens, one prompt), the same as stock.

### Upstream and live status

- The cleaned port went upstream as two PRs: [SergiioB/xe-serve#205](https://github.com/SergiioB/xe-serve/pull/205)
  (decode micro-kernels, scratch growth, host-USM router metadata) and
  [SergiioB/xe-serve#206](https://github.com/SergiioB/xe-serve/pull/206) (`--ep 4`). Rebased onto current `main`
  (`c777642`), the same changes run 10 - 15% slower on prose with identical tokens; the cause is not found yet and
  is written up in #206.
- Not switched on live. On the same sampled probe (same prompts, `T=1.0, P=0.95, K=20`, 256 tokens), the live
  DeepSeek-V4.1-Flash-1214 entry on the Maya ds4 engine (Maya-XS GGUF: routed experts `IQ1_S` / `IQ2_XXS`, dense
  `Q8_0` / `Q6_K`) runs code 83.4 - 90.6 / prose 55.5 - 59.2 tok/s. The two use different quants, so this is not
  an engine-only comparison.

**Result (2026-12-18, staged):** On four Intel Arc Pro B70 cards under Ubuntu Linux, extending
[SergiioB/xe-serve](https://github.com/SergiioB/xe-serve) (`v0.16.0`, commit `18ebd6b`, Apache-2.0) to 4-way
expert parallelism (`--ep 4`) with a bit-exact fused FP32 Host-USM all-reduce, lock-free spin-before-sleep worker
threads, geometric scratch growth, decode micro-kernels, and exact YOCO prefill took DeepSeek-V4.1-Flash-1214 EXL3
from **61.1 tok/s** code decode / **1,041 tok/s** 22.9k prompt read (stock `v0.16.0` `--pp 4`, `2.92 bpw`) to
**111.2 - 113.0 tok/s** code decode, **56.8 - 63.7 tok/s** prose decode, **2,319 tok/s** 22.9k prompt read, and
**50.6 - 59.8 tok/s** decode at 22.9k context on the `2.50 bpw` EXL3 checkpoint (`bits: 2.53`). No external CPU
boost scripts are used. Status is **staged** (not switched on in live `llama-swap` yet).

## Run conditions

- **Hardware:** 4x Intel Arc Pro B70 (BMG-G31, 30.30 GiB usable VRAM each, 2,800 MHz, ~608 GB/s VRAM bandwidth),
  AMD EPYC 7402P (24C / 48T, 8 CCXs x 16 MiB L3, `schedutil` 1.50 - 3.35 GHz, C2 wake latency ~400 us), 109.9 GiB
  usable DDR4 RAM.
- **OS and stack:** Ubuntu 24.04.5 LTS, kernel `7.0.0-44-generic` (`xe` driver), `libze-intel-gpu1` and
  `intel-opencl-icd` `26.40.40196.15-1~24.04~ppa1`. Cards idle between runs (resident `llama-swap` models unloaded
  via `POST http://127.0.0.1:8080/api/models/unload` and confirmed `{"running":[]}`).
- **Base runtime:** `SergiioB/xe-serve` `v0.16.0` (`18ebd6b`), local experimental tree (`Build H`), all 75/75 OpenCL
  kernels verified 0-spill on both `bmg_g21` and `bmg_g31` via `kernels/build_all.sh`.
- **Checkpoints (EXL3 v1.7.1, `codebook: mul1`, external FP8 Engram tables `L1=FP8, L14=FP8`, `O_DIRECT`, 264 MiB
  RAM row cache per rank):**
  - `2.92 bpw` (`quantization_config.json` `bits: 2.92`, `head_bits: 6`, `mtp_bits: 4`): 198.23 GiB on disk,
    8,590 / 15,360 expert slots in VRAM (55.9%).
  - `2.50 bpw` (`quantization_config.json` `bits: 2.53`, `head_bits: 6`, `mtp_bits: 3`): 174 GiB on disk (41
    shards), 10,205 / 15,360 expert slots in VRAM (66.4%) plus 5,539 host RAM slots with `--moe-host-gb 64` =
    15,744 > 15,360 total experts (**100% VRAM + RAM residency**, zero NVMe misses once warm).
- **Harness:** Served HTTP (`POST http://127.0.0.1:18099/v1/chat/completions`), `temperature=0`, `max_tokens=256`,
  prompts loaded with `.strip()`, metrics from `xe-serve` `timings` and `XE_DSV41_DEC_STATS=1`:
  - `q-code` (51 prompt tokens): coding prompt, high DSpark draft acceptance.
  - `q-heat` (47 prompt tokens): open-ended prose/physics prompt, low DSpark draft acceptance (`avg_k` ~1.33 - 1.47).
  - `long` (22,879 prompt tokens): long-context prefill + decode (~98 - 103 tokens emitted to EOS).

## Results

All Build H rows use bit-exact FP32 Host-USM all-reduce (`XE_EP_MOE_AR_FUSED=1`, `XE_EP_SMALL_P2P=0`,
`XE_EP_MOE_AR_BF16=0`, `XE_EP_POSTED_FLAGS=0`), `XE_EP_SPIN_MS=25`, `XE_L0_SPIN_US=5000`, default DSpark confidence
gate, and `--yoco-prefill-keep auto --yoco-prefill-mode exact --max-seq 26000`.

| Configuration | Model | `q-code` warm (tok/s) | `q-heat` warm (tok/s) | `long` 22.9k prefill warm (tok/s) | `long` 22.9k decode warm (tok/s) |
|---|---|---:|---:|---:|---:|
| Baseline `v0.16.0` (`--pp 4`, `XE_PP_NO_P2P=1`) | `2.92 bpw` | 61.08 | 43.35 | 1,040.9 | 19.51 |
| Build H (`--ep 4 --dspark 10`, `--moe-host-gb 68`) | `2.92 bpw` | 76.88 | 38.32 | 1,742.3 | 41.06 |
| Build H (`--ep 4 --dspark 5`, `--moe-host-gb 64`) | `2.50 bpw` | 94.82 | 56.94 - 63.73 | 2,314.9 | **59.82** |
| Build H (`--ep 4 --dspark 10`, `--moe-host-gb 64`) | `2.50 bpw` | **111.15 - 112.98** | 56.76 - 61.02 | **2,319.4** | 50.57 |

Notes and bounds on those numbers:

- **Run-to-run stability (Build H, warm):** Back-to-back repeats on `q-code` (`--dspark 10`) measured `112.70` and
  `112.98 tok/s` (`35.41` vs `35.30 ms/step`, 0.11 ms delta, identical output sha256 `d573bf17706c`). Across
  separate server launches with different prompt order (`q-heat` first vs `q-code` first), `q-code` warm moved
  `106.76 - 112.98 tok/s` and `q-heat` warm moved `56.76 - 63.73 tok/s` depending on whether ~250 - 690 experts had
  been evicted from VRAM to host RAM by the prior prompt.
- **Cold first-pass numbers:** Cold `q-code` / `q-heat` on a fresh server still read uncached experts from NVMe
  (15 - 27 tok/s on pass 1). Cold `long` pass 1 already hits `977 - 996 tok/s` prefill and `31.0 - 37.1 tok/s`
  decode on `2.50 bpw`.
- **Why `2.92 bpw` `q-heat` warm dropped (38.32 vs 43.35):** After `q-code` warmed first, `2.92 bpw` only holds
  55.9% of experts in VRAM, so `q-heat` hit 2,752 host-RAM expert streams (`42.9 ms/step`). On `2.50 bpw`, VRAM
  residency is 66.4% and `q-heat` ran at 99.6 - 100% VRAM hits (`25.7 - 28.0 ms/step`).
- **`--dspark 10` vs `--dspark 5`:** `--dspark 10` (default `XE_DSPARK_CHAIN_CUM=0.45`) chains two 5-token DSpark
  draft blocks on high-confidence code (`avg_k=5.30`, `tok_per_step=4.47`, `35.3 - 35.9 ms/step`), adding +17% on
  `q-code`. At 22.9k context (`long`), `--dspark 5` is faster (`59.82` vs `50.57 tok/s`, `43.2` vs `51.9 ms/step`)
  because lower acceptance (`52.6%` vs `78.9%`) does not pay back the extra draft chain and wider verify batch.
- **Correctness / quality:** Greedy `temperature=0` output hashes are identical across warm repeats on every arm.
  The fused FP32 Host-USM all-reduce was checked bit-exact against the unfused FP32 path. Sanity prompts on
  `2.50 bpw` returned clean reasoning and answers (`merge_intervals` handling empty, nested, and touching
  intervals; bat-and-ball = `$0.05`). Full perplexity / KL divergence against `2.92 bpw` was not run in this session.

## How we got there

1. **4-way expert parallelism + Attention / Shared / Engram TP4 (`--ep 4`):** Stock `v0.16.0` supported `--ep 2`
   only. Extending `src/dsv41_ep.hpp` and `src/deepseek_v41_model.cpp` to 4 ranks runs all 40 layers across all four
   B70s with balanced Rank-0 expert ownership (`84 / 100 / 100 / 100` per 384-expert layer, compensating for Rank 0
   hosting DSpark and `lm_head`, matching the EP2 Rank-0 rebalance already in `v0.16.0`) and shards attention
   (`o_groups/4`, `wo_a`, `nh/4`), shared experts, and Engram across ranks (`XE_EP_SHARD_ATTN`,
   `XE_EP_SHARD_SHARED`, `XE_EP_SHARD_ENGRAM`).
2. **Bit-exact fused FP32 Host-USM all-reduce (`dsv41_ep4_ar_small_host_f32_finish`):** For decode/verify batches
   (`S <= 32`), all four ranks exchange partials through one L3-hot 5 MiB pinned Host-USM buffer, fusing the 4-rank
   FP32 sum, shared-expert fold, and BF16 output conversion into one kernel (`XE_EP_MOE_AR_FUSED=1`). Synchronizing
   with `atomic_exchange` (`XE_EP_POSTED_FLAGS=0`) beat posted writes by `-2.65 ms/step` because the atomic flushes
   write-combining buffers immediately.
3. **Decode micro-kernels (`kernels/deepseek_v41_ops.cl`):** Added `dsv41_hc_mix_split_p1_b8` (0.651 ms/step, 2.1x
   faster than the original phase-1 mHC split), `dsv41_router_sm8_logits`, `dsv41_bf16_linear_sm8`, vectorized
   `dsv41_rmsnorm_bf16`, `XE_MOE_HOST_META=1`, and `XE_SERVE_TS_GAPS=1` gap attribution in `src/l0_runtime.cpp`.
4. **Geometric 2x scratch growth in `buf()` (`src/deepseek_v41_model.cpp`):** `TS_GAPS` profiling showed repeated
   mid-step `sync_bcs() + sync() + zeMemAllocDevice()` flushes whenever `!lendable` scratch buffers (`ix_topk`,
   `ix_keep`, `ix_score`, `ix_bscore`) grew by ~24 bytes per token. Giving `!lendable` scratch a 64 KiB floor and
   2x geometric growth (capped at `+4 MiB`) saved `2.1 - 3.3 ms/step`.
5. **Lock-free spin-before-sleep EP workers (`Dsv41EpWorkers`, `XE_EP_SPIN_MS=25`):** Early `--ep 4` runs swung
   between 28 ms and 58 ms/step on identical prompts unless an external CPU busy-loop pinned the EPYC cores. Between
   4 - 5 ms DSpark drafts, `std::condition_variable` put worker threads to sleep, dropping EPYC 7402P cores into C2
   (~400 us wake latency) and `schedutil` down to 1.50 GHz, which stretched Host-USM all-reduce rank skew. Spinning
   on cache-line-aligned atomics (`__builtin_ia32_pause()`) for up to 25 ms before falling back to `cv.wait()`
   eliminated the variance completely (`host_f32_finish` dropped `8.69 -> 6.30 ms/step`, `host_bf16`
   `5.79 -> 2.97 ms/step`) while keeping idle CPU at 0.0% after 25 ms.
6. **100% VRAM + RAM expert fit (`2.50 bpw` + `--moe-host-gb 64`) and exact YOCO prefill:** Moving from `2.92 bpw`
   to `2.50 bpw` (`bits: 2.53`) raised VRAM residency from 55.9% to 66.4% and shrank the remaining 5,155 experts to
   53.3 GiB, fitting the entire model in VRAM + host RAM. Passing `--yoco-prefill-keep auto --yoco-prefill-mode exact`
   (mathematically exact for DeepSeek-V4.1's YOCO layers 20 - 39, which only run the tail 2,541..128 prompt tokens)
   lifted 22.9k warm prompt read from `1,363` to `2,319 tok/s`.

## What did not help (measured and left off)

| Idea | Result (Build G / H, `2.50 bpw`, `--dspark 5`, warm) | Verdict |
|---|---|---|
| Direct P2P small all-reduce (`XE_EP_SMALL_P2P=1`, FP32) | `52.21 ms/step`, `59.17 tok/s` `q-code` vs `27.92 ms/step`, `102.93 tok/s` Host-USM FP32. Cross-root-complex PCIe P2P on EPYC 7402P is much slower than L3-hot Host-USM for small rows | rejected (kept off) |
| Direct P2P small all-reduce (`XE_EP_SMALL_P2P=1`, BF16) | `43.74 ms/step`, `68.54 tok/s` `q-code` vs `27.92 ms/step` Host-USM FP32 | rejected (kept off) |
| Host-USM BF16-transport MoE all-reduce (`XE_EP_MOE_AR_BF16=1`) | `30.04 ms/step`, `95.89 tok/s` `q-code`, `50.82 tok/s` `q-heat` vs `27.92 ms/step`, `102.93` / `65.4` FP32. Slower and hurts DSpark acceptance | rejected (kept off) |
| Posted flag writes (`XE_EP_POSTED_FLAGS=1`) | `+2.65 ms/step` slower than `atomic_exchange` (WC buffers wait to flush) | rejected (kept off) |
| Disabling DSpark confidence gate (`XE_DSPARK_CONF=0`, `XE_DSPARK_CONF_CUM=0`) | `+7.7%` on `q-code`, but doubled distinct experts on `q-heat` (`58k -> 101k`) and slowed `q-heat` down | rejected (keep default gate) |
| Fixed max-width verify graphs (audit from `TS-PROFILE`) | Immediate command-list dispatch is already 90 - 93% GPU-active (`1.6 - 3.0 ms` total gaps across ~2,074 launches). Real expert work grows `~2.3 ms` per verify token (`19.6 ms` at `S=2` -> `29.0 ms` at `S=6`), so padding `S=2..4` to max width would lose 5 - 15 ms/step. Also `deepseek_v41_model.cpp` runs CPU LRU residency checks per layer, so full-step graph capture does not apply | not built |

## Recommended launch command (staged)

```bash
./xe-serve --serve \
  --model <models-dsv41-25bpw> \
  --engram-dir <dsv41-1214-engram> \
  --ep 4 --dspark 10 \
  --yoco-prefill-keep auto --yoco-prefill-mode exact \
  --max-seq 26000 --moe-host-gb 64 \
  --port 18099
```

Use `--dspark 5` instead of `--dspark 10` if long-context decode (`59.8` vs `50.6 tok/s` at 22.9k) matters more than
peak short coding decode (`94.8` vs `111 - 113 tok/s`).

## What is portable to upstream `xe-serve`

The local experimental diff against `v0.16.0` (`18ebd6b`) touches 7 files (`kernels/build_all.sh`,
`kernels/deepseek_v41_ops.cl`, `src/deepseek_v41_model.cpp`, `src/deepseek_v41_model.hpp`, `src/dsv41_ep.hpp`,
`src/l0_runtime.cpp`, `src/main.cpp`). Everything that actually won is standard C++20 + OpenCL C + Level Zero,
bit-exact FP32, and 0-spill on both `bmg_g21` and `bmg_g31`, and splits cleanly into independent upstreamable
pieces (rebased onto current `xe-serve` `v0.16.1+`):

1. **Drop-in standalone wins (any GPU count, `--pp` or `--ep`):**
   - **Geometric 2x scratch growth in `buf()`** (`src/deepseek_v41_model.cpp`, ~15 lines): eliminates repeated
     mid-step `sync_bcs() + sync() + zeMemAllocDevice()` flushes (`-2.1 to -3.3 ms/step`).
   - **Decode micro-kernels** (`kernels/deepseek_v41_ops.cl`, 0-spill on `bmg_g21` and `bmg_g31`):
     `dsv41_hc_mix_split_p1_b8`, `dsv41_router_sm8_logits`, `dsv41_bf16_linear_sm8`, vectorized
     `dsv41_rmsnorm_bf16`, and `XE_MOE_HOST_META=1`.
   - **`XE_SERVE_TS_GAPS=1` inter-kernel gap summary** in `L0Runtime::ts_dump()` (`src/l0_runtime.cpp`, ~30 lines).
   - **Lock-free spin-before-sleep in `Dsv41EpWorkers` (`XE_EP_SPIN_MS=25`) and configurable `XE_L0_SPIN_US`:**
     helps any multi-GPU host with deep CPU C-states or `schedutil` frequency scaling, with 0% idle CPU after 25 ms.
     Core pinning (`XE_EP_PIN`) should default off or auto-detect LLC stride upstream rather than hardcoding
     EPYC 7402P's stride-3 (`0, 3, 6, 9`) layout.
2. **Self-contained feature PR (`--ep 4`):**
   - 4-rank EP topology in `src/dsv41_ep.hpp` with balanced Rank-0 ownership (`84 / 100 / 100 / 100`), TP4 sharding
     for attention (`wo_a`, `o_groups/4`, `nh/4`), shared experts, and Engram, plus the fused bit-exact FP32
     Host-USM small all-reduce (`dsv41_ep4_ar_small_host_f32_finish` and `dsv41_ep4_ar_small_host_bf16`). Because the
     decode all-reduce uses pinned Host-USM rather than P2P, it works on both Linux and Windows.
3. **Strip before any upstream PR:**
   - Remove the rejected A/B kernels (`dsv41_ep4_ar_small_p2p_*`, `dsv41_ep4_ar_small_host_fp16_finish`,
     `dsv41_ep4_ar_small_host_bf16_finish`, `XE_EP_POSTED_FLAGS`), which account for most of the unused `.cl` diff.

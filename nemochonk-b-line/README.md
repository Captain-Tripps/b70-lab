# NemoChonk-Nano-95B-A7B on `b-line` (2x B70, Linux)

Tuning notes for `nxtlvlyt/b-line` (`v1.5.12`, commit `8ae57c1`) running `nemo-mxfp4-q8` (`nemochonk-mxfp4-v1`) with
the `nemochonk-dblaze2-v2` DFlash2 drafter (`hf-dflash2-v2-step4000`, `depth=5`, `tree=7(wide=5, temp=1.50)`) on two
Intel Arc Pro B70 cards on Ubuntu Linux.

Status: **staged** on branch `opt/dsa-fast-decode` (`69aa3c7`, 4 files, `+618 / -28` lines); upstream PR drafted, not
submitted yet.

## Run conditions

- Hardware: 2x Intel Arc Pro B70 (32 GB, BMG-G31, 32 Xe cores, 608 GB/s), EPYC 7402P host, 112 GB RAM, cards idle
  before each run.
- OS / toolchain: Ubuntu Linux (`xe` driver), Intel oneAPI DPC++ 2026.2, AOT `-device bmg`.
- Server flags: `--tp 2 --kv int4 --context 131072 --slots 1 --drafter 1 --lookup 0 --graphs 1 --warmup 1` (plus a
  262k smoke run at `--context 262144`).
- Harness: `temperature=0`, `seed=0`, warmed server, 3 reps per arm, zero extra environment variables on the final
  paired comparison.

## Results

### End-to-end (`--graphs 1`, base `8ae57c1` vs `69aa3c7`)

| Workload | Baseline | Optimized | Delta | Parity |
|---|---:|---:|---:|---|
| `long30k` decode (38k ctx) | 184.45 tok/s (14.58 ms/step) | **209.13 tok/s (12.86 ms/step)** | **+13.4% (-1.72 ms/step)** | SHA-256 `ada8311b1489`, accept 33.8% |
| `code` decode (short ctx) | 335.26 tok/s (11.77 ms/step) | **336.42 tok/s (11.73 ms/step)** | +0.35% (-0.04 ms/step) | SHA-256 `209779ead4e1`, accept 58.9% |
| `long30k` prefill | 6,342 - 6,358 tok/s | 6,333 - 6,344 tok/s | flat | identical |
| `code` prefill | 1,193 tok/s | 1,192 tok/s | flat | identical |

This cuts 60% of the 38k long-context decode penalty relative to short context (`+2.85 -> +1.13 ms/step`).

### 8-layer sparse DSA breakdown at 38k (`XEN_NEMO_AUDIT_DSA=1`, `--graphs 0`, `rows=6`)

| Stage | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| `idx_q` | 0.331 ms/step | **0.186 ms/step** | 1.78x |
| `scores` | 0.277 ms/step | 0.278 ms/step | 1.00x |
| `select` | 1.458 ms/step | **0.381 ms/step** | 3.83x |
| `attend` | 0.424 ms/step | **0.352 ms/step** | 1.21x |
| **Total 8L DSA** | **2.490 ms/step** | **1.198 ms/step** | **2.08x** |

### 262k context smoke test

Booted at `--context 262144` with the same flags, verified both `code` (`def merge_sorted`) and `long30k`
(`ZEBRA-7741`) answers, 148 decode steps median `11.79 ms` (p90 `13.59 ms`), prefill `6,394 tok/s`, clean shutdown.

## What changed

All five pieces are default on and gated behind opt-out env flags for isolated A/B checks:

1. **Multi-WG sparse decode top-k (`XEN_NEMO_FAST_SEL=1`)** - `k_select_tokens_d` launched 6 workgroups across 32 Xe
   cores, hit single-bank SLM atomic contention on `0.f` (`0x80000000u`) and shared IEEE-754 exponents, and ran
   uncoalesced stride-38 compaction twice. `select_tokens_fast_dec_128` spreads the work across 96 workgroups with a
   2-bank 11-bit SLM histogram plus register zero-score accumulation, coalesced sub-group-ordered candidate filtering,
   and 3x7-bit exact tie-breaking refinement.
2. **Fused ESIMD indexer LayerNorm + head-weight projection (`XEN_NEMO_FUSE_IDX_LN=1`)** - `k_layer_norm_and_idx_hw_esimd`
   merges `k_layer_norm_d` and the 24-WG scalar `hw` kernel into one ESIMD launch, reading `S.x` once into 24 GRFs and
   removing 8 launches a step.
3. **Sparse decode `nsplit=32` + register-cached reduction (`XEN_NEMO_DSA_DEC_NSPLIT`)** - sets `def_ns = sel ? 32 : 8`
   (raises sparse occupancy from 18.7% to 37.5% on 32 Xe cores while keeping `8` for dense short context), caches `m/l`
   in registers inside `NemoAttendI4DecS8RedK`, and sizes `S.dsa_partials` safely up to `nsplit=64`.
4. **Batched 8-layer INT4 KV compaction (`XEN_NEMO_BATCH_KV_CMP=1`) + fused shared `sqrelu` (`XEN_NEMO_FUSE_SHARED_SQRELU=1`)**
   - `k_compact_int4_kv_all_layers` replaces 8 per-layer launches on draft rollback/commit; `sqrelu` folds into
   `submit_card_moe_shared`.
5. **DFlash2 row-0 skip (`XEN_DFLASH_SKIP_ROW0=1`)** - `df_tree`, `df_select`, and `probs_of` never read anchor row 0
   of the final DFlash2 block; skips row 0 in `rms_norm_plain`, `lm_gemm`, `df_topk`, `dense_gemm`, and the D2H `keys`
   copy when `ns == 1 && rb > 1`.

## Tried and rejected

Tested on the same 2x B70 Linux setup and left out of the final commit:

- **10-bit `v2` select histogram** - did not beat the 2-bank 11-bit histogram with register zero-score accumulation.
- **`OneBarK` single-barrier reduction** - no win over the two-stage reduction.
- **Sparse decode `nsplit=64`** - worse than `nsplit=32` (extra reduction overhead outweighed occupancy).
- **`STREAMS_WG48`, `RMS_MOE_ESIMD`, `DENSE_ITEMS`, `LM_STREAM`** - flat or slower end-to-end under `--graphs 1`;
  dropped so the patch stays focused on the verified DSA and DFlash2 wins.

## Caveats

- Measured on 2x Arc Pro B70 on Ubuntu Linux only; 1x/4x B70, B60, and Windows were not tested.
- Throughput and parity were checked at `temperature=0` (greedy); model-card `temperature=1.0` sampling was not
  separately timed.

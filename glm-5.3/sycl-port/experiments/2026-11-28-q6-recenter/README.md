# Q6_K recentering as integer bit tricks, and where XMX can help decode (2026-11-28, live)

**Decode is 2.3% faster on short prompts and 2.1% faster near full context, with identical output. Live since
2026-11-28.**

The live 32-lane aligned Q6_K mat-vec (`mv_q6_al_kernel` in `src/kernels/cuda/glm_fast.dp.cpp`) subtracted 32 from
every unpacked byte with SYCLomatic's translation of CUDA's saturating subtract,
`dpct::vectorized_binary<sycl::char4>(q, 0x20202020, dpct::sub_sat())`. The unpacked 6-bit values are 0-63, so the
result always fits in a signed byte and the saturation never fires. The port already had the exact packed form in its
Pascal branch: `(q + 0x60606060) ^ 0x80808080`. Each byte stays below 256 during the add, so nothing carries into the
next byte, and the XOR restores the signed representation.

- Patch: [`q6-byte-recenter-patch.py`](q6-byte-recenter-patch.py) `<tree> <new tree>`. It adds the packed form behind
  `STRATA_GLM_Q6_PACKED_CENTER=1` and logs `glm Q6: packed recenter launch active` when it runs.
- Exactness: a host check matched every byte position and value (256 cases) plus 100,000 mixed words.
- Instructions: the isolated two-dot fixture ([`q6-byte-recenter-isa.cpp`](q6-byte-recenter-isa.cpp)) compiled for
  `bmg-g31` went from 129 to 58 SIMD instructions, 49 to 12 moves and 6 compares to 0, with the same two `dp4a` and the
  same memory messages ([counts](raw/q6-byte-recenter-isa.jsonl)).

## Results

Each A/B ran one executable (MD5 `1bf4dbc5`) with the switch off and on, in the order control, packed, packed,
control, on four fresh server starts with the live layer split, the two-draft minimum, the 0.75 cumulative cutoff and
`STRATA_GLM_MV_AL16=0`. The launch marker appeared only in the packed starts.

**Short prompts.** Two seeded copy-edit replays (temperature 0.2, 768-token cap), 400-token code and story probes
(temperature 0.7) and a greedy refactor, 10 requests a start.

| Workload | Control ms/tok | Packed ms/tok | Change |
|---|---:|---:|---:|
| Copy-edit, pooled | 20.443 | 20.001 | -2.17% |
| Code | 14.049 | 13.674 | -2.67% |
| Story | 21.319 | 20.839 | -2.25% |
| Greedy refactor | 14.809 | 14.412 | -2.68% |
| **All tokens** | **19.006** | **18.573** | **-2.28%** |

The two control starts gave 19.020 and 18.992 ms/tok and the packed starts 18.569 and 18.577. Wall time for the 10
requests went from 105.596 to 103.370 s (-2.11%). All 20 responses matched their case on content and reasoning
hashes, stop reason, and prompt, cache, completion, drafted and accepted counts.
[Per request](raw/q6-byte-recenter-results.jsonl).

**Near full context.** A saved copy-edit request padded with an excerpt of the GLM source to 125,845 input tokens,
768 tokens out, no cache hit.

| Metric | Control | Packed | Change |
|---|---:|---:|---:|
| Decode, ms/tok | 20.151 | 19.734 | -2.07% |
| Prompt, s | 58.951 | 59.010 | +0.10% |
| End to end, s | 74.716 | 74.458 | -0.35% |

All four runs matched on output, 768 tokens and 545 of 680 drafts accepted. Sampled peak VRAM was 28.69-29.99 GiB
a card in every arm. [Per run](raw/q6-long-results.jsonl).

**Deployment.** Live since 2026-11-28 ~23:28 CT as `rt-glm-dflash-q6recenter-20261128` with
`STRATA_GLM_Q6_PACKED_CENTER=1`. The deploy check replayed a copy-edit request and the story probe through
llama-swap: both matched the A/B's output and draft counts. The copy-edit request ran first after the reload at
21.11 ms/tok. Rerun warm, it gave 20.68-20.70 against 20.73-20.78 for the packed arms, with the same content and
reasoning. (On a prompt-cache hit the draft counts differ slightly, 368 of 661 accepted against 377 of 654 cold. The
output does not.)

**Not kept.** The same arithmetic in the multicolumn Q6_K loader (`DecW<14>`, 2 to 16 columns,
[`q6-multicolumn-patch.py`](q6-multicolumn-patch.py)) gave 18.590 -> 18.552 ms/tok (-0.20%) on the short suite. The
two control starts differed by 0.22%, and wall time was +0.12%. Outputs matched. Parked.
[Per request](raw/q6-mvc-recenter-results.jsonl).

## Where XMX can help decode

Decode is mostly one token at a time per card, and a matrix engine needs several rows that share weights.

**Routed experts.** A fixture on one card ([`iq2s-xmx-crossover.cpp`](iq2s-xmx-crossover.cpp)) timed the live IQ2_S
gate/up kernel against the fork's grouped XMX GEMM (dequantize to FP16 in registers, 8x16x16 tiles) for 8 experts,
`K = 4096`, 2,048 + 2,048 rows each, with every token sent to the same 8 experts.

| Tokens per expert | Vector us | XMX us |
|---:|---:|---:|
| 1 | 131.4 | 375.6 |
| 2 | 247.1 | 375.2 |
| 4 | 478.6 | 375.2 |
| 8 | 938.8 | 375.8 |
| 16 | 1,861.0 | 381.2 |
| 64 | 7,710.4 | 440.1 |

XMX first wins at 4 tokens per expert, and only when all 4 pick the same experts. A verify window holds the anchor
plus ~2.4 drafts, and with top-8 of 288 experts consecutive tokens share few. The pipelined window also runs a
window's tokens through each card one at a time: grouping them needs the batched window, which was measured at 46-57
against 21.7 ms/tok. So XMX does not fit the target's decode experts. [Raw](raw/iq2s-xmx-crossover.log).

**The DFlash2 drafter does fit.** It drafts a block of 8 positions in one pass, so every product has 7-8 columns over
dense weights: 5 layers of Q8_0 (4096 x 12288 FFN) and the Q6_K head (154,880 x 4096). In Maya's CUDA build these go
to the tensor cores (`mvc_mma_q8_0`, `mvc_mma_q4_K`; Q8_0 at 8 columns 2,312 -> 1,133 us on an RTX 3090). In the SYCL
port that path is a stub (`#if 0`), and `mma_arch()` / `mma_ok()` always decline. The load-time probe that picks the
head's kernel reports 2.82 ms on "dp4a" and 2.82 on "tensor cores": both runs were the dp4a kernel.

| Drafter, per round (card 3) | Measured | Bytes | Of the card's ~600 GB/s |
|---|---:|---:|---:|
| Q8_0 layers at 8 columns (`mvc_launch<8>`, 31 launches) | ~3.44 ms | ~1.07 GB | ~51% |
| Q6_K head at 7 columns (`mvc_launch<14>`) | 2.75-2.82 ms | ~0.52 GB | ~31% |
| The drafter's other kernels (~69 launches) | ~0.77 ms | | |
| **Draft, served copy-edit (`STRATA_GLM_DFLASH_PROF`)** | **12.7-12.8 ms** | | of a ~49 ms round |

Kernel times are from four PTI-profiled rounds ([summary](raw/fourcard-summary.json), parser
[`pti-round-summary.py`](pti-round-summary.py)). PTI stretches the timeline, so only the kernel durations are used.
Both products run well below the memory's speed, so a matrix-engine path for them could pay off. Two things bound it:
- the fork's grouped XMX GEMM above is far from the memory's speed at small M (375 us for ~42 MB), so the kernel has
  to be written for 8 columns, not borrowed;
- int8 XMX was already rejected for the prompt experts because a per-block scale forces a float apply after every
  matrix op ([Rejected](../../#rejected)); Q8_0 has a scale every 32 values.

A kernel written for 8 columns was measured the next day: 540-580 GB/s on the layer products, 1.6-2.6x the engine's
kernel, despite the float apply ([2026-11-29](../2026-11-29-drafter-xmx/)). (The row above was ~3.85 ms at ~46% in the
first version of this table; the launch-level split of the same trace gives 3.44 ms for the 8-column launches.)

Drafts are verified by the target, so a drafter kernel that rounds differently cannot change the output, only the
acceptance rate. The ~5 ms between the drafter's kernel time and its served draft time is not explained yet.

## Cold prompt read at 127,546 tokens

Phase share of each card's recorded stream time ([raw](raw/fourcard-prefill.txt)):

| Phase | Share | On XMX already |
|---|---:|---|
| Resident experts (`moe_resident`) | 41.1-51.4% | yes (ESIMD grouped GEMM, 64-wide tiles) |
| Attention (`dsa_attn`) | 15.6-23.0% | yes (`maya_attn_xmx`, FP16) |
| KDA projections (`kda_proj`) | 7.4-10.1% | partly: Q6_K / Q8_0 weights through oneMKL FP16; the BF16 low-rank and gate products widen to FP32 and run an FP32 GEMM |
| Indexer (`dsa_index`) | 4.0-5.9% | yes (`STRATA_GLM_DSA_XMX=1`) |
| KDA recurrence (`kda_rec`) | 4.1-5.5% | no (a scan, not a GEMM) |

The prompt path's big products already use XMX. The FP32 GEMMs in `sgemm_bf16` (KDA `f_a`, `g_a`, `beta`, `f_b`,
`g_b`, the indexer's key / gate / weight products, the router) are the ones that do not. Their share is not split out
of the phases yet.

## Not in this folder

The A/B runners read a local fixture of a book's copy-edit requests, so they and the per-request text stay off the
repo. The results above are hashes, token counts and timings only.

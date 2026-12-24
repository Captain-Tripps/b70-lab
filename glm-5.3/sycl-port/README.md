# GLM-5.3-Flash: Project Maya's engine ported to SYCL (4x B70, Windows)

A port of [Project Maya](https://github.com/mw00/project-maya)'s GLM-5.3-Flash engine (CUDA/HIP) to SYCL / Level Zero,
running natively on Windows 11 across four Arc Pro B70s. Same model file as the llama.cpp setup in
[../README.md](../README.md) (Maya-M: IQ2_S / IQ3_XXS / IQ3_S experts, Q6_K / Q8_0 dense, MTP block), all experts
resident in VRAM, 128k context.

- Base: Project Maya v1.1.44 @ `5d20b0e8` (MIT), converted with SYCLomatic (daily build 2026-09-28 for the two files
  dpct 2025.1 crashed on), built with icpx 2026.0 (JIT, `-fsycl`), oneMKL for the dense GEMMs, and the llama.cpp
  SYCL fork's grouped XMX GEMM for the prompt path's experts.
- Status (2026-11-29): **live** (served through llama-swap every day since 2026-11-01), with DFlash2 block drafting since 2026-11-28 ([below](#dflash2-block-drafter-2026-11-28)) the IQ3_XXS down fix since the same evening ([below](#iq3_xxs-expert-down-2026-11-28)) the Q6_K recentering fix since late that night ([below](#q6_k-recentering-and-xmx-for-decode-2026-11-28)) and the drafter's XMX kernel since 2026-11-29 ([below](#an-xmx-kernel-for-the-drafter-2026-11-29-live)). The live engine config,
  redacted, is [`configs/glm-maya-sycl-128k.json`](configs/glm-maya-sycl-128k.json); what changed since the first
  build is under [Live changes since 2026-11-12](#live-changes-since-2026-11-12).
- Work: 2026-10-31 to 2026-11-01, 36 numbered fix rounds (`tools/maya_fixups*.py`), prepared with AI assistance.

**Building it yourself:** [`recipe/RECIPE.md`](recipe/RECIPE.md) - one script (`recipe/setup.cmd`) from an empty
folder to a served engine, plus what is tuned to this machine. Run from empty on 2026-11-16; logits byte for byte the
same as the live engine.

## Next optimization work

[Agent handoff and ranked leads — 2026-11-09](LEADS-2026-11-09.md) and
[2026-11-10 screens](experiments/2026-11-10-screening/): the first profiling, DSA-variant and sub-batch results.
The sub-batch setting showed a timing improvement but [further validation](experiments/2026-11-10-sub768-validation/) found repeatable 32k numerical differences; no live setting changed.
A [numerical diagnosis](experiments/2026-11-10-sub768-diagnosis/) traced early differences and tested a targeted intervention.
A [selective-batching screen](experiments/2026-11-10-selective-sub-batches/) did not establish a useful gain.
A [partial prompt-memo pilot](experiments/2026-11-10-prompt-memo-screen/) measured CPU savings but no established served follow-up gain.
A [slot-storage screen](experiments/2026-11-10-slot-storage-screen/) found a promising RAM-backed follow-up option requiring more validation.
[Multi-depth RAM-slot validation](experiments/2026-11-11-slot-validation/) includes 8k–130k, multi-chat and an image case; a subsequent [mixed soak](experiments/2026-11-11-slot-soak/) failed with a driver crash also seen with disk slots.
[Branch-preservation prototype](experiments/2026-11-12-slot-branches/) cut one edited-branch revisit from 8.273 to 0.190 s at 8k and from 102.200 to 0.870 s at 115k, with matching outputs; broader validation remains incomplete and it is not live.
[Broader branch tests](experiments/2026-11-12-branch-broad/) compared tool calls, distinct images, truncation, a 1 GiB cache cap and an unrelated conversation under slot pressure; paired outputs matched, with fairness and memory limitations documented.
An [IQ2_S weight-reorder prototype](experiments/2026-11-11-weight-reorder/) passed a GPU parity fixture but was slower at the tested shape.
The follow-up [resident-expert profile](experiments/2026-11-10-resident-profile/) separates the dominant grouped
gate/up and down spans from row gathers.
The [grouped XMX profile](experiments/2026-11-10-xmx-profile/) further splits tile copy, activation packing and
matrix spans and records tile occupancy.
The first [16-row tile screen](experiments/2026-11-10-bn16-screen/) increased occupancy but was slower and was
rejected at screening.
The [64-row screen](experiments/2026-11-10-bn64-screen/) made fewer tiles but was also slower, with more padding.
The [48-row screen](experiments/2026-11-10-bn48-screen/) showed no established speedup in its small sample.

From 2026-11-12 on, every screen, measurement and promotion is logged as a dated update at the top of
[LEADS-2026-11-09.md](LEADS-2026-11-09.md), newest first, with a link to its experiment folder.

### Live changes since 2026-11-12

Each passed a mixed server soak before it went live.

| Date | Change | Effect | Record |
|---|---|---|---|
| 2026-11-13 | `--prefill 1536` + `STRATA_GLM_CKPT_EVERY=65536` | cold 45.8k / 115k read 42.0 / 103.7 -> 32.4 / 82.2 s | [1536 chunks](experiments/2026-11-13-prefill-chunk-1536/) |
| 2026-11-14 | Aligned-load Q6_K mat-vec | +3.5% decode on code, bit-exact | [Q6_K GEMV](experiments/2026-11-14-q6k-aligned-gemv/) |
| 2026-11-16 | ESIMD grouped expert GEMM (llama.cpp#31428) + IQ2_S loader (L12) | cold 45.8k / 115k -22% | [ESIMD GEMM](experiments/2026-11-15-esimd-grouped-gemm/) |
| 2026-11-16 | XMX prompt indexer, `STRATA_GLM_DSA_XMX=1` (L5) | cold 115k -5.3% | [XMX indexer](experiments/2026-11-16-indexer-xmx/) |
| 2026-11-16 | 64-wide ESIMD tiles (L14) | cold 115k -9.3%, logits byte for byte | [tile sweep](experiments/2026-11-16-esimd-tile-sweep/) |
| 2026-11-19 | 16-lane aligned Q6_K mat-vec (`STRATA_GLM_MV_AL16=1`) | +0.5-0.7% decode; turned off again 2026-11-28 | [STATUS](../../STATUS.md) |
| 2026-11-28 | DFlash2 drafter + pipelined verify window, split 13,24,35 (in place of MTP) | served +8%, code +22%, story -4% | [below](#dflash2-block-drafter-2026-11-28) |
| 2026-11-28 | `STRATA_GLM_MV_AL16=0` | CLI -7% ms/tok, exact | [below](#dflash2-block-drafter-2026-11-28) |
| 2026-11-28 | `STRATA_GLM_DFLASH_MIN=2` | Served 49.29 to 51.14 tok/s (+3.75%), story +4.8% | [Two-draft minimum](#dflash2-two-draft-minimum-2026-11-28) |
| 2026-11-28 | `STRATA_GLM_DFLASH_CUM=0.75` | Served +0.89% on short prompts, +4.37% at 7,933 input tokens, +1.98% at 30,786 | [Cutoff and trace](#dflash2-cumulative-cutoff-and-verify-trace-2026-11-28) |
| 2026-11-28 | IQ3_XXS expert down: sign expansion as integer bit tricks (the fixups16 form) | served copy-edit decode -2.1%, outputs identical | [IQ3_XXS down](experiments/2026-11-28-iq3xxs-down/) |
| 2026-11-28 | Q6_K mat-vec recentering as integer bit tricks (`STRATA_GLM_Q6_PACKED_CENTER=1`) | decode -2.3% short, -2.1% at 125,845 input tokens, outputs identical | [Q6_K recentering](experiments/2026-11-28-q6-recenter/) |
| 2026-11-29 | The DFlash2 drafter's Q8_0 products on XMX (`STRATA_GLM_DFLASH_XMX=1`) | served copy-edit decode -1.35%, outputs identical | [drafter XMX](experiments/2026-11-29-drafter-xmx/) |
| 2026-12-23 | Linux only: row limit of the grouped expert GEMM lifted (`STRATA_GLM_ROWS_ANY=1`), `--prefill 2048` | ordinary text 78k 37.6-38.4 -> 35.5 s, repeatable byte for byte, decode the same | [row limit](experiments/2026-12-23-row-limit-2048-linux/) |

Now (CLI, cold, speculation off): 8k code 6.6 s, 32k 16.7 s, 115k 53.2-54.0 s; cold 45.8k through the proxy 21.5 s.
Rejected the same week: dense projections on the ESIMD kernel (L13), tail skip (L15), 2048+ prompt chunks and the
hand-off copy (L16) ([chunk sweep and profile](experiments/2026-11-16-chunk-sweep-and-profile/)).

## Result

**Official, 2026-11-29** ([details](experiments/2026-11-29-official-depth/)): the live config served through llama-swap,
book prose under an editor-in-chief instruction, 1,024 tokens out, two runs an arm, every prompt read cold.

| Input tokens | Prompt read, tok/s | Drafted decode (DFlash2), tok/s | Plain decode, tok/s |
|---:|---:|---:|---:|
| 32,760 | 2,082 | 46.6 | 28.4 |
| 65,527 | 2,165 | 45.8 | 27.4 |
| 126,991 | 2,099 | 41.0 | 25.6 |

EIC copy-edit requests (~3k in): 52.5 tok/s drafted. The first port's numbers, against the llama.cpp fork it replaced:

| | llama.cpp SYCL fork (`g10`, the previous live entry) | This port |
|---|---|---|
| Decode, short prompt (MTP) | 24-25 tok/s | **45.5-45.8 tok/s** (768-token runs), peaks of 49 served |
| Decode at 8k deep | 24.7 | 39-40 |
| Decode at 100k deep | - | 26.5 |
| Prompt read, 8k | 309 tok/s | **966-996 tok/s** |
| Prompt read, 100k | - | ~1,180 tok/s (85 s) |
| Real coding session (24k prompt + 4k thinking) | - | ~36 tok/s decode, ~1,040 tok/s prompt |

Answers checked: greedy output matches the token path run to run (tokens SAME after every decode change below);
against llama.cpp on the same GGUF the first tokens match and later ones differ at numeric near-ties (fp16 XMX / bf16
vs llama.cpp's q8 dot products). Teacher-forced KL on 64 rows vs llama.cpp top-20: 0.098-0.106, top-1 53-54 of 64,
for both this port's paths.

## How the decode got from 24 to 46

Decode is a 2-stage pipeline: cards 0,1 (the head) run position q+3 on the MTP draft while cards 2,3 (the tail) run
q+2. A step costs about (all four cards' GPU time + draft + hops) / 2, so after the host stopped being the long pole,
only less GPU work per card helped.

| Step | Decode (768-token MTP run) | What changed |
|---|---|---|
| First real tokens, 1 card, syncs everywhere | 2.3-4.3 | fixups 6-11: the port runs at all (see the Windows rules below) |
| 4 cards, layer split | 24.3 | ties llama.cpp |
| fixups16: IQ2_S / IQ3_S sign expansion as integer bit tricks | 24.9 | expert gate/up 183 -> 129 us a layer, bit-exact |
| fixups21: safe blocking card hop | 28.6 | |
| fixups24: Level Zero v1 adapter, overlapped card hop | 37.1-38.1 | the v2 adapter deadlocks (below) |
| fixups25: card hop as a device-side barrier, not a host task | 38.7-39.3 | |
| fixups26: tail and head cards enqueued from two threads | 42.0-42.3 | |
| fixups32: per-thread `getenv` cache | 42.5-43.0 | 70% of host samples sat in the CRT's getenv lock |
| fixups34: shared expert's down projection as its own mat-vec | 44.4-44.7 | it straggled as a fused extra grid row |
| fixups35: MTP draft over the auto draft vocabulary in split decode | 45.5-45.6 | draft 2.66 -> 2.23 ms, acceptance unchanged |
| `STRATA_GLM_RESIDENT_SKIP=1` (pool complete on every card) | 45.75 | skips no-op fetch/wait launches |

Prompt read: token by token ~21 tok/s -> batched prefill on the fork's grouped XMX GEMM 712 -> immediate command lists
on v1 711 -> layer split 13,24,35 instead of auto 741 -> **fixups29: prompt (DSA) attention on the XMX engines**
(new `joint_matrix` kernel, fp16 operands, F32 accumulate + online softmax; 97.6 -> 28.0 ms in the bench) **996**.

## Level Zero on Windows: rules found the hard way (B70, driver 32.0.101.8976)

These cost most of the two days. Each one has a standalone reproducer in `kbench/` or is described in the fix round.

1. **A running kernel never sees a host thread's store to `malloc_host` or shared memory** - not with `volatile`,
   atomic or acquire loads. A copy-engine memcpy into *device* memory from a second queue is seen at once, even with
   every core spinning. Fix: device mirrors for anything a kernel spins on (fixups 8, 9).
2. **`volatile` device spin loads can be served from the non-coherent L1.** Use `sycl::atomic_ref` loads (device scope
   for device words, system scope for host words) and release stores (fixups7).
3. **A USM host<->device copy queued behind a running kernel blocks every other host<->device copy in the context**
   until that kernel ends (any size, either direction, copy engine on or off). Token readbacks and card hops became
   one-thread kernels writing pinned memory (fixups 11, 12).
4. **A pending `host_task` in an in-order queue blocks the submitting thread on every later submit** (280-950 us per
   kernel). A "host task waits for the other card" overlap does not overlap anything (fixups25, `kbench/bench_hop2.cpp`).
5. **Cross-device `ext_oneapi_submit_barrier` aborts on the v2 adapter** (default) even in one shared context; it works
   on the v1 adapter at ~18 us a submit (fixups 13, 25).
6. **The v2 adapter deadlocks under kernel launches from two threads** (both inside
   `zeCommandListAppendLaunchKernelWithArguments`, blocked on driver locks; cf. intel/compute-runtime#1034). The port
   sets `SYCL_UR_USE_LEVEL_ZERO_V2=0` and `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` at static init (fixups 24, 27): 16/16
   long runs clean. v1's default batched lists cost prompt read 14%.
7. **SYCL graph replay on v1 + immediate lists is not ordered against later work on the same in-order queue.** Back-to-
   back layer graphs overlapped and their grid barriers deadlocked; a barrier after each replay fixes it but is slower
   (see rejected).
8. **Every dependent kernel costs ~7 us of GPU time** on an in-order queue (v1 or v2; `kbench/bench_gap.cpp`). At
   ~180 kernels a token a card that is ~1.3 ms a card; fusion is the structural lever.

SYCLomatic output that compiled but was wrong at run time:

- `cudaFreeHost` became a bare CRT `free()` on `sycl::malloc_host` memory: Windows heap corruption (`0xC0000374`) (fixups6).
- dpct's `device.hpp` gated the free-memory query on `__SYCL_COMPILER_VERSION`, which icpx 2026 no longer defines:
  free memory always 0 (fixups6).
- `get_major_version()` parses the Level Zero IP version (>= 7) and every launcher picked a tensor-core arm the port
  had stubbed (fixups5).
- CUDA's default stream maps to the device's own in-order queue; members defaulting to it were destroyed at
  teardown, and every later free on that queue crashed at exit (fixups 30, 31).
- oneMKL `gemm_batch` rejects cuBLAS's interleaved head strides (status 999 every layer): one gemm a head (fixups14).
- `getenv` in hot loops (debug hooks, per-launch env checks) serialized four threads on the CRT lock (fixups32).

### DFlash2 block drafter (2026-11-28)

Maya upstream added DFlash2 block drafting for GLM with a pipelined verify window (project-maya PR #106). Its code was
compiled into this port but had never run. The drafter is
[incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2), converted to a Q8_0 GGUF
(1.25 GB) with beellama.cpp's `convert_hf_to_gguf.py --target-model-dir <GLM config + tokenizer> --outtype q8_0`.
Maya loads it on the last card: 5 layers, reading trunk layers 6, 15, 25, 34 and 43. The switch is
`STRATA_GLM_DFLASH=<gguf>`, and then the MTP block is not loaded.

Out of the box it was 2.3-2.8 s a token and its tokens left plain decode after 52. What it took:

| Fix | Switch | Why |
|---|---|---|
| The window's parts (all but the tail) on queues in a SYCL context of their own card; hops by a host-memory flag and a device spin | `STRATA_GLM_WIN_QCTX=1` | the window's per-part threads all launched into the one shared Windows context |
| The drafter's feature capture copied row by row | (built in with `WIN_QCTX`) | the 2D device-to-host copy into the drafter's staging never finished on a per-card queue: the spin hops hung |
| The tail hop host-waits only the window's first token, spins for the drafts | `STRATA_GLM_WQ_TAIL_HOST=2` | a spinning kernel on the tail card delayed the drafter (draft 35 -> 14.8 ms a round) |
| Recurrent (KDA) state replayed layer by layer at commit | `STRATA_GLM_WIN_REPLAY=0` | the batched replay changed rounding: tokens left plain decode after ~52 |
| Layer split 13,24,35 (one layer more on the last card) | `--layer-split` | card 0 set the per-draft step; this split hurts MTP, so it is DFlash only. Other shifts ran out of VRAM |

Results (tokens identical to plain decode in every pair, greedy and sampled with a seed):

| Run | MTP (before) | DFlash2 |
|---|---|---|
| Served, 4 prompts x 2 reps, temp 0.7, overall | 44.9 tok/s | 48.6 |
| Served: code / refactor / explain / story | 50 / 46.4 / 43.8 / 41.0 | 61 / 52.5 / 48.3 / 39.2 |
| CLI greedy code, 256 tokens | 21.24 ms/tok | ~19.2 |
| CLI greedy raw-source prose | 21.3 ms/tok | 26.7 |

DFlash wins on code and loses a little on story prose: the drafter's confidence is calibrated (0.80 -> ~75% kept),
prose is just harder to draft. A round is the anchor (~35 ms through 4 cards) plus ~9.8 ms a draft, the slowest
card's per-token time.

Then, same day: a device timeline (PTI) showed GLM decode is bound by kernel compute, not launches. Timed in the
engine on the real weights, the 16-lane aligned Q6_K mat-vec of 2026-11-19 was the slowest variant (q/k/v 220 us vs
176 for the 32-lane aligned kernel and 196 for production), although a stand-alone bench had it ahead. With
`STRATA_GLM_MV_AL16=0`: CLI code 18.96 / 19.18 -> 17.61 / 17.67 ms/tok, prose 26.80 -> 24.80, exact; served code
66-71 tok/s, story 38.5-44.9.

Tried and not kept: `--spec-min-p` 0.5-0.7 (greedy prose up to -7% ms/tok, flat when served: 52.2 / 52.4 vs 52.4 /
52.5 tok/s), a BF16 drafter (same acceptance, +3 ms a draft), MTP for the first draft + DFlash for the rest (~25
ms/tok on prose by arithmetic, MTP does 21.3), and verifying the drafts as a batch behind a pipelined anchor (~30%
slower by arithmetic, see the next section).

### Tensor parallel and the batched window (2026-11-28)

A probe estimated tensor parallel 2 x pipeline 2 at +25-40%. The exact version was built and measured.

- Rows only: each card of a pair computes its half of every GEMV's output rows from the full input, so every output
  value is computed by one card with the single-card arithmetic. Experts keep half the gate / up rows and half the
  down rows. After each sliced step a fused kernel swaps the halves through host memory (one work-group packs its
  half, sets a flag, spins, unpacks the peer's half). About 110 swaps a token for 23 layers. Attention state and
  routing are replicated.
- Plain decode, pair on cards 0 + 1 for layers 0-22, layers 23-44 split over cards 2 and 3: **bit-exact for 256
  tokens, 32.20 -> 29.43 ms/tok (-8.6%)**.
- The verify window on a pair has to be batched (all window tokens through a layer at once), and that is where it
  ends:

| Run (DFlash, raw-source prose, 256 tokens, all exact) | ms/tok | verify a round |
|---|---|---|
| Batched window, split 13,24,35 | 56.68 | 92.75 ms (2.47 tokens) |
| Batched window, TP pair + 2 parts | 46.08 | 87.20 ms |
| Pipelined window (live) | 21.72 | 32.46 ms (2.2 tokens) |

- A batched window gets no batching gain on this model: ~0.67-0.77 ms a token-layer, the same as or more than a lone
  token (0.65-0.73). With top-8 of 288 experts a window's tokens share few experts, so expert work grows about
  linearly with the window, and the four stages run one after another. Running the experts token by token
  (`STRATA_GLM_WIN_BATCH=0`) is faster (72.7 vs 92.6 ms a window) but still far from pipelined (~32).
- The pipelined window overlaps the four cards, and a TP pair would turn two of them into one long stage: slower than
  today. TP is parked. The same gate holds for TP 4.
- Later the same day it was built and measured anyway (test builds, not published): two pairs, cards 0 + 1 for
  layers 0-22 and cards 2 + 3 for layers 23-44, with the pipelined window running across the two pairs
  (`STRATA_GLM_WIN_PIPE=1`). Every run was exact (256 tokens, same tokens as the live split):

| Run (t200 prompt, greedy, 256 tokens) | ms/tok |
|---|---:|
| Plain decode, live 4-card split | 32.26 |
| Plain decode, two pairs, rows only | 26.23 |
| Plain decode, two pairs, attention also split by heads (`STRATA_GLM_TP_HEADS=1`) | 24.98 |
| DFlash2, live 4-part pipelined window | 19.64-19.84 |
| DFlash2, pipelined window over the two pairs | 24.76 |
| DFlash2, same, DSA attention split by heads | 24.66 |

  Plain decode gets 23% faster, but drafted decode is ~25% slower. A pair is only ~1.3x one card, and two such stages
  do less than four overlapped ones. TP stays parked for the served path.

### IQ3_XXS expert down (2026-11-28)

fixups16 gave IQ2_S and IQ3_S their sign expansion as integer bit tricks; IQ3_XXS, the down projection's format on
layers 13-44, kept SYCLomatic's byte-vector compare + subtract. With the same trick (exact, proven over all 131,072
sign / grid cases), the IQ3_XXS down kernel went from 93-97 to 65-68 us a layer. On real copy-edit requests served
through the live launcher, decode went from 20.40-20.43 to 19.97-20.00 ms/tok (-2.1%), and all 24 responses were
identical across arms and passes. Live since 2026-11-28. Patch, proof, harness and per-request numbers:
[experiments/2026-11-28-iq3xxs-down](experiments/2026-11-28-iq3xxs-down/).

The prompt path's light IQ3_XXS helpers (`dwm<18>`, `dec_sub<18>`) are not on Maya-M's run path: every routed layer
has IQ2_S gate/up, and the light dispatcher takes only types 16, 18 and 19. Folding the sign parity in the grouped
ESIMD IQ3_XXS loader instead matched all 20 responses over four bracketed starts, but prompt time moved only from
2,701 to 2,692 ms (-0.34%) and a full copy-edit request took 39.17 s against 39.10. Parked.

### DFlash2 two-draft minimum (2026-11-28)

`STRATA_GLM_DFLASH_MIN=2` is live. DFlash2 offers its first two drafts to the target even if their selector
confidence is below 0.8. The same cutoff applies to later drafts. The target still verifies every draft.

Served A/B through llama-swap on 4x Arc Pro B70, Windows 11, driver `32.0.101.9175`. Both arms used the
`rt-glm-dflash-20261128` build (SHA-256 `6c14f8848908a9e746a2f7b9e978d046c3504291ff9e9bd37093f7c0d60d52fc`),
the Q8_0 drafter, `STRATA_GLM_MV_AL16=0`, split `13,24,35`, and `--spec-min-p 0.8`. One request at a time
against the already-loaded engine. Five short prompts, seeds 12 and 13, temperature 0.7, top-p 0.95, thinking
off, up to 400 generated tokens. The A/B used the old engine default and the per-request
`"strata_tune":{"spec_n_min":2}` override.

| Workload | Minimum 0, tok/s | Minimum 2, tok/s | Change |
|---|---:|---:|---:|
| Code generation | 64.89 | 65.05 | +0.3% |
| Refactor | 57.23 | 59.67 | +4.3% |
| Explanation | 51.36 | 53.28 | +3.7% |
| Story (two prompts) | 41.69 | 43.70 | +4.8% |
| All five prompts | 49.29 | 51.14 | +3.75% |

Rates use total streamed decode tokens divided by total decode time, excluding the first token of each request.
Nine of ten pairs improved. Story pairs gained 2.2% to 6.7% and code pairs moved -0.8% to +1.4%. All ten pairs
matched on served response text, token count and stop reason. Greedy code and story also matched plain decode
at 192 tokens each. These runs cover short-context decode.

After the GLM worker restarted, the lighthouse prompt at seed 11 ran at 45.11 tok/s with the new default,
45.04 with the explicit minimum of two and 43.32 with the explicit minimum of zero. The default and the
explicit minimum of two both offered 558 drafts and kept 196. All three responses matched.

A follow-up screen at seed 14 used code, explanation and two story prompts. Minimums of one, two, three and
four gave 51.08, 51.70, 50.67 and 49.11 tok/s, respectively. Two led on all four prompts, with matching output
across all arms.

Two longer prompts from the GLM lab notes also matched at seed 14. At 9,213 and 18,098 input tokens, decode
went from 42.00 to 45.44 tok/s and from 37.76 to 38.35 tok/s, respectively. Each pair has one served run per
arm. The first request read the prompt cold and the second reused it, so the comparison uses decode time only.

With the minimum of two in both arms, `spec_cum=0.75` improved all eight pairs across four short prompts
and seeds 15 and 16. It raised aggregate decode from 50.75 to 51.20 tok/s (+0.89%), with gains of 0.48%
and 1.29% on the two seeds. It offered 3,433 drafts (down from 4,046) and kept 1,808 (down from 1,830).
All eight responses matched. Requests can override the cutoff with `spec_cum` under `strata_tune`. Lowering
`spec_min_p` to 0.65 at seed 15 gave 50.06 tok/s against the two-draft baseline of 51.11.

### DFlash2 cumulative cutoff and verify trace (2026-11-28)

`STRATA_GLM_DFLASH_CUM=0.75` is live with the two-draft minimum. From the third draft onward, the window
stops at the first draft where the product of selector confidences falls below 0.75.

The cumulative cutoff at `spec_cum=0.75` gained 3.20% across four longer-prompt pairs with the live two-draft
minimum. Same 4x B70 build and serving settings as above, seeds 21 and 22, 400 generated tokens per request.
The prompts used the lab notes at `eae0318`. Arm order was reversed on the second seed. Rates exclude prefill,
which was cold on the first run at each prompt length and cached on the remaining runs.

| Input tokens | Minimum only, tok/s | Cumulative cutoff, tok/s | Change |
|---|---:|---:|---:|
| 7,933 | 42.16 | 44.00 | +4.37% |
| 30,786 | 44.64 | 45.52 | +1.98% |
| Pooled | 43.36 | 44.75 | +3.20% |

Every sampled pair produced the same response text, token count and stop reason. Individual gains ranged
from 0.56% to 6.33%.

After the GLM worker restarted, the lighthouse prompt at seed 11 ran at 45.54 tok/s with the default,
45.48 with an explicit cutoff of 0.75 and 44.38 with the cutoff off. The default and explicit cutoff both
offered 457 drafts and kept 192, against 558 offered and 196 kept with the cutoff off. All three responses matched.

The live executable also ran on an isolated serving port with `STRATA_GLM_DFLASH_STATS` and
`STRATA_GLM_DFLASH_TL`. A separate pass with `STRATA_GLM_WQ_TIME=1` recorded the first card's layer span.
Code and story were run at seeds 11 and 12, with a stage-timed pass for seed 11.

| Workload | Accepted drafts per round, no cutoff | Median draft ready, no cutoff | Median first pick, no cutoff | Card 0 layer span, seed 11 |
|---|---:|---:|---:|---:|
| Code | 3.01 | 9.33-10.97 ms | 33.09-33.21 ms | 8.36 ms |
| Story | 0.90 | 12.71-12.85 ms | 32.72-32.73 ms | 8.14 ms |

With the cutoff, the four short-prompt traces offered 740 drafts that went unaccepted, down from 993.
The first pick stayed near 33 ms and the median interval between picks was 8.37-9.41 ms across live arms.
The stage markers changed throughput by less than 1.4% on the two checked prompts and preserved the output.
The timer's tail rows-in counter wrapped. The table uses the card 0 span and host timestamps.

A separate diagnostic build sampled the existing host-memory hop flags immediately before each cancel.
Its seed 11 outputs matched the production-build traces and its throughput was within 0.6%.
With the cutoff enabled, 53 of 70 rejected code drafts and 255 of 265 rejected story drafts had already
crossed card 0. Only 8 code and 7 story drafts had crossed card 2. On story, the cutoff reduced the number
of rejected drafts that crossed card 0 from 289 to 255. These are completed hops at the cancel snapshot.

The adaptive cap test used one diagnostic binary for both arms with `spec_cum=0.75`. With
`STRATA_GLM_DFLASH_ADAPTIVE=1`, the next block caps at three drafts after two rounds that each accept at
most one. The full trained width returns after a round accepts two or more. Each arm used its own server
start and ran the same four short prompts at seeds 11 and 12 in reverse order.

| Workload | Fixed width, tok/s | Adaptive, tok/s | Change |
|---|---:|---:|---:|
| Code generation | 66.51 | 66.76 | +0.37% |
| Refactor | 59.77 | 59.59 | -0.30% |
| Explanation | 54.29 | 54.68 | +0.71% |
| Story | 45.01 | 45.78 | +1.71% |
| Pooled | 54.81 | 55.26 | +0.81% |

Seven of eight adaptive pairs improved and all responses matched. The adaptive result covers only the
short-prompt test and a single server start per arm.

### Q6_K rows per subgroup (2026-11-28)

Keep the shape-based dispatch for one-column Q6_K. Forcing two rows per subgroup tied it and forcing four
slowed all eight sampled cases. The 32-lane subgroup stayed fixed in all arms (`STRATA_GLM_MV_AL16=0`).

Served on an isolated port with 4x Arc Pro B70, Windows 11, driver `32.0.101.9175`, and the
`rt-glm-dflash-20261128` build above. Each start used the live config with the two-draft minimum. The only
engine setting varied was `STRATA_GLM_MV_AL`. Each arm ran code, refactor, explanation and story at seeds 11
and 12, temperature 0.7, top-p 0.95, thinking off, up to 400 tokens. Rates use the summed streamed decode
time and exclude the first token.

| Dispatch | Served tok/s | Change |
|---|---:|---:|
| Automatic (two starts pooled) | 54.26 | Baseline |
| `STRATA_GLM_MV_AL=2` | 54.23 | -0.04% |
| `STRATA_GLM_MV_AL=4` | 53.21 | -1.93% |

The automatic starts gave 54.19 and 54.33 tok/s. Forced two stayed within 0.5% of the matched automatic result
on each sampled case. Forced four lost 1.77% to 2.07%. All four arms matched on response text, token counts
and stop reasons across the eight sampled cases and the two 192-token greedy checks (code and story).

### Card 0 dense mat-vec profile (2026-11-28)

Card 0 spent about 55% of its recorded kernel time in dense mat-vec, compared with about 25% for routed
expert gate/up and down combined. The isolated test build used the live layer split, 32-lane Q6_K,
two-draft minimum, and cumulative cutoff of 0.75. Intel PTI captured four DFlash2 rounds each on code and
story at seed 11. Code logged 75.77 ms of dense mat-vec and 34.14 ms of expert products. Story logged
57.08 ms and 25.66 ms, respectively.

PTI preserved both responses. It lowered served speed from 69.61 to 27.42 tok/s on code and from 45.40 to
25.82 on story. These profiles rank the recorded kernels. A separate served A/B measured the proposed
kernel change with PTI off.

The test fixed the input width at 4,096 for eligible aligned two-row Q6_K launches. It precomputed the
row bases with 32-bit offsets and kept the same weights, dot products and reduction order. Each arm used
the same test binary with `STRATA_GLM_Q6_FIXED4096` as the only engine switch. Four short prompts, seeds 11
and 12, temperature 0.7, up to 400 tokens, reversed order on the second server start.

| Workload | Control, tok/s | Fixed 4,096, tok/s | Change |
|---|---:|---:|---:|
| Code generation | 65.46 | 66.51 | +1.60% |
| Refactor | 59.85 | 59.64 | -0.35% |
| Explanation | 54.65 | 54.39 | -0.47% |
| Story | 45.18 | 44.97 | -0.46% |
| Pooled | 54.78 | 54.80 | +0.04% |

Only code at seed 11 improved (+3.56%). The other seven sampled pairs lost 0.18% to 0.67%. All eight
sampled and both 192-token greedy pairs matched on output, token count, stop reason and draft counts.
The specialization is parked.

A second test packed card 0's KDA Q/K/V weights into separate low-bit, high-bit, scale and delta arrays.
The corrected build used those copies in the pipelined verify fast path. It kept the original weights
for prefill and added 787.5 MiB across ten layers. Served short-prompt decode was 54.78 to 55.04 tok/s
(+0.48%), with all eight pairs faster. At 127,547 input tokens, decode went from 35.31 to 35.40 tok/s and
card 0 finished prefill with about 2.1 GB free, versus 3.1 GB in control. All eleven sampled, greedy and
near-full-context pairs matched on output and draft counts. The gain is small for the extra VRAM.

### Q6_K recentering and XMX for decode (2026-11-28)

The live 32-lane Q6_K mat-vec subtracted 32 from each 6-bit value with SYCLomatic's translation of CUDA's saturating
byte subtract, which can never saturate here. The port's own Pascal form, `(q + 0x60606060) ^ 0x80808080`, is exact
and takes the fixture from 129 to 58 instructions. Served decode went from 19.006 to 18.573 ms/tok (-2.28%) on short
prompts and from 20.151 to 19.734 (-2.07%) at 125,845 input tokens, with identical output and draft counts. Live
since 2026-11-28 ~23:28 CT. The same change in the multicolumn loader was within control drift and is parked.

The same audit asked where XMX can help decode. Not in the target's experts: XMX first beats the vector IQ2_S
gate/up kernel at 4 tokens per expert, with every token on the same experts, and the pipelined window never groups a
window's tokens on a card. The DFlash2 drafter is different: every product it runs has 7-8 columns over dense Q8_0
and Q6_K weights, and Maya's tensor-core path for those is a stub in this port. The drafter's layers and head run at
~51% and ~31% of the memory's speed and take ~6.2 ms of a ~12.8 ms draft. Numbers, fixtures and the prompt-read phase
table: [experiments/2026-11-28-q6-recenter](experiments/2026-11-28-q6-recenter/).

### An XMX kernel for the drafter (2026-11-29, live)

An int8 matrix-engine kernel (`joint_matrix` 8x16x32, weights repacked to tiles at load) runs the drafter's 8-column
Q8_0 products at 540-580 GB/s on one B70. The engine's kernel, timed through `glmf::mv` in the same fixture, runs at
300-350: gate + up 303.7 -> 185.1 us, down 177.6 -> 95.3, q / output 56.4 -> 32.6, k / v 27.0 -> 10.5. That would
take the drafter's layer products from ~3.44 to ~1.9 ms a round, ~3% of decode, if it holds in the engine. Reading
the Q8_0 / q8_1 layouts in place gave wrong sums, so the weights need the repack, at the same size.

In the engine (`STRATA_GLM_DFLASH_XMX=1`, `src/core/glm_dflash_xmx.hpp`), served on the EIC copy-edit replays with one
exe and the switch off / on: 19.549 -> 19.285 ms/tok (-1.35%), every output identical, the draft 13.3 -> 11.8 ms a
round. That is less than the 3% estimate because card 0 waits for the drafts in only ~60% of rounds
([draft wait](experiments/2026-11-29-draft-wait/)). Live since 2026-11-29 02:54 CT with the A/B's exe; through
llama-swap the outputs and speed matched the A/B:
[experiments/2026-11-29-drafter-xmx](experiments/2026-11-29-drafter-xmx/#live). The Q6_K head is next
([design](experiments/2026-11-29-drafter-xmx/HEAD-DESIGN.md)): it is the target's own head, so the Q8_0 approach
does not carry over.

Also on 2026-11-29: decode against context depth on one request ([depth sweep](experiments/2026-11-29-depth-sweep/):
~+0.07 ms a round per 1k tokens, nothing at copy-edit's 3k), and a spill-free one-row-a-lane IQ2_S gate/up kernel,
rejected at 0.56-0.63x of the live kernel ([RPL2](experiments/2026-11-29-iq2s-rpl2/)). MTP on the same copy-edit
replays is 10.6% slower per token than DFlash2 on today's exe ([MTP vs DFlash2](experiments/2026-11-29-mtp-eic/)). A
smaller draft vocabulary (L8) loses: a 32k head misses 1.8% of the answers' tokens and nets +1.3-1.7% ms/tok
([draft vocabulary](experiments/2026-11-29-draft-vocab/)).

## Rejected

| Idea | Result |
|---|---|
| SYCL graphs for the KDA layers in split / MTP decode (fixups28) | needs a barrier after each replay (rule 7): 36.75 vs 41.6 tok/s |
| int8 XMX expert GEMM for the prompt path | 40.4 ms vs 30.3 for the fp16 fork kernel a layer: IQ2_S / IQ3_S scales per 16 / 32 force a float apply after every int8 matrix op |
| Multi-token draft (batched verify windows, `--parallel 2` + `STRATA_GLM_MULTI_MTP`) | works (2.58 tokens a verify step, 80% accepted) but ~0.5 s a step = 4.8 tok/s a request; the rows path is ~10x slower a token. Do not enable `--parallel` |
| Batched command lists (`UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`) | 5.3 vs 7 us a kernel in the bench, but decode hangs (2/2) |
| Expert split across all 4 cards on every layer | hop floor ~60 us x 45 layers x 2 > the best-case gain; layer split stays |
| Load-time weight repack for 16-byte loads | no gain: per-weight ALU and SLM codebook gathers limit, not loads |
| Early tail (draft overlapped with the tail, fixups33) | no gain: the pipeline cycle spans two steps |
| Sub-group 16 / large GRF / dropping SYCLomatic's `use_root_sync` | -20% / slower / no change |
| MTP draft vocabulary 32k | 45.9 tok/s but acceptance 83.3 -> 81.5% |
| IQ3_S `moe_down` variants (8 lanes a row, unroll, sg16) | all slower than the production kernel (87 us) |
| Level Zero v2 adapter A/B on the safe build | no difference (33.06 vs 33.01) before the threading changes |
| Spec decode queues in a context per card (`STRATA_GLM_QCTX=1`, 2026-11-28) | contention gone, decode -0.8%: the step is GPU-bound |
| Batched DFlash verify window, with or without tensor parallel 2 (2026-11-28) | exact; 46-57 vs 21.7 ms/tok pipelined ([above](#tensor-parallel-and-the-batched-window-2026-11-28)) |
| Two TP pairs with the pipelined DFlash window across them (2026-11-28) | exact; 24.66-24.76 vs 19.64-19.84 ms/tok for the live 4-part window ([above](#tensor-parallel-and-the-batched-window-2026-11-28)) |
| Expert kernel work-group shapes: `GU_WARPS` 4 / 8 / 32, `DOWN_ROWS` 8 / 16 (2026-11-28) | no gain end to end ([IQ3_XXS down](experiments/2026-11-28-iq3xxs-down/)) |
| Q6_K recentering in the multicolumn loader `DecW<14>` (2026-11-28) | -0.20%, inside the 0.22% control drift ([Q6_K recentering](experiments/2026-11-28-q6-recenter/)) |
| Q6_K: fixed 4,096-input aligned mat-vec, forced 2 / 4 rows a subgroup (2026-11-28) | +0.04% / -0.04% / -1.93% ([Q6_K rows](#q6_k-rows-per-subgroup-2026-11-28), [card 0](#card-0-dense-mat-vec-profile-2026-11-28)) |
| Grouped XMX GEMM for the decode experts (2026-11-28) | loses below 4 tokens an expert; a window has ~3.4 tokens that share few experts ([Q6_K recentering](experiments/2026-11-28-q6-recenter/#where-xmx-can-help-decode)) |

## Files

- `tools/` - the conversion and fix pipeline, run in order:
  1. `migrate.sh` / `normalize.sh` (from the Strata SYCL port) - dpct over every CUDA-touching translation unit,
     one run per file (dpct 2025.1 writes files unconverted after an internal error in a whole-tree run).
  2. `strata_fixups.py` (from the Strata SYCL port, MIT) - the generic dpct fixes Strata needed.
  3. `maya_fixups.py` .. `maya_fixups4.py` + `untangle_fast.py` - compile fixes: `include/maya_compat.hpp` shims
     (streams, events, host functions, device attributes, `clock64`), cuBLAS -> oneMKL, ggml tables (use the
     original `ggml-common.h` with `GGML_COMMON_DECL/IMPL_SYCL`, not dpct's converted copy), tensor-core PTX -> stubs.
  4. `maya_fixups5.py` .. `maya_fixups31.py` - run-time fixes and speed work; each file's docstring says what and why.
     `fix9b/c.py`, `fix28*.py`, `fixnl.py` are small follow-ups to rounds 9 and 28 (round 28 itself is rejected).
  5. `patches/0001-post-fixups31-hand-edits.patch` - rounds 32, 34 and 35 (getenv cache, shared-expert split, draft
     vocabulary), applied by hand; round 33 was reverted. Base = the tree after round 31.
  6. `compile_each.py` / `link_each.py` - icpx per translation unit (135 TUs; the EXL3 path stays stubbed) and the
     link against static ggml from llama.cpp `3cf0325`. `pack.ps1` / `tok.py` build Maya's weight pack and tokenize.
  7. `envrun.ps1` - a 768-token MTP run with a token check against a reference log.
- `include/maya_compat.hpp` - the CUDA -> SYCL shim header (final state).
- `kbench/` - standalone SYCL benchmarks and reproducers: `bench_gap` (per-kernel dispatch gap), `bench_hop` /
  `bench_hop2` (card-to-card hand-off, host task blocking), `bench_submit` (host submit cost), `bench_graph` (graph
  replay), `bench_h2d` (host USM bandwidth), `bench_gu` / `bench_dn*` (IQ2_S gate/up and IQ3_S down), `bench_fg` +
  `fg_*.cpp` (the fork's grouped XMX GEMM), `clk.cpp` (sub-group clock).
- `configs/glm-maya-sycl-128k.json` - the served engine config (paths replaced with placeholders; vision block and
  `STRATA_GLM_RESERVE_MB` added 2026-11-03).
- `patches/0002-serve-pictures-as-text-without-vision.patch`, `tools/gpu_keepalive.py`, `tools/start-gpu-keepalive.ps1`
  - the serving pieces, see [Serving it](#serving-it-added-2026-11-07).

Not re-verified end to end from a clean Maya checkout: the scripts are the ones that produced the live build, applied
in this order to one tree, but a few early rounds were re-run after re-migrations. Every round is idempotent.

## Running notes

- Windows charges device allocations to commit: the 4-card process holds ~121-123 GB; the test machine needed a
  32 GB pagefile on top of its RAM.
- `STRATA_GLM_CPU_LANE=0` (the CPU-lane calibration hangs: the native CPU experts lack IQ3_S) and
  `STRATA_GLM_RAM_GB=40`. Keep at most 10 MoE layers on the last card, or its pool is incomplete and the staged-expert
  prompt path hits a latent bug (invalid expert ID).
- The first run of a new binary pays ~4.5 s of JIT inside the first prompt; SYCL's persistent cache makes later runs fast.
- Over SSH, Level Zero only loaded from a self-contained runtime folder (the engine plus the oneAPI DLLs it needs, PATH =
  that folder + System32); from the oneAPI install path the loader failed with error 448 and SYCL fell back to OpenCL.

## Serving it (added 2026-11-07)

What the daily setup added after 2026-11-01. None of it changes the engine.

**1. Server.** Maya's own server, run as a script with a Python that has `jinja2` and `tokenizers`:

```
python <work>\maya\serve\server.py --engine strata --config <work>\configs\glm-maya-sycl-128k.json --host 127.0.0.1 --port <PORT>
```

It serves the OpenAI and Anthropic APIs (`/v1/chat/completions`, `/v1/messages`, `/v1/models`). The config sets
`reasoning_effort` high and `thinking_budget` 8192. A llama-swap entry (Windows):

```yaml
models:
  glm-5.3-flash-maya-sycl:
    cmd: <PY> <work>\maya\serve\server.py --engine strata --config <work>\configs\glm-maya-sycl-128k.json --host 127.0.0.1 --port ${PORT}
    env:
      - PYTHONUTF8=1
    checkEndpoint: /health
    cmdStop: taskkill /T /F /PID ${PID}
    ttl: 0
```

A venv's `python.exe` on Windows is a launcher with a child Python. Stop it with `taskkill /T` on the launcher, or a
stale server keeps the port and answers the next start. Load plus the first request takes about 75 s.

**2. Pictures without a vision encoder.** `patches/0002-serve-pictures-as-text-without-vision.patch` (against
`serve/server.py` at `5d20b0e8`) replaces each picture or video with a short text note when no vision encoder is
configured, and logs it. Agents such as OpenCode read back their own screenshots, and before this one picture in the
history failed every later request of the session. With vision configured (next step), it does nothing.

**3. Vision (CPU encoder, 2026-11-03).**
- **Files:** Maya's published vision files from Hugging Face `peasantsmith/GLM-5.3-Flash-Maya-GGUF`, folder `vision/`:
  `mmproj-GLM-5.3-Flash-F16.gguf` (1.13 GB) and `GLM-5.3-Flash-vocab.gguf`. Check their sha256.
- **Encoder build:** Maya's `tools/vision` CMake project (`strata_vision`), on llama.cpp `3cf0325` in
  `third_party/llama.cpp` patched with `tools/vision/glm5next_patch.py`. Build it for the CPU, Release, with MSVC and
  Ninja, which gives `maya-vision.exe`.
- **Config:** the `"vision"` block in `configs/glm-maya-sycl-128k.json` (`"gpu": false`, `"threads": 24`).
- **Measured:** a 1264x625 screenshot encodes to 990 tokens in 6.4 s at 24 threads (30 s at the default thread count;
  48 threads is the same as 24). The text in it was read correctly, with decode at 46 tok/s afterwards.

**4. `STRATA_GLM_RESERVE_MB=400` (in the config).** Image prompts need the last card's expert pool complete (300 slots
a layer). With the default reserve (700), a little more VRAM in use on that card left 288 slots. The first image
prompt's scratch then borrowed experts and hit the staged-expert bug: `glm router: prompt layer 36 invalid expert ID
or non-finite score`.
- **Direction:** a bigger reserve makes the pool smaller (1100 was worse).
- **What to check in the engine log:** `CUDA3 layers [35,45) expert pool ... 300-300 slots/layer ... complete` and
  `0 experts more lent`.

**5. GPU keep-alive (`tools/gpu_keepalive.py`, `tools/start-gpu-keepalive.ps1`).** About 65 s after a request, Windows
moved the engine's VRAM to system RAM on 2 of the 4 cards (which 2 varied), and the next request waited about 49 s for
it to come back.
- **What it does:** runs a tiny kernel on every card every 15 s through `torch.xpu`. It holds about 0.24 GB a card, so
  it stops itself whenever llama-swap reports a model starting, and restarts once all are ready.
- **Running it:** the `.ps1` is a boot task (SYSTEM, at startup) with a minimal `PATH`. Set `LLAMA_SWAP_RUNNING` if
  llama-swap is not on `127.0.0.1:8080`.
- **Result:** the 30-45 s first-request delay is gone.

## Credits and license

Project Maya (https://github.com/mw00/project-maya), Copyright (c) 2026 Peasant Smith and the Project Maya
contributors, MIT, which builds on Strata (https://github.com/Niko1221/Strata), Copyright (c) 2026 Niko1221 and the
Strata contributors, MIT: notices in [../../LICENSES/Project-Maya-LICENSE](../../LICENSES/Project-Maya-LICENSE). The
scripts here modify Maya's source; Maya's license applies to the result. The prompt path's expert GEMM is the
llama.cpp SYCL fork's (MIT). Maya-M quants by peasantsmith. The CUDA -> SYCL conversion started from Intel's SYCLomatic.

# Qwen4-35B-A3B on one Arc Pro B70 (2026-12-03 / 05)

**Decode went from 37 to ~112 tok/s on one B70 in three days, and full-file code edits now run at 323-351 tok/s.**
The decode gain is a megakernel: the whole token step, all 40 layers plus the head, runs as one persistent GPU launch,
with the model's MTP head drafting inside it. Prompt reading is 2,232-2,645 tok/s from 13k to 89k tokens after a
tiled indexer, a SYCL port of llama.cpp's top-k mask op and a block-sparse flash-attention kernel. Copy-drafting from
context (llama.cpp's `ngram-mod` speculation) does the rest for agentic coding, where most generated tokens repeat
text that is already in the context.

All of it is live behind llama-swap and used daily for agentic coding (OpenCode). Every number below was measured on
the test machine in the [top README](../README.md), on one card, with the other cards serving other models.

## Where it stands

| | Before | Now (live) |
|---|---:|---:|
| Decode, short prompt | 36-37 tok/s (llama.cpp SYCL) | **~112 tok/s** (megakernel + MTP) |
| Decode at 4.4k / 15.4k context | 32.6 / 37.1 | **90.7 / 89.4** (before MTP) |
| Prompt read at 13k / 34k / 89k | 2,535 / 2,154 / 1,515 (`-ub 2048`, stock kernels) | **2,645 / 2,546 / 2,232** |
| Full-file code edit (2,600 tokens out) | 109 tok/s | **323-351 tok/s**, same text |
| Edit-tool JSON (`oldString` / `newString`) | 109-112 | 115-177 |
| Explain a file (~280 tokens) | 80-83 | 85-95 |

"Before" in the edit rows is the megakernel + MTP without copy-drafting. The edit rows come from the
[agentic bench](#the-agentic-bench) below; decode and prompt rows from llama-server's own `timings`.

### The live setup

| Item | Value |
|---|---|
| Model | unsloth `Qwen4-35B-A3B-UD-Q5_K_XL` (2 shards), the engram table `Qwen4-35B-A3B-engram-Q8_0` kept on the CPU (`--ple ... -ot per_layer_token_embd=CPU`), the separate `mtp-Qwen4-35B-A3B-Q8_0` MTP file |
| Runtime | llama.cpp fork on upstream master `59b716523` (model arch `qwen4exp`), SYCL JIT build, plus the changes below |
| Card | one B70, `ONEAPI_DEVICE_SELECTOR=level_zero:<n>` |
| Server flags | `-ngl 999 -fa on -c 131072 -ub 2048 -np 1 --spec-type ngram-mod` |
| Megakernel | `LLAMA_QWEN4_MK=1`, `QWEN4MK_MTP=<path to the MTP gguf>` |
| Prompt path | `GGML_SYCL_LI_TILED=1`, `GGML_SYCL_TOPK_MASK=1`, `GGML_SYCL_FA_BSPARSE=8`, `GGML_SYCL_FA_BS_MINKV=24576` |
| Load | ~38 s warm. The first load after a build pays the SYCL JIT (6+ minutes once, then cached), and the first long prompt after a load compiles the FA kernel once |

The code (the megakernel, the llama-server hook and the three SYCL ops) is not in this repo yet.

## Step by step

### 1. Stock llama.cpp SYCL (2026-12-03)

Upstream master plus one Windows patch: llama.cpp kept 27 GB of host RAM mapped after load; unmapping the fragments
the way [ggml-org/llama.cpp#31709](https://github.com/ggml-org/llama.cpp/pull/31709) does brought it to 0.7 GB.

One card, `-c 131072 -fa on -ub 1024`:

| Run | Result |
|---|---:|
| Decode, story / code | 37 tok/s |
| Prompt read at 34k | 1,626-2,018 tok/s |
| Prompt read at 116k, then decode | 1,291 tok/s, 26 tok/s |
| Needle at 34k and 116k | found |

37 tok/s is low for 3B active parameters on a 608 GB/s card. A token is ~1,700 kernels, and at ~6.75 us of
GPU-side dependent-launch cost each (a B70 microbenchmark) that is the whole ~13 ms step under replay.

**Graph replay** (`GGML_SYCL_ENABLE_GRAPH=1`, off by default upstream) took short-prompt decode from 36 to 76 tok/s
with the same text, and 36 -> 48.6 at 34k. That set the target: get rid of the launches.

### 2. The megakernel (2026-12-04)

One persistent launch per token: 32 work-groups x 1,024 threads with large GRF, stages separated by grid barriers.
It runs DeltaNet and QSA attention layers, the router, the experts, the engram (per-layer embedding) lookup and the
head, then picks the next token. Built in four milestones:

| Step | What | tok/s |
|---|---|---:|
| M1 | One DeltaNet layer in one launch, matches llama.cpp SYCL at 0.29% | 646 -> 214 us a layer |
| M2 | All 40 layers + head in one launch, QSA attention still read from dumps | 105.6 (not a real number yet) |
| M3 v3 | QSA attention and engram in the kernel, greedy loop | 78.8 |
| M3 v7 | f32 activations everywhere except the qkvz / wq projections (int8 lost there) | 92.6 |
| M3 v8 | top-8 softmax over the winners only, the hc down projection folded into the stage that produces it, engram table preloaded to RAM | **101.0** (kernel 9.83 ms; llama.cpp + replay: 76) |

Correctness was checked with teacher-forced runs (feed llama.cpp's tokens, count where the argmax differs: 0 for v7)
rather than greedy agreement, which breaks at the first near-tie.

What decided the speed:

- **Compiled kernel size.** One unrolled loop line cost 390 KB of code and 4 ms a token. The B70's speed tracked
  the instruction footprint: `#pragma unroll 1` on every runtime-count loop, one code path per matmul shape. Merging
  more stages into shared loops made it slower even when the binary got smaller, so measure the JIT binary and the
  time, not the AOT exe size. `noinline` helpers crashed with `DEVICE_LOST`.
- **Read bandwidth needs 1,024 threads per Xe core.** 32 x 512 tops out at 437 GB/s; 32 x 1,024 reaches ~590.
- **Bench with random data.** Constant-filled buffers bench at 1.8 TB/s because Xe2 compresses them.
- **Lineage.** M2 / M3 started from M1's int8-activation helpers (233 us a layer) instead of the later f32 winner
  (214 us). Porting the f32 versions was the v3 -> v7 jump.
- What's left per layer is ~5-10 us of serial latency per stage x 10 stages x 40 layers, not imbalance between warps.

### 3. Inside llama-server (2026-12-04)

The kernel decodes in place on llama.cpp's own tensors: f16 KV, the one in-place conv row, ggml-sycl's reordered
expert weights. There is no second copy of the weights (it would not fit). llama.cpp still reads the prompt and runs
any multi-token batch; the hook takes every single-token step.

| Step | Served decode |
|---|---:|
| Hook in, `-np 1`, short context | 91 tok/s (graph path: 26-36, 76 with replay) |
| Sampler pre-filter | 94.5-95.1 |
| Long context past 2,048 cells | 74.6 @ 4.4k, 72.2 @ 15.4k (graph 32.6 / 37.1) |
| QSA attention stage 340 -> 60 us a layer at 15.5k | **90.7 @ 4.4k, 89.4 @ 15.4k** |

- **Sampler pre-filter.** llama-server's CPU sampler chain over the 248k vocabulary took ~0.5 ms a token, more than
  the hook's own host code (0.35 ms). The kernel now hands over an exact top-128 superset from its per-warp maxima,
  used only when the sampler chain provably can't reach past it. Greedy and seeded sampled output are byte-identical.
- **Long context.** In-kernel pooled indexer keys, a pool scoring stage, a per-head radix top-512 select and a single
  attention path over a list of cells. A second copy of the attention loop cost 2.3% at short context (code size
  again), so there is one path.
- **Engram residency.** A cold, memory-mapped engram table costs up to +2.3 ms a token until it is warm. `--mlock`
  does nothing for it: at 21.8 GB it is lazy-read, and the loader never locks lazy tensors. `-lzm off --load-mode none`
  reads it into RAM (36 s, 21 GB): fresh text 93 tok/s against 77.

Two traps from this step:

- Forcing ggml-sycl's weight reorder at init also moves the **prompt** path onto a different kernel (dense Q8_0 goes
  to the XMX batch kernel), so its numerics change. Compare against a graph reference built the same way.
- llama.cpp's own long-prompt pass is not repeatable: graph against graph differs 8-23% in the last layer and MoE
  routing flips. Text diffs at long context are not a check. Use bit-exact checks of single steps instead.

### 4. MTP (2026-12-04 / 05)

Why llama.cpp's MTP gave no gain here (card at `-c 16384`, thinking off, greedy, 5 prompts x 400 tokens):

| | Plain | MTP, 1 draft | MTP, 3 drafts |
|---|---:|---:|---:|
| Graph replay off | 34.5 | 39.5 (81% accepted) | 44.0 (43%) |
| Graph replay on | 75.0 | 38.1 | 44.7 |

Replay only covers single-token decode. MTP's draft and verify batches run unreplayed, and multi-token batches send a
dense `MUL_MAT` to oneDNN, which can't be recorded into a graph. With `GGML_SYCL_ENABLE_DNN=0`, 2 drafts reach 57.4
tok/s with plain unchanged at 76, but 3 drafts crash. The built-in IQ2_XXS head and the separate Q8_0 MTP file accept
the same.

[xe-serve](https://github.com/SergiioB) found llama.cpp's per-stream MTP hidden norm wrong for this model. One norm
over all 8,192 values (`LLAMA_QWEN4_MTP_HNORM_FLAT=1` in the fork, default off) lifts 3-draft acceptance from 42.8% to
45.9%, with no speed change here.

**MTP in the megakernel.** Two tokens in one step cost 1.39x one token, because consecutive tokens share experts
(12.7 distinct of 16). With one draft a step: 113.0 tok/s against 96.1 without (+17.5%; +15.6% over 2,400 tokens),
output identical. In llama-server: short prompts 92.8 -> 102-108 tok/s, a 3.6k-token prompt 86-90 -> 101-111.
Exactness was checked by running the T=1 step from the same state and comparing bit for bit: 0 of 1,216 launches
differed.

### 5. Prompt speed (2026-12-05)

One card, 131k context. Prompt tok/s, cumulative:

| Change | 13k | 34k | 89k |
|---|---:|---:|---:|
| `-ub 2048` (was 512: +12-20%) | 2,535 | 2,154 | 1,515 |
| + tiled lightning indexer (`GGML_SYCL_LI_TILED=1`) | 2,756 | 2,547 | 2,055 |
| + SYCL `TOP_K_MASK` op (`GGML_SYCL_TOPK_MASK=1`) | 2,908 | 2,712 | 2,222 |
| + block-sparse flash attention (`GGML_SYCL_FA_BSPARSE=8`) | 2,910 | 2,718 | **2,368** |
| Live, through llama-swap on the serving card | 2,645 | 2,546 | 2,232 |

The live row is 6-9% under the test card. Same build and flags; the cause was not chased.

- **Tiled lightning indexer.** A tiled kernel for `n_batch >= 32`, f16 with 128-key tiles or f32 with 64-key tiles.
  Qwen4's indexer keys are pooled f32, so an f16-only kernel silently never fired. Max difference 6e-6 against the
  reference; not bit-exact.
- **`TOP_K_MASK` on SYCL.** A new op so llama.cpp's fused top-k mask probe passes on SYCL. `test-backend-ops`:
  `TOP_K_MASK` 38 / 38, `LIGHTNING_INDEXER` 264 / 264.
- **Block-sparse flash attention.** QSA keeps a top-k of 64-key blocks per query, so at 80k half the blocks or more
  are masked out, but oneDNN's SDPA computes them all (23% of the prompt time at 89k). The kernel: one work-group =
  8 tokens x the 8 query heads of one KV head (D = 256), a pre-pass that lists the live 64-key blocks (~1 ms a call),
  f16 DPAS, two row tiles per K load with L1 prefetch. It only takes over from 24,576 cells (`GGML_SYCL_FA_BS_MINKV`);
  below that oneDNN stays. Op tests 26 / 26 at 2 / 4 / 8 / 16 tokens; on real masks the mean difference against
  oneDNN is ~5e-5. FA at 89k: 9.0 -> 6.5 s.
- Its dense rate is 64% of oneDNN's (14.1 vs 9.0 s on a fully live mask). It wins because ~46% of the blocks are live
  on average over a long prompt. Rejected variants: a row-owner layout (11.4 s), 16 tokens a work-group (12.3 s,
  shared memory), 4 row tiles a K load (8.6 s).

Decode is not affected (it runs in the megakernel).

### 6. Copy-drafting for agentic coding (2026-12-05)

Most of what a coding agent generates is already in its context: tool-call arguments re-state file text, edits copy
whole functions. In a replay of 7.1M generated tokens from coding-agent sessions (mostly a different model's output),
**tool-call arguments were 63% of all generated tokens.** A cost model built on distinct routed experts (16 tokens in
one verify ~3.8x a plain step, pinned to the measured 2-token 1.39x) put a simple policy (a suffix match of 8+ tokens
drafts 16, otherwise MTP) at 1.19x overall and 1.25x on tool arguments, with a perfect picker at 1.57x.

That needs no new kernel: llama-server's `--spec-type ngram-mod` drafts from earlier context and verifies the batch
on the graph path, and the hook keeps every no-draft step on the megakernel with MTP.

| Task (greedy, thinking off, 2 reps) | MTP only | + `ngram-mod` |
|---|---:|---:|
| Full-file edit, 2,600 tokens out | 109 | **325-351**, text byte-identical, 95% of drafts accepted |
| Edit-tool JSON | 109-112 | 119-157 |
| Explain the file | 80-83 | 86-97 |

- The defaults win (`ngram-mod` match 24, n-min 48, n-max 64). Tighter settings (match 12, or `ngram-map-k` with
  n 8 / m 32) are slower: rejected drafts cost a batch.
- `ngram-mod`'s table carries across requests: asking the same question again drafted the earlier answer (115 / 115
  accepted, 364 tok/s).
- A fully rejected draft costs a little: one explain request drafted 128 and kept 0, 85 tok/s against 95.

Copy-drafting itself is not new (prompt lookup decoding, vLLM's n-gram drafter, SuffixDecoding). What is unusual here
is the combination: a megakernel with MTP for normal steps and a graph-path batch for long copied runs.

### Same model on other GPUs

The same copy-drafting, tried on two smaller boxes that serve this model. Same 4 tasks, greedy, 2 reps.

**llama.cpp CUDA, 2x RTX 3060, IQ3_S, tensor split, `--spec-type draft-mtp --spec-draft-n-max 2`:**

| Task | MTP | `draft-mtp,ngram-mod` (live) |
|---|---:|---:|
| Full-file edit | 116 | **427-460** (~3.8x, text identical) |
| Edit-tool JSON | 116-118 | 124-209 |
| Explain | 96-100 | 84-101 |
| Short answer | 87-96 | 90-130 |

On CUDA a few non-edit answers changed with `ngram-mod` on (near-tie numerics), so it is not bit-exact there.

**Strata, 2x GTX 1070, UD-IQ3_XXS:** Strata already copy-drafts by default (`--suffix-draft 3`), worth +23% on edits
(65 -> 80 tok/s with it off and on). `--lookup-max-t 12 --lookup-chain 4` added ~7% more (edit 86, edit-tool JSON 73).
Verifying long drafts costs those cards too much for a bigger gain.

## The agentic bench

[`bench/sfx_bench.py`](bench/sfx_bench.py): streams four requests to an OpenAI-compatible server, against a 162-line
C++ source file:

- **short**: a paragraph on why the sky is blue;
- **edit**: rename one function everywhere, output the whole file (2,600 tokens, the `max_tokens` cap);
- **editjson**: an edit-tool call as `{"oldString", "newString"}` for one loop;
- **explain**: ~200 words on what the file does.

Decode = completion tokens after the first, over the time from the first to the last streamed token. Thinking off,
temperature 0 unless `SFX_TEMP` is set, 2 reps. Prints an MD5 of each answer, so on/off runs can be compared for
identical text.

## Rejected or not kept

| Idea | Result |
|---|---|
| llama.cpp MTP with graph replay | Slower than plain (38-45 vs 75): replay covers 1-token steps only |
| Engram table pre-load at start | No gain |
| Prefetch across grid barriers (registers, hardware L2) | Both slower |
| 32-byte loads in the megakernel | Slower |
| Merging the hc-mix loop and the router into shared loops | Slower, even when the binary was smaller |
| Q6_K f32 gate/up, 2 rows in flight, router K-split, `ba` inside the delta stage | All flat or slower |
| Pinned host staging for logits | Slower |
| `--mlock` for the engram table | No-op (lazy-read tensor); `-lzm off --load-mode none` works |
| FA kernel: row-owner layout, 16 tokens a work-group, 4 row tiles | 11.4 / 12.3 / 8.6 s vs 6.5 s |
| Tighter `ngram` settings (match 12, `ngram-map-k` n 8 / m 32) | Slower than the defaults |

## Headroom

- **Prompt:** the FA kernel's dense rate (64% of oneDNN) is the biggest gap; oneDNN uses 2D block loads and this
  kernel doesn't. RMS norm is ~5% of the prompt. Estimate ~10-15% more on long prompts.
- **Decode:** a wide verify (up to ~17 tokens) inside the megakernel would let copy-drafting skip the graph path. The
  replay model puts the ceiling at 1.57x over MTP on agentic output, 1.19x for the simple policy. Short decode has
  maybe 5-10% left, mostly host overhead.

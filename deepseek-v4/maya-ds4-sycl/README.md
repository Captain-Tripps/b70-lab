# DeepSeek V4.1 Flash 1017 on Project Maya's `ds4` engine, ported to SYCL (2026-11-17 / 26)

**Three days into the port: decode 43.7 tok/s with the drafter (36.2 plain) on the benchmark prompt, prompts read at
812 tok/s at 8k and 867 at 120k.** Served decode depends on how well the drafter guesses the text: 47-50 tok/s on warm
short prose prompts, up to ~70 on code. The llama.cpp fork yardstick on the same cards is 3.92 decode / 0.65 prompt;
the port's first working decode was 0.03 tok/s. The targets are 600+ tok/s prompt and 50+ decode: the prompt target is
met and decode is at 87% on the benchmark prompt ([round 4](#decode-round-4-2026-11-19-day)).
Since 2026-11-18 the engine has a llama-swap entry (owner's OK) that swaps with the GLM entry on demand, behind Maya's
OpenAI-compatible server.

**2026-11-23: tensor parallel 2 runs on Windows and is live.** Served decode is 30-48% faster (code 57 -> 84 tok/s,
99k context 46.5 -> 61.0), prompt reads ~25% slower. The fix was a device-side wait: a running kernel *can* see a
host-USM write if it fences each turn of its loop, which corrects the M1 finding below.
[Tensor parallel 2 on Windows](#tensor-parallel-2-on-windows-2026-11-23-device-side-waits).

**2026-11-24: decode queues without profiling, live.** `dpct` turns profiling on for every queue, and on the v2
adapter that adds ~1.3 us of GPU time to each of a token's ~1,440 dependent kernels. Turning it off on the decode
queues: CLI decode +4-10%, served about +6%, prompts unchanged. The next move is replaying the decode as fixed graphs
(0.55 us a kernel in the micro-benchmark). [Decode launch cost](#decode-launch-cost-2026-11-24-queues-without-profiling).

**2026-11-26: a SYCL context per card for the decode queues, live.** The four card threads were launching into one
shared context and waiting on a lock inside it (18.8 us a launch against ~6 us bare). Per-card contexts: 11.3 us a
launch, CLI plain -14% a round, drafted -6.5%, served +5-12%, tokens identical, prompts unchanged.
[Decode launch cost, part 2](#decode-launch-cost-part-2-2026-11-25--26-a-context-per-card).

**2026-12-05: prompt lookup beside sampled drafts, live.** Sampled drafts had switched the engine's prompt lookup off
for every request above temperature 0. Choosing before DSpark draws keeps sampling exact and brings it back: full-file
code edits at temperature 1.0 120 -> 146 tok/s, same text.
[Prompt lookup beside sampled drafts](#prompt-lookup-beside-sampled-drafts-2026-12-05-full-file-edits-21).

Setup: Windows 11, four Arc Pro B70s (32 GB each), EPYC 7402P (Zen 2, AVX2 only), driver 32.0.101.9175, oneAPI DPC++
2026.0, JIT build, persistent kernel cache (`SYCL_CACHE_PERSISTENT=1`). Model: the Maya-XS IQ1_S pack of
DeepSeek-V4.1-Flash-1017 (116.8 GB model + 161.3 GB Q6_K Engram tables read from SSD + 4.25 GB DSpark drafter).
Engine: Project Maya's in-tree `src/ds4/`, run through `dpct` and then fixed by hand, the same route as the
[GLM-5.3 port](../../glm-5.3/sycl-port/). This is option A' of the [engine decision](../engine-decision-2026-11-16/ENGINE-DECISION.md).

Layout before 2026-11-23 (see the top note for the TP 2 layout): tensor parallel falls back 2 -> 1 (an expert's n_ff 2304 is 9 blocks of 256 values, which do not split in two;
the uneven split is tested [below](#tensor-parallel-2-with-the-uneven-split-2026-11-19)), so the four cards run a
layer pipeline of about 10 layers each. All 15,360 routed experts fit in VRAM with `--reserve-mib 1024` at 12k context;
the served 128k entry needs `--reserve-mib 768` for the same (2026-11-18, below).

## Results

### Decode (2026-11-17)

Long-answer prompt (34 tokens), 128 generated, greedy, two or more warm runs per row:

| Build | Plain decode, tok/s | With DSpark drafter, tok/s | Output |
|---|---:|---:|---|
| llama.cpp fork (yardstick, 2026-11-12) | 3.92 | - | - |
| M1 pass (host-wait hand-offs, below) | 19.9 (64 tokens) | - | coherent |
| + `--reserve-mib 1024` (every expert in VRAM); drafter floors `--dspark-conf 0.15`, `STRATA_DS4_DSPARK_CUM=0.1` | 28.1 | 35.1 (default floors 33.5) | drafter tokens = plain tokens, 127 of 128 |
| + no `use_root_sync` on launches | 28.5 | 35.5-35.9 | identical |
| **+ dense Q6_K in 128-row SoA tiles** | **29.3** (3 ABAB rounds, off 28.4-28.6) | **36.8** (off 36.0) | identical |

### Decode switches (2026-11-18, evening)

Same long-answer prompt, 128 generated (16 after 8k), v1 adapter, fx31 build, one executable, runtime switches only:

| Setting | Plain decode, tok/s | Drafted, tok/s | Decode after 8k, tok/s | 8k read, tok/s |
|---|---:|---:|---:|---:|
| Default | 28.45 / 28.51 | 35.92 / 36.42 | 22.99 / 23.35 | 764.1 / 761.2 |
| `DS4_HC_STREAM=0` | 31.45 / 31.41 | 37.05 | - | - |
| **`DS4_HC_STREAM=0` + `DS4_HC_FUSE=2`** | **32.08** (`=1`: 32.15) | **37.70 / 37.57** | **27.35 / 27.23** | 772.1 / 768.5 |
| + `DS4_DECODE_TRIM=3` | 31.96 | 33.78 (with `--window`, below) | - | - |
| `--threads on` (a worker thread per card) | 25.93 | - | - | - |

- `DS4_HC_STREAM=0` keeps the hyper-connection mix / split on the layer's own queue. The port ran them on a second
  queue, which costs four host event waits a layer (160 a token) on this stack. Maya's HIP build already turns the side
  stream off on Windows for the same reason. Plain tokens are identical with and without it.
- `DS4_HC_FUSE=2` merges split and pre-norm into one launch for 1-row decode and for verify windows. At load the engine checks it
  against the old kernels: bit for bit on all four cards.
- Both are in the served config since 2026-11-18. The 8k prompt read and its output are unchanged.
- Measurement trap: the CLI's `--window 65536`, needed for prompt reads, also makes drafted decode slower (32.3 vs 36.4
  tok/s, same build). Drafted decode numbers are taken without it. The server does not use the flag.
- v1 vs v2 adapter, plain decode: 28.4 vs 29.8 tok/s (+4.6% on v2); drafted equal. v2 stays off because of the deadlock.

### Prompt read (2026-11-18)

8,015-token prompt, `--window 65536` (see the measurement note), output = the 16 greedy tokens after the prompt,
compared by hash, plus a full-vocabulary logit compare against the attention-XMX build:

| Step | 8k read, tok/s | 2k read, tok/s | Output |
|---|---:|---:|---|
| Default chunk 4096 | 39.1 | 40.3-41.0 | `2e96bd4d` |
| Chunk 2048 / 1536 / 1024 / **512** | 84.5 / 94.2 / 105.3 / **112.1** | - | same |
| + XMX sparse attention (fx21) | 211.3 | 145.9 | same |
| + XMX heavy-expert gate/up (fx26c) | 265.8-272.8 | 190.3 | same |
| + XMX heavy-expert down (fx26c/27), v1 adapter | 279.4 / 280.5 / 281.2 | 195.0 | same |
| + no host wait around heavy launches (`DS4_HX_SYNC=0`) | 286 / 283 (on: 281 / 281) | 195 (on: 190) | same |
| **+ hand-off copies on the copy engine (fx31)** | **762.2 / 763.8 / 776.0** | **469.9** | same |

Against the attention-XMX build, the final build's last-position logits have rel L2 0.20-0.26, about the run-to-run noise.
The same top token every run, top-5 overlap 3-5 of 5. Decode after the 8k prompt is 23-24 tok/s on 16 tokens, unchanged.

Per-kernel time on the final build, 8k read, summed over the four cards (`DS4_KT=1`, one run, 276.7 tok/s):

| Kernel | ms | Share | Before this round |
|---|---:|---:|---:|
| heavy experts gate/up (XMX) | 8,457 | 27.9% | 34,800 (F32 tiles) |
| sparse attention (XMX) | 7,119 | 23.5% | |
| heavy experts down (XMX) | 4,041 | 13.3% | 7,900 (F32 tiles) |
| light experts gate/up | 4,003 | 13.2% | |
| light experts down | 3,403 | 11.2% | |
| dense GEMM | 2,918 | 9.6% | |
| light-path Q8 quantize | 383 | 1.3% | |
| **Total** | **30,323** | | |

30.3 s of kernel time over 4 cards is about 7.6 s a card against a 28.7 s wall: **each card is busy about 26% of the read.**
The rest looked like pipeline bubbles and host time. The timeline below shows most of it was one kernel `DS4_KT` does not time.

### Where the time went: a classified timeline (fx30)

`DS4_TL=<csv>` records every launch and host wait per card with host timestamps, and a report script sorts each gap
on a card into one of four kinds: no input yet (the previous stage has not handed over), ready but not submitted,
submitted but not running, and unclassified. Tracing costs about 3-8% (705 vs ~765 tok/s at 8k). `DS4_KT` has to stay off while tracing.

On the build above (8k read, ~280 tok/s):

| Card | Busy | Of it, the hand-off copy kernel | Largest gap |
|---|---:|---:|---|
| 0-2 | ~78% | ~16 s of a 28 s read, ~1.0 s a chunk | - |
| 3 (last stage, no outgoing hand-off) | 21% | - | 20 s waiting for input |

The cards were not idle. Cards 0-2 spent most of the read in `xfer_put_kernel`, which copies each chunk's ~33 MB
hand-off into host USM with plain kernel stores from at most 64 work-groups. Card 3 then waited for it.

### Hand-off copies on the copy engine (fx31)

fx31 replaces the kernel copy with one `queue.memcpy` per segment, then launches the same kernel with no segments so
that it only raises the flag. The queue is in order, so the flag goes up after the copies finish. `DS4_XFER_MEMCPY=0` restores the old copy.

8k read, alternating runs of one executable, 16 greedy tokens after the prompt:

| Run | Copy | 8k read, tok/s | Output |
|---|---|---:|---|
| A1 | kernel stores | 282.5 | `e80ae869` (first run of the build) |
| B1 | copy engine | 766.5 | `2e96bd4d` |
| A2 | kernel stores | 281.6 | `2e96bd4d` |
| B2 | copy engine | 763.6 | `2e96bd4d` |
| B, traced | copy engine | 705.0 | `2e96bd4d` |

Promoted to the served build the same day: 776.0 (first run), 763.8, 762.2 with the copy engine, 284.7 with
`DS4_XFER_MEMCPY=0`, all four `2e96bd4d`. Last-position logits against the old copy: rel L2 0.19-0.26, the same top
token, top-5 overlap 4-5 of 5. Two copy-engine runs differ from each other by 0.18-0.20, so this is run-to-run noise.

Each hand-off copy is now about 10 ms, plus about 1 ms of small segments, per chunk and card. The traced read takes
10.3 s, and each card is busy 57-62% of it. The gaps that are left:

| Gap | Size |
|---|---:|
| Submitted but not running, every card | 1.5-1.9 s |
| Card 3 waiting for input (pipeline fill) | 2.46 s, of it 2.07 s before the first chunk |
| Card 0 idle after its last chunk (drain) | 2.19 s |
| Card 1 idle after its last chunk | 1.07 s |

### Context length (2026-11-18)

Engine CLI, 128k-capable placement (`--max-context` as listed), prompt 1-8k short of the full context, 64 tokens
generated without the drafter, build before fx31:

| Max context | Prompt tokens | Prompt read, tok/s | Decode after, tok/s | Lowest free VRAM a card |
|---|---:|---:|---:|---:|
| 32k | 31,019 | 312.9 | 25.5 | 2.97 GB |
| 64k | 63,019 | 311.2 / 312.2 / 312.3 | 11.4 / 23.6 / 24.7 | 2.93 GB |
| 128k | 120,019 | 304.9 | 24.1 | 2.89 GB |

DeepSeek V4's attention keeps a fixed 128-token window per layer plus a compressed FP4 history, so caches are
0.01-0.05 GB a card even at 128k, and every expert stays in VRAM. The first 64k run decoded at half speed: layer time 68 ms
a token against 30-37 ms. Two reruns did not repeat it, so it is a one-off with no known cause.

**With fx31 the 120k read takes 148.6 s, 807.9 tok/s (was 393.6 s, 304.9).** One run; decode after it 21.4 tok/s on
16 tokens. The hand-off copy cost the same ~1 s a chunk at any depth, so the gain holds at long context.

### Prompt chunk re-sweep on the fx31 build

| Chunk | 8k read, tok/s (2 runs) | 2k read, tok/s (1 run) |
|---:|---:|---:|
| 256 | 752.5 (1 run) | - |
| 384 | 747.9 / 734.0 | 502.8 |
| **512** | **763.7 / 758.4** | **469.9** |
| 768 | 762.6 / 767.3 | 447.6 |
| 1024 | 735.5 / 734.6 | 379.6 |

At 8k, 512 and 768 are equal within noise. 384 is 7% faster at 2k but 2-4% slower at 8k, so the chunk stays 512.
The 2k read went from 195 to 470 tok/s with fx31. Chunk 256 hung at 8k on the slow-copy build and now finishes
(one run). The 8k output was `2e96bd4d` in 9 of 10 runs; one 512 run gave `8da9f19f`, with the same top token and
rel L2 0.19 against its pair. 2k outputs differ between runs, as before.

### Serving (2026-11-18)

Maya's `server.py` drives the engine through its stdin protocol and serves OpenAI-compatible chat completions with
streaming and prompt-prefix reuse. The engine has no `WRAP` command, so the server's wrap timer is set to 0.

- **30-minute mixed soak** (drafter on, v1 adapter, build before fx31): 67 of 67 requests answered, no hangs. Drafted
  decode 35.4 tok/s after a short prompt, 42.7-44 after 8k; prompt read 8k 288, 2k 211. Repeated requests gave the same
  tokens, except the first request after load, which differed from later identical ones at token 3 (open, below).
- **HTTP smoke test**, run before and after fx31: ready 68-70 s after start; non-streaming, streaming and a repeat all
  answered correctly with reasoning; repeats had 42 of 43 prompt tokens cached and decoded at 28-36 tok/s; stopping
  the process tree stopped the engine.

## Decode hill climb (2026-11-18 night / 19)

Goal: drafted decode from ~37 (CLI) toward 50+. Unless a row says otherwise: engine CLI, the long-answer prompt,
256 tokens, `--dspark on --dspark-conf 0.15`, `STRATA_DS4_DSPARK_CUM=0.1`, v1 adapter, warm runs, output compared by hash.

### Host launch cost is not the limit

A stand-alone benchmark of empty kernels on one card, in-order queue, Level Zero v1:

| Launch | us a launch |
|---|---:|
| `parallel_for`, no event used, profiling off | ~7.5 |
| the same, profiling on / with an event / with a queue copy | ~7.5 |
| `nd_launch` | 8.9 |
| `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` | 5.1, but decode hung in 3 of 4 runs: rejected |
| a 256-byte kernel capture | +1 |

The classified timeline agrees: inside a layer the gaps between kernels are under 1 us, so the host stays ahead of
the cards. A plain decode token is device bound: 31.2 ms span, all four cards idle at once for only 3.9 ms of it.

### Drafted rounds: two stalls found and fixed (fx33, `--reserve-mib 768`)

A drafted round (draft, then one verify window) had 12.1 ms with every card idle. Two causes:

1. **The drafter's tap copy.** The verify window copies its hidden-state taps to the host with `dpct`'s pitched
   device-to-host copy. That helper allocates a temporary buffer and frees it in a `host_task`, which stalls the
   in-order queue: about 0.74 ms, three times a round. fx33 copies up to 16 rows with one plain `queue.memcpy` each
   (`DS4_TAP_COPY=0` restores the helper).
2. **Experts spilled to the CPU lane on the last card.** With `--reserve-mib 1024` the served 128k placement left 33
   routed experts on the CPU lane (13 at 12k). No token was routed to them, but a layer that owns any CPU-lane expert
   waits for the CPU lane's answer every token, so it is no longer free of host waits. `--reserve-mib 768` puts all of
   them in VRAM (978 MiB still free on the last card).

| Build | Round, ms | All cards idle, ms | Verify window rows 2 / 3 / 4 / 5, ms | Draft, ms |
|---|---:|---:|---|---:|
| before | 60.1 | 12.1 | - | - |
| **fx33 + reserve 768** | **50.7** | **6.2** | 38.9 / 43.4 / 52.8 / 63.1 | 6.4 |

Both live since 2026-11-18. One served smoke-test prompt decoded at 43-44 tok/s warm. 120k prompt read 811.6 tok/s (814 at
reserve 1024: unchanged).

### Where a verify window's extra time goes

Device time a plain token, by kernel length (27.3 ms in all):

| Kernel length | Launches | ms |
|---|---:|---:|
| under 5 us | 838 | 2.55 |
| 5-20 us | 254 | 2.9 |
| 20-50 us | 48 | 1.5 |
| 50 us or more | 335 | 20.3 |

Extra device time of a verify window over a plain token, by rows:

| Kernel group | 2 rows, ms | 3 rows, ms | 4 rows, ms |
|---|---:|---:|---:|
| routed experts | +4.1 | +6.9 | +10.0 |
| dense Q6_K tiles | +1.6 | +2.5 | +3.5 |
| other dense mat-vec | +0.6 | +0.9 | +1.2 |
| router (`gemv_f32` rows kernel) | +1.1 | +1.2 | +1.2 |

The 6.2 ms still idle per round: next round's start 0.62, card-to-card hand-offs ~1.2, drafter seed 0.31, replicate
waits ~0.55, gaps before the MoE input quantize ~0.57, the rest spread thin.

### Verify-width kernels (fx34, fx35)

fx34 gives the dense Q6_K tiled mat-vec templates for the exact column count of a verify window (`DS4_Q6T_MC`), in
place of rounding up to 4 or 8. Dense Q6_K tile time per verify window (plain token 10.62 ms):

| `DS4_Q6T_MC` | 2 rows | 3 rows | 4 rows | 5 rows |
|---|---:|---:|---:|---:|
| 0 (old dispatch) | 12.29 | 13.13 | 14.07 | 16.23 |
| **1 (exact width)** | **11.82** | **12.90** | **13.99** | **15.05** |
| 2 (4 output rows a work-item) | 26.24 | 29.16 | 36.59 | 43.85 |

Mode 2 is about 2x slower (likely register spills). Mode 1 helps most at 2 and 5 rows. The kernel looks bound by
instruction issue, not memory, so the next step for it is XMX int8 (DPAS) rather than more rows a work-item.

fx35 makes mode 1 the default and sends router windows of 2-8 rows down the one-launch-a-token path (the rows kernel
stages an 8-row tile however few rows are live; `DS4_ROUTER_SMALL=0` restores it; prompt chunks keep the rows kernel).

| Run | Live (fx33) | fx35 |
|---|---:|---:|
| Drafted decode, 3 alternating runs | 36.58 / 36.81 / 37.00, mean 36.80 | 37.26 / 37.67 / 37.50, mean **37.48 (+1.9%)** |
| fx35 build, both switches off | - | 37.01 |
| Plain decode | 31.65 | 31.65 |
| 8k prompt read | 738.4 | 738.5 |

Drafted output identical (`f70da23b`) with the same acceptance per position. Live since 2026-11-19 (served smoke test, one easy prompt:
44.4 / 45.3 tok/s warm).

### Drafter settings re-checked

| Setting | Drafted decode, tok/s | Note |
|---|---:|---|
| `--dspark-conf 0.15`, CUM 0.1 (live) | 36.73 / 36.92 | |
| conf 0.1 / 0.15 / 0.25 with CUM 0.2 | 37.20 / 37.23 / 36.84 | within noise of live |
| CUM 0.05 (any conf) | 35.4-35.9 | 3-4% slower: longer drafts that fail |
| `DS4_DRAFT_COST=1` (cost-based cut) | 35.56-35.72 vs 36.96-37.03 | -4%, same tokens |
| `DS4_ROUTER_ROWS=0` | +1.0% decode, -1.1% prompt | led to fx35's row limit |

The draft cut is already near its best; the settings stay. The drafter keeps 53-55% of its first-position drafts.

### Tensor parallel 2 with the uneven split (2026-11-19)

Solved on 2026-11-23, see [Tensor parallel 2 on Windows](#tensor-parallel-2-on-windows-2026-11-23-device-side-waits).

`DS4_TP_GGUF_UNEVEN=1` splits each expert's 9 blocks 5 / 4 (1280 / 1024 values) between two cards. It loads: cards 0+1
run layers 0-18, cards 2+3 layers 19-39 and the head, no expert on the CPU lane, 1.5-4.2 GB free a card. **But it
hangs:** `--tp 2` also turns on threads mode (one submitting host thread per card), which this port had not run in
decode. The first cross-card flag is never raised, then every layer's CPU-lane answer flag stays 0 until the host wait
gives up (~11 s each, 86 waits in a 600 s run). Plain and drafted runs both. The engine's own source marks the uneven
split as having no flow on its groups yet. Not pursued for now: even working, TP needs at least one group exchange a
layer (~40 a token) through host USM at ~0.3-0.4 ms each on this stack, which eats most of the gain of halving each layer.

### Projection to 50+

| Lever | Expected gain |
|---|---:|
| fx35 (done) | +1.9% measured |
| XMX int8 Q6_K mat-vec for verify windows | 3-6% |
| fusing the sub-5 us kernels (838 a token) | 3-4% |
| deferring hand-off and replicate waits | 1-2% |
| verify that stops early once a draft position is rejected | 1-3% |

Stacked, +8-15%: about 40-43 tok/s on the benchmark prompt. 50 on that prompt needs more than these, most likely
cheaper routed experts in the verify window (+4.1 ms at 2 rows, the largest single cost above) or more drafts kept. Idle time alone is not enough to reach 50; device time a verify window has to fall.

## Decode round 4 (2026-11-19, day)

Five steps, each measured on the CLI bench (34-token prompt, 256 tokens, greedy; drafted with `--dspark-conf 0.15`).
Every setting got a warm-up run first (the first run of a new kernel shape includes its JIT compile), then 2-5
alternating reps. **The 256 output tokens were identical to the live build in every run of every step.**

| Step | Drafted, tok/s | Plain, tok/s |
|---|---:|---:|
| Start of the day (fx35, v1 adapter) | 37.5 | 31.7 |
| fx37 lane-packed dense Q6_K + `DS4_Q6K_RM=18`, fx38 256 registers on the prompt experts, `DS4_IQ_RP=4` | 41.4 | 34.6 |
| + Level Zero v2 adapter with `UR_L0_V2_DISABLE_ZE_LAUNCH_KERNEL_WITH_ARGS=1` | 41.55 | 34.6 |
| + fx40 IQ1_S gate / up tiles, fx41 expert-group cap, drafter cut CUM 0.4 | 42.97 | 35.0 |
| **+ fx43 16-lane dense Q6_K (`DS4_Q6K_LEAN=3`) and 256 registers for decode attention (`DS4_GRF43=1`)** | **43.6-43.7** | **36.2** |

All five steps are live (owner's OK each time). Served (warm, short prompts) runs 47-50 tok/s on prose and up to ~70
on code; the first request after a load is slow (JIT). The 8k prompt read is 812 tok/s and 120k 867 tok/s.

### fx37: a lane-packed dense Q6_K layout

A plain read on one B70 reaches 580-600 GB/s; the dense mat-vecs ran at 420-450. fx37 re-packs every dense Q6_K weight
at load into 128-row tiles laid out for sub-group block loads (each lane's words contiguous; low bits, high bits and
scales in separate planes). Bench: one layer's dense set 292 -> 249 us, `wo_b` 80 -> 63 us. In the engine it only
paid with the verify windows at 1 row x 8 sub-groups (`DS4_Q6K_RM=18`); 2 rows was 1.5% slower. Exact (same sums in
the same order). Plain +4.2%, drafted +7.1%.

### fx38: 256 registers, per kernel

The JIT option `-ze-intel-enable-auto-large-GRF-mode` gave the 8k read +14% but cost drafted decode 2.5%, so it is
applied per kernel instead, with `sycl::ext::intel::experimental::grf_size<256>`. The heavy XMX expert kernels (prompt
only) went 735 -> 782 tok/s at 8k, decode unaffected. Each launch with the property needs its own lambda, or SYCL sees
two kernels with one name.

### The v2 adapter, back on

The v2 deadlock ([below](#faster-kernels-expose-the-level-zero-v2-adapter-deadlock)) sat in exactly the call that
`UR_L0_V2_DISABLE_ZE_LAUNCH_KERNEL_WITH_ARGS=1` turns off. With it: six 8k reads, 0 stalls (about 50% before), then a
served idle soak with gaps of 2 / 5 / 10 / 20 / 30 / 45 / 60 min, 16 of 16 correct, no stall. On the bench v2's gain is
within noise (drafted 41.4 -> 41.55). Launch cost on one card: 7.96 us (v1) / 7.80 (v2) on an in-order queue with
profiling, 6.45 on v2 without profiling, 0.56 for a SYCL graph replay.

### fx40, fx41: expert tiles, a group cap, a higher draft cut

- **fx40** packs the IQ1_S gate / up weights at load into 32-sub-block tiles (`DS4_IQ1_TILES=1`, only on layers whose
  experts are all on a GPU). A micro-bench promised 1.5-2x, but its baseline layout ran at 122 GB/s against the engine's
  real 230-250 GB/s, so the engine gain was small: gate/up 86.6 -> 78.2 us a call, plain +1.2%, drafted +0.7%.
- **fx41** runs expert groups of 5-8 entries through the 4-entry build (`DS4_IQ_NE_CAP=4`); each entry keeps its sums in
  order, so it is exact.
- **Drafter cut CUM 0.1 -> 0.4.** Two-draft rounds kept only 0.6 tokens on average; a higher cut drops the weak second
  drafts. Position-1 acceptance 54% -> 67%. With fx41: drafted 41.3 -> 43.0 (+3.9%), plain +1.4%.

### Where a token's time goes (VTune, per delivered token, four cards summed)

| | plain | drafted |
|---|---:|---:|
| device time | 28.97 ms | 23.90 ms |
| wall time (from tok/s) | 28.9 | 24.0 |
| dense Q6_K mat-vec | 12.57 (43%) | 7.93 |
| IQ1_S gate / up | 3.46 | 4.1 |
| expert down | 2.13 | 2.5 |
| sparse attention | 1.54 | 0.88 |

Device time equals wall time: at batch 1 the layer pipeline runs one card at a time and host submission is hidden.
So the levers are kernel speed or real cross-card parallelism, not host overhead. Dense Q6_K is bandwidth bound
(3 columns cost about the same as 1), and the routed experts are what grow with the verify width
(gate/up 87 / 140 / 179 / 223 / 336 us at 1-5 tokens).

### Probes that closed two doors

- **No peer-to-peer on Windows.** `ext_oneapi_can_access_peer` is 0 both ways and a device-to-device `memcpy` fails.
  A host-staged hop costs +12 / +18 / +34 us over no hop for 20 / 100 / 320 KB. Tensor parallel on this stack would pay
  ~45-50 us a hop, which caps it near the current speed.
- **No same-card kernel overlap.** Two queues, or one out-of-order queue, gain at most 6%, even for two half-empty
  kernels. The shared-expert / routed-expert overlap idea is dead on this driver.
- Side finding: a 27.6 MB read repeated alone runs at ~1,100 GB/s, so the L2 holds about 28 MB.

### fx43: dense Q6_K on 16-lane sub-groups, and the spill fixes

- **Rows spill when a sub-group does more than one.** Every row carries seven 64-bit tile pointers; 4 rows a sub-group
  ran 2x slower. "Lean" addressing (one tile base + 32-bit offsets, x loaded once a chunk) removes the spill and is
  exact, but in the engine it gave only +0.6-0.8% (fx42), against -18% on the bench.
- **16 lanes is Xe2's native width.** One row per 16-lane sub-group, lane `l` doing the 32-lane kernel's lanes `l` and
  `l + 16` with separate accumulators, then `lo + hi` (the xor-16 step done in-lane) and xor 8, 4, 2, 1: the same adds
  in the same order, so the same bits (0 differences across 9 bench variants). Bench: one layer 300 -> 268 us (a plain
  read of the same bytes is 240).
- **The one-query decode attention spilled 3,968 bytes a thread** (VTune `Spill Memory Size`), ~1.5 ms a plain token.
  256 registers for that kernel alone (`DS4_GRF43=1`) removes it. 256 registers for the drafter's Q8_0 mat-vec (it spills
  too) did not pay.
- Engine: plain 34.95 -> 36.2 (+3.3-3.7%, confirmed three times), drafted +0.3 to +2.4% (noisier). Prompt read unchanged.

**Bench gains overstated engine gains 5-10x** on fx40 and fx42, and the bench's copy of the live kernel ran ~30% slower
at 3 columns than the engine's own VTune times (unexplained). Only the engine A/B decides.

### Prompt read: already past the target

| Prompt chunk | 8k, tok/s | 120k, tok/s | Output vs 512 |
|---|---:|---:|---|
| 256 | 774 | 770 | same |
| 512 (live until 2026-11-20) | 808-817 (6 runs) | 867 | - |
| **1024 (live since 2026-11-20)** | **824** | **955** | 8k same; 120k differs from the 4th token (prefill noise, see [serving 11-20](#serving-changes-2026-11-20-sampling-drafts-chunk-1024-conversation-slots)) |

- The prompt runs as four 10-layer stages, one card each; there is no tensor-parallel all-reduce in it.
- The cards are busy ~74% of an 8k read: 16 chunks through a 4-stage pipeline leave a fill / drain bubble of about
  3 / (16 + 3). At 120k (235 chunks) the bubble is ~1%, which is why 120k reads faster than 8k.
- The prompt kernels do not spill (the worst is 1,600 bytes in a kernel at 0.8% of the time), so per-kernel registers
  have nothing left to give there. Time split: routed experts ~58%, sparse attention ~24%.
- Chunk 1024 is +10% at 120k. It went live on 2026-11-20 after the check in [serving 11-20](#serving-changes-2026-11-20-sampling-drafts-chunk-1024-conversation-slots): the
  120k difference is run-to-run prefill noise, and no information leaks inside a chunk.
- In 1 of 6 runs of the 8k read the first two generated tokens differed and the next 14 matched. It looks like a
  near-tie after a long prompt; being watched.

### Measurement trap: a profile that includes the model load

A VTune capture of the whole process showed memory copies as 21% of the GPU time (109.5 GB device-to-host). They are
the model load: about 110 GB of experts uploaded to VRAM. A near-empty profiled run shows the same ~16k copies. Profile
a run long enough that the load is a small share, or subtract a load-only run.

## Serving changes (2026-11-20): sampling, drafts, chunk 1024, conversation slots

All four went live the same night, each with its own rollback copy of the engine config. The served numbers below
are at temperature 1.0 through the HTTP server (4 prompts: code, math, prose, thinking; 400 tokens; seeds fixed).

### Sampling defaults

The engine config had an empty `"sampling": {}` block, left over from benching. An empty block skips the model's
defaults, so a request that sends no temperature ran greedy, and greedy thinking loops: one request spent 16,384
tokens (232 s) repeating a 1,651-token block. The config now sets temperature 1.0 and top_p 1.0 (the model card's
values) and a thinking budget of 8,192 tokens. A hard math prompt then answered in 7,987 tokens at 58.4 tok/s. Served
A/B runs must now send `temperature: 0` to stay deterministic; the CLI is unaffected.

### Sampled drafts (`DS4_DSPARK_SAMPLE=1`, `DS4_DSPARK_QTEMP=0.7`)

By default the drafter proposes its argmax, and verify treats each draft as a point. With `DS4_DSPARK_SAMPLE=1` the
drafter draws each draft from its own distribution at `QTEMP` x the request temperature, and verify accepts against
that distribution, which keeps speculative sampling exact for any `QTEMP`. Draft and accept use separate random
streams. Greedy requests and requests with penalties keep argmax drafts.

| Drafts (48 requests a config) | tok/s |
|---|---:|
| argmax (before) | 62.24 |
| argmax, repeat | 61.99 |
| sampled, QTEMP 0.6 | 63.39 |
| **sampled, QTEMP 0.7** | **63.46 / 63.68** |
| sampled, QTEMP 0.85 | 63.51 |

Every sampled run beat both argmax runs: +2.0-2.6%, about +2.3% at 0.7. Acceptance per offered draft rises and fewer
drafts are wasted. The engine's `--sampler-test 400` (on an open-ended list prompt, so the next token has 64 choices)
reports "the same distribution" on all 4 chains at 0.7 and 1.0. A prompt whose next token is certain makes that test
useless.

### Prompt chunk 1024

| Prompt | Chunk 512 | Chunk 1024 |
|---|---:|---:|
| 108k needle (5 words at 10-90% depth), CLI, A B B A | 873.5 / 873.4 | **959.7 / 958.8** (+9.8%) |
| 31k, CLI | 925 | 1,010 / 1,009 |
| 108k needle, served | - | 995 |

All four needle runs found 5 of 5 with identical text. 1536 and 2048 read 1,035 / 1,024 at 31k, not worth the extra
VRAM. The 2026-11-19 worry (the 120k output differed from the 4th token) was not a chunk bug:

- Long-prompt prefill is not bit-exact run to run at any chunk: 9 fresh runs of one 31k prompt gave 5 different greedy
  openings, all coherent summaries. 8k has been repeatable for days. It is not `DS4_HX_SYNC`, not the copy-engine
  hand-off (`DS4_XFER_MEMCPY=0`) and not the prompt path choice. Token hashes past ~8k are not an A/B check.
- Chunks are split equally (1,200 tokens at chunk 512 run as 3 x 400), and inside a chunk an earlier row's logits move
  when a later row of the same chunk changes. An information test (90 random words, then later in the same chunk
  either a copy of them or other random words) found 22 of 110 hits with the copy against 20 of 110 without: no
  information reaches earlier rows. The coupling is numerical (batch-shaped rounding), not attention seeing the future.
- On this low-bit model a single kernel switch moves perplexity by a few percent (one 1,200-token sequence: 61.81,
  59.12 with `DS4_ATTN_XMX=0`, 58.92 with `DS4_HEAVY_XMX=3`), so perplexity across kernel shapes is noise, not a
  quality gate.

### Conversation slots (`MAYA_DS4_SLOT_KEEP=1`, `MAYA_DS4_SLOT_CAP=8`, `MAYA_DS4_SLOT_RAM_GB=12`)

The engine already had GLM-style conversation slots, but they were off. Without them, any other conversation between
two turns of one (another session, a side request) made the next turn read its whole prompt again: 26k ~30 s, 86k
~100 s. With them the engine logs "took back a 5934-token conversation ... from RAM (0.0 s)"; a state is ~0.02 GB a
6k conversation (the KV is compressed). Interleaved 26k + 19k conversations: the follow-up turn read 111 new tokens
in 17.9 s, against 17.7 s with no other conversation in between.

### Checked and left alone

- Drafter floors at temperature 1.0: 7 conf / CUM pairs all sat inside the base-vs-repeat spread (59.6 / 61.0 tok/s).
  The greedy-tuned floors hold. Per prompt: code ~73-74, math ~62-65, thinking ~59-61, prose ~47-48; the drafter is
  +55% over plain at temperature 1.0.
- The engine's prompt lookup (on in front of DSpark): off vs on, the accepted drafts were identical on every prompt.
  **2026-12-05:** identical because the lookup never ran - sampled drafts switch it off. Fixed by
  [fx93](#prompt-lookup-beside-sampled-drafts-2026-12-05-full-file-edits-21).
- Sampling cost: top-k 64 over 129,280 logits is 143 us a row against 20.8 for greedy, +0.12 ms a verify step;
  plain decode at 8k 33.2 vs 32.8 tok/s.
- Long-context decode is fine: plain 33.2 / 31.5 / 29.4-30.1 / 30.7 tok/s at 8k / 31k / 63k / 120k. One 63k run gave
  18.3, the intermittent slowdown also seen on 2026-11-18; not reproduced in 3 reruns.
- Seeded sampling is deterministic for a fixed draft config, but another draft config consumes the random stream
  differently and gives other tokens, so seeded hashes only compare runs with the same drafting.
- `DS4_SYNC=1` (a debug switch) produces garbage after the first token; do not use it as a diagnostic.
  `DS4_HEAVY_XMX=0` crashes right after warm-up.
- Open: served greedy (`temperature: 0`) cold answers differ run to run even at 6k, with or without slots; the CLI at
  a fixed chunk is bit-identical. Not yet traced (chunk 1024 vs 512, or the server's restore points).

## Decode rounds 5-7 (2026-11-22 / 23): drafter and switches

Nothing from these rounds went live. The short version: the drafter is not where the remaining decode time is.
Stock DSpark at the live floors (`--dspark-conf 0.15`, CUM 0.4) beat or matched every alternative tried, and the
remaining lever is the routed expert kernels in the verify window.

### A multi-prompt yardstick

One prompt's tok/s is not a yardstick for drafted decode. The same build drafts 39.4-51.7 tok/s across four prompts
(1.52-2.08 tokens a round), and a different text path explained an earlier "43.7". Each prompt repeats its own tokens
and speed within ~1%, so the bench is four prompts (a 34-token story start, a list, a 2k document question, a
484-token passage) at 256 tokens, reported as tok/s plus tokens a round and ms a round per prompt. A fifth prompt, a
code edit (rewrite a 1,200-token Python file with one rename), was added in round 7.

### Where a drafted round's time goes

| Part | ms |
|---|---:|
| Draft (3 drafter blocks) | 4.5-5.5 |
| Verify window, ~2.4 tokens | ~36 |
| One plain token, for comparison | 27.6 |
| Sample + rollback + drafter seed | ~1 |

Each extra verified token costs ~8 ms, and two-thirds of that is routed experts: the extra rows bring their own
experts, and the expert kernels run below the read ceiling. Draft and verify cannot overlap: each draft needs the
previous verify's token and its layer 37-39 taps.

### Drafter options

| Option | Result |
|---|---|
| Markov head as Q8_0 (`DS4_MARKOV_Q8=1`, half its bytes) | On the bench args (12k, chunk 512) +2-11% drafted, but from VRAM: the last card then held all 4,224 of its experts instead of 4,216, and the verify window fell 35.9 -> 33.6 ms. The draft step got slower. At the served args (128k, chunk 1024) the card holds 4,180-4,185 either way and Q8 is slower on every prompt, -3% to -44% |
| D1 refit drafter, all tensors (delta onto the pack's drafter) | -2.3% to +2.3% on 5 prompts |
| D1 heads and norms only | -2 to -6%: the refit only works as a set |
| Native MXFP4 drafter experts (in place of IQ2_XXS) | tokens a round +18% / +3% / +1% on 3 prompts, -13% on 2; +3.7 GB the drafter's card does not have |
| `DS4_DSPARK_MAX=3` | neutral; it does not cap the long copy drafts on the code-edit prompt |
| `--dspark-conf` 0.10 / 0.25, CUM 0.3 / 0.5 | identical / identical / flat / -3 to -5% |
| Prompt / n-gram lookup | already in the engine, on in front of DSpark, and adds nothing: switched off, the accepted drafts were identical on 4 prompts (2026-11-20). An offline replay gives 1.02-1.35 tokens a round on the four prompts, and DSpark already drafts 9-13 tokens a round at ~100% acceptance on the code edit (85-94 tok/s) |
| DFlash | no DFlash2 drafter for V4.1 (2026-11-23); RedHatAI's DFlash v1 targets V4 Flash and needs vLLM. At ~8 ms a verified token on this pipeline it would land near ~48 tok/s at best, before the model mismatch |

D1 ([ursuciprian/DeepSeek-V4.1-Flash-1017-DSpark-D1](https://huggingface.co/ursuciprian/DeepSeek-V4.1-Flash-1017-DSpark-D1)) is a self-distilled refit of the checkpoint's drafter, published as an EXL3 overlay. To use it
here the EXL3 tensors were decoded in numpy (trellis states, the codebook, the tensor-core tile order, a 128-point
Hadamard on each side with the sign vectors; correlation 0.9997 against the pack's own Q8_0 copy), and only D1 minus
the stock EXL3 drafter was added to the pack's drafter, so EXL3's rounding cancels. The stock drafter tensors (477 MB)
came out of the 8.3 GB shards with HTTP range requests. D1's attention change turned out to be about the size of
EXL3's own rounding, so it is partly noise; its heads changed 17-22%.

### Existing switches and two small kernels

| Switch | Result |
|---|---|
| `DS4_DRAFT_COST=1` | +1.7% four-prompt mean (-1.5 to +3.9%), one prompt's tokens flipped |
| `DS4_DECODE_TRIM=7` / `=15` | equal / -2 to -4% |
| `DS4_DSPARK_LAZY=0` | -1 to -4% |
| `DS4_IQ_AHEAD=1` | -3 to -22% |
| `DS4_IQ_PERSIST=1` | equal |
| `DS4_IQ_NE_CAP=8` | -20% on the long prompt |
| `DS4_LIGHT_XMX=1` | +2% / -1%, tokens changed |
| Expert row shapes (fx45, `DS4_DN_VAR`, `DS4_GU_VAR`) | plain +0.6-0.9% at best; drafted +1.0% best arm (exact), inside spread |
| Router top-k in one sub-group (fx46), `DS4_ROUTE_FUSE=1/2` | equal; the router is not on the critical path |

## Tensor parallel 2 on Windows (2026-11-23): device-side waits

**Live since 2026-11-23: served decode +30-48% over the 4-stage pipeline, prompt reads ~25% slower.** Two groups of
two cards, each layer's heads and expert columns split between the two cards of a group (`--tp 2` with the uneven 5 / 4
expert split), with no peer-to-peer access between the cards. Every exchange still goes through host USM. What changed
is how a card waits for the other card's half.

Setup as above (four B70s, driver 32.0.101.9175, oneAPI 2026.0, v2 adapter), 128k context, `--reserve-mib 768`, DSpark
drafter. Live settings: `DS4_TP_GGUF_UNEVEN=1 DS4_TP_HOST_FREE=1 DS4_DEVWAIT=7 DS4_MK_SPLIT=0 DS4_DRAFT_DEV=0,1,1`.

### A running kernel can see a host-USM write after all

[M1](#what-made-the-difference) concluded that a kernel already spinning on a host-USM flag never sees a later write,
so every cross-card wait became a host wait followed by a launch. That was too broad. The 2026-11-17 test only tried
plain loads and atomic loads. A fence inside the loop is enough:

| Writer | Reader's loop | Flag seen | Data written before the flag, stale after it | Seen after the write |
|---|---|---|---:|---:|
| host | volatile load | no (2M loads) | 0 of 256 | - |
| host | `atomic_fence(acquire, system)` + volatile load | yes | 0 of 256 | 0.02 ms |
| host | ESIMD `fence<global, invalidate, system>` + load | yes | 0 of 256 | 0.04 ms |
| other card | volatile load | no (2M loads) | **256 of 256** | - |
| other card | `atomic_fence(acquire, system)` + volatile load | yes | 0 of 256 | 0.34 ms |
| other card | ESIMD `fence<global, invalidate, system>` + load | yes | 0 of 256 | 0.27 ms |

The other card writes 256 data words, a system fence, then the flag. LSC uncached-hint loads and LSC atomic loads
without a fence did not see a host write either. Reproducer: [`reproducers/flag-visibility`](../../reproducers/#flag-visibility-can-a-running-kernel-see-a-host-usm-write).

### Why TP 2 was slow: host waits that end in sleeps

TP 2 needs two all-reduces a layer (attention output and expert output), about 80 a token. As host waits they cost
2.3 ms each on average, most of it a Windows sleep after the spin gave up: 10.6 tok/s plain. Spinning longer on the
host (`DS4_HOSTWAIT_SPIN_US=200000`) reached 29.0, still below the pipeline's ~33.

`DS4_DEVWAIT` replaces the host wait with a one-work-item wait kernel on the reading card's queue: an ESIMD loop of
invalidate fence + flag load, then the consumer is enqueued behind it with no host round trip. The bitmask picks the
sites: 1 all-reduce, 2 layer hand-off (`xfer_get`), 4 flag waits; 7 is all three. Later the in-place spin waits
(`wait_at_least`, the drafter's Markov pick) got the plain SYCL fence too, which also works (no hang in two served
runs, speed within noise), but the live config uses the wait kernels.

### Three things that hung it, and the fixes

1. **The drafter's Markov pick spins with no host wait.** Found by a code audit of every cross-card spin. Off with
   `DS4_MK_SPLIT=0` (the pick runs on one card).
2. **Draft blocks on one card push experts onto the CPU lane, and the CPU-lane path hangs under TP.** With all three
   drafter blocks on card 0, that card ran short of VRAM. `DS4_DRAFT_DEV=0,1,1` spreads them, and every expert fits:
   cards 0+1 hold layers 0-18 plus the drafter, cards 2+3 layers 19-39 and the head, 1.0-2.4 GB free a card at 128k,
   0 experts on the CPU lane. The CPU-lane path under TP is still broken.
3. **A queue-lock deadlock with the background GEMM warm-up, short prompts only.** Stacks from `cdb` on a hung run:
   the oneMKL warm-up thread submits to the same queues during the first decode, the SYCL runtime waits on an event
   inside `submit` while it holds the queue's lock, and that event sits behind a device wait. The decode thread's next
   submit then blocks forever. Long prompts never hit it because the chunked prompt path waits for the warm-up first.
   Fix: with device waits on, the decode path waits for the warm-up once before its first launch.

An earlier bisection by wait site "found" the culprit twice; both times it was luck, because the hang was
intermittent. The stacks settled it.

### Results

CLI bench, drafted, 256 tokens, 30 alternating runs, all clean (no hang):

| Prompt | 4-stage pipeline, tok/s | TP 2, tok/s | Change |
|---|---:|---:|---:|
| code edit | 84.7 | 127.8 | +51% |
| story start | 50.6 | 62.5 | +24% |
| 2k document question | 42.0 | 54.7 | +30% |
| 484-token passage | 37.3 | 49.8 | +34% |
| list | 40.3 | 47.8 | +19% |

Plain decode: +4-10% (2k document 33.2 -> 36.6).

Served through Maya's OpenAI server, temperature 0, one request per prompt per arm, fresh server per arm. Two
separate sessions; TP 2's three arms in the second agree within ~4% on short prompts:

| Prompt | Context | Pipeline decode, tok/s | TP 2 decode, tok/s | Pipeline read | TP 2 read |
|---|---:|---:|---:|---:|---:|
| code (LRU cache class) | 66 | 57.0 / 57.4 | 82.6 / 84.1 | | |
| math | 51 | 64.1 / 64.6 | 85.0 / 85.1 | | |
| thinking over a 2.5k passage | ~700 | 58.4 | 79.2 | | |
| prose | 61 | 41.9 | 55.1 | | |
| code edit, 4k characters | ~1.2k | 75.8 | 85.5 | 3.06 s | 2.83 s |
| document summary | 31.4k | 46.9 / 46.5 | 59.3 / 56.8 | 31.0 / 30.9 s | 38.1 / 38.3 s |
| document summary | 99k (68k read new, 31k from the prefix cache) | 46.5 | 61.0 | 70.0 s | 89.6 s |

The live entry, through llama-swap at temperature 1.0: 65.0 tok/s on code, 53.2 on short prose, 84.6 on a follow-up
turn that recalled a code word across a switch to another conversation.

Output: TP 2 sums the two halves in a different order, so its tokens differ from the pipeline's. Answers checked: the
110k needle test 5 of 5 (five different code words), and the served answers read correctly.

### Tried and rejected on top of it

- **Pipelined chunk all-reduce for prompts (`DS4_AR2=2`):** 31k read 38.3 -> 46.5 s, 99k 89.6 -> 94.4 s; decode the same
  (code 82.5 vs 84.1, 99k 61.2 vs 61.0). Off.
- **Spin waits fenced in place instead of wait kernels (`DS4_DEVWAIT=0 DS4_HOSTWAIT=0`):** no hang, same speed. Simpler
  code, but no reason to switch the live config.

### Long context and the slower prompt read (investigated, shelved)

Served at ~119k context: decode 54.3 tok/s, prompt read 778 tok/s (the pipeline reads ~955 at 120k), answer correct.
The CLI bench's 108k decode drop (14.8 tok/s) came from its windows-of-16 prompt path. The server has no
long-context decode cliff.

Why prompt reads are ~20% slower on a 31k read (CLI, chunk 1024: pipeline 31.2 s, TP 2 37.6 s):

| Check | Result |
|---|---|
| Host-timed kernel sums (all cards) | TP 2 77.3 s against 97.6 s for the pipeline. The chunk all-reduce is 12.1 s: 2,720 calls at 4.45 ms. |
| Indexer block | 6.0% pipeline, 5.9% TP 2. Not the cause. |
| All-reduce through host rows, zero-copy, or staged on the copy engine | 37.5-37.9 s each. The cost is waiting, not transfer. |
| Per-card chunk timeline | Layers 0-18 take ~1.1-1.2 s every chunk. Layers 19-39 take ~50 ms a chunk until the last three. |
| Sync wait by split side | The card with 4 of the 9 blocks waits 5.75 ms a sync, the card with 5 waits 3.40 ms. |

- **The long-prompt skip.** Layers from the YOCO source on only write their KV for every chunk before the cut, so for
  most of a long read only layers 0-18 do full work. They sit on the first two cards in both layouts, and the other two
  idle ~90% of the read either way. The pipeline runs the first two cards as two overlapped stages; TP 2 runs them as
  one pair, with a sync every layer of every chunk.
- **The sync floor.** Even the card that never waits on its partner pays ~3.4 ms a sync (FP16 rows to host, CPU sum,
  each card reads the sum back): ~6% of the read.
- **The split.** Each expert's 2304-wide FFN is cut in nine 256-value blocks (the down weights' quant block), so every
  layer goes 5 + 4, the wide card alternating by layer. The imbalance costs only ~1.2 ms a layer-chunk on the critical
  path, ~2% of the read. An exact split needs part of the odd block's weights on both cards (no VRAM) or an extra
  exchange inside every FFN (costs decode more than it gains).
- Not possible here: pipeline for prompts and TP 2 for decode (the weights are placed differently; no room for both).
  Moving layers 0-18 onto the idle cards would be worth ~5% a layer, but each needs ~1.4 GB a card and those cards have
  1.0-1.4 GB free.

Shelved: prompt reads stay ~20% slower in exchange for the decode gain.

### Open

- The indexer and its top-k run in full on both cards of a group (`attn_sel` does not use the member index), and each
  card now holds twice the layers. That context-linear cost is the first thing to look at if long-context decode drops.
- The CPU-lane expert path hangs under TP; it only matters if experts stop fitting in VRAM.
- Kept conversations are saved per layout: the live TP 2 entry uses its own slot folder, so saves from the pipeline
  layout are not loaded into it.

## Decode launch cost (2026-11-24): queues without profiling

**Live since 2026-11-24: decode +4-10% on the CLI bench, about +6% served, prompt reads unchanged.** `dpct` creates
every queue with profiling on (`DPCT_PROFILING_ENABLED` adds `enable_profiling`). On the v2 adapter a dependent kernel
on a profiling queue costs ~7.1 us of GPU time, against ~5.8 us on a queue without it (empty-kernel chain, one card).
A TP 2 token puts about 1,440 dependent kernels on its critical path, so profiling cost ~1.9 ms a token. fx63 builds
the two decode queues without profiling. `DS4_QPROF=1`, or any `DS4_PROF` run, brings the profiling queues back, so one
build serves for the A/B and the rollback. The one tuning step that timed kernels by their events now times them on
the host.

This corrects the [2026-11-18 launch benchmark](#host-launch-cost-is-not-the-limit): on v1 profiling made no difference,
on v2 it does (7.80 vs 6.45 us in the [v2 check](#the-v2-adapter-back-on)), and the cost sits on the GPU between
dependent kernels, not in the host's launch rate.

### Results

CLI bench, same build, `DS4_QPROF=1` (old) against the default (fx63), one run each after a smoke run and repeat;
tokens identical on every pair:

| Prompt | Mode | Old, tok/s | fx63, tok/s | Change |
|---|---|---:|---:|---:|
| 484-token passage | drafted | 48.18 | 51.61 | +7.1% |
| 2k document question | drafted | 54.90 | 58.68 | +6.9% |
| story start | drafted | 63.85 | 66.39 | +4.0% |
| code edit | drafted | 125.65 | 127.31 | +1.3% |
| 2k document question | plain | 35.82 | 39.55 | +10.4% |
| story start | plain | 38.42 | 41.56 | +8.2% |

Prompt read unchanged (2k document 156.6 vs 157.3 tok/s).

Served through Maya's OpenAI server, temperature 0, a fresh server per arm, order old / fx63 / old / fx63. Only the
prompts whose tokens matched in all four loads are counted:

| Prompt | Old, tok/s | fx63, tok/s | Change |
|---|---:|---:|---:|
| short warm-up prompt | 55.1 / 55.0 | 57.8 / 58.8 | +6.0% |
| prose | 54.7 / 55.0 | 57.8 / 57.9 | +5.5% |
| math | 83.0 / 84.7 | 86.9 / 87.8 | +4.2% |
| code (LRU cache class) | 82.3 / 82.6 | 83.9 / 83.7 | +1.7% |

The 31k document read ran at 828 tok/s in all four loads. The thinking, code edit and long-context prompts gave
different tokens between two loads of the *same* build (served greedy output does not repeat at length on this
engine, an open issue), so their speeds are not compared. The live entry was checked through llama-swap after the
switch: two identical temperature-0 replies.

### Where a TP 2 token's GPU time goes

Plain decode, GPU ms a token summed over the four cards (profiling marks, so a little inflated):

| Part | ms |
|---|---:|
| start to compressor (hyper-connections, norms, q / kv projections) | 13.0 |
| routing + shared expert | 10.1 |
| MoE sum across the pair | 8.6 |
| attention sum across the pair | 7.9 |
| output projections | 7.5 |
| routed experts, gate / up | 5.3 |
| routed experts, down + rest | 4.9 |
| sparse attention | 4.8 |
| indexer | 2.2 |
| hc_post | 1.9 |
| post | 1.8 |
| **total** | **68.0** |

The two sums are ~24% of it, but most of that is a card spinning until its partner arrives; an outside review put
the exposed cost at 5-20 us a sum. The indexer is not a lever at this context.

### Tried and rejected in the same round

- **Fused put + wait + sum for decode (`DS4_AR2_DECODE=1`):** output differs every run (stale reads). An all-lane
  acquire fence did not fix it, and a release / acquire handshake (`DS4_AR2_DECODE=2`) hangs on the first sum. Parked;
  the split put / wait / sum stays.
- **The routing-answer wait on the GPU (fx64, `DS4_DEVWAIT` bit 8):** tokens exact, no gain (41.53 / 40.83 tok/s
  plain). Fewer than 4,096 of ~10k checks ever blocked: the answer is almost always there before the host looks.
- **Queue drains around the verify window:** equal or slower once warm. The first "faster" run was a cold start.
- **Re-record and `exec.update` a graph every token** (micro-benchmark, 1,440 kernels with per-token arguments):
  re-record 1.59 + update 3.34 + replay 0.64 us a kernel, against 6.09 eager. The update costs the host nearly what
  launching does, so this shortcut is worth ~7% at best.
- **Eventless launches:** ~0.6 us a kernel (~3-4%), but ~140 launch sites plus two kernel libraries. Not done.
- **The remaining profiling queues:** the chunk and all-reduce queues only run on the prompt path, and prompt reads
  did not move with fx63.

### Next move: replay the decode as fixed graphs

The same micro-benchmark replays a static 1,440-kernel graph at **0.55 us a kernel, against ~6 us eager.** The GLM
and Flash-Next ports already decode this way. Graphs can't take per-token arguments without the costly update above,
so the port is:

1. Move the per-token values (position, sequence numbers, slot and flag targets) into device memory, written once a
   token, so every kernel's arguments stay fixed.
2. Record one graph per layer and shape (plain decode and each verify width), the way the GLM port keys its layer
   graphs.
3. Keep every wait inside the graph on the device. The device-side waits from TP 2 and fx64 already do that; any host
   wait left on the decode path has to go.

This is a multi-day port. How much of the ~5.5 us a kernel a real token gets back is not measured yet; the first step
is a launch timeline of one token to bound it.

**Update 2026-11-27:** measured, and much smaller than this: replay only helps kernels shorter than a launch. See
[part 3](#graph-replay-works-but-not-for-kernels-this-size).

## Decode launch cost, part 2 (2026-11-25 / 26): a context per card

**Live since 2026-11-26: CLI decode -14% a round plain and -6.5% drafted, served +5-12% on the prompts that repeat,
prompt reads unchanged, tokens identical.** Each of the four card threads spent 14-16 ms of a token queueing about 800
kernels, ~17-19 us a launch, while a bare launch on this machine costs ~6 us. The cause is that all four threads
launch into one SYCL context: `dpct` builds every queue in the platform's default context, which spans all four cards,
and a lock inside it makes the threads wait for each other. fx78a creates the decode queues in a context of their own
card instead (`DS4_QCTX=1`; unset, the queues are the old ones). Mean host time a launch: 18.8 -> 11.3 us.

### Finding it

- **The launch path, not the engine (VTune, 11-25).** Every launch is `submit_kernel_direct_with_event_impl` ->
  `urEnqueueKernelLaunchWithArgsExp` -> the v2 adapter -> `zeCommandListAppendLaunchKernel`. About half of it is the
  driver's append and most of the rest is SYCL's per-launch event. The engine's own host functions barely register.
- **Not the argument size (fx77a / fx77c, host time around each launch, `DS4_ARGSTAT=2`).** A plain 2k-prompt run makes
  595,857 launches with 148 B of arguments on average. Mean 18.8 us a launch: 18.2 us at up to 64 B, 19.0 at up to
  256 B and 512 B, 29.6 at up to 1 KB (4,458 launches). A 32 B kernel costs 17.7 us.
- **Not the number of live allocations,** and not the driver: [launch-contention](../../reproducers/#launch-contention-threads-launching-into-one-sycl-context-slow-each-other-down)
  shows 6.3 us with one thread, 13-14 us with four threads in one process, 6.2-6.4 us each with four processes at once,
  and 7.8 us with four threads that each have their own context.

### Results

CLI bench, 2k-document prompt, the same build with the switch off and on, interleaved, 2 runs each. Tokens identical in
every run (the switched-off build also matches the previous live build: 24.36 / 24.27 plain, 36.30 drafted):

| Mode | Off, ms a round | `DS4_QCTX=1`, ms a round | Change | tok/s off -> on |
|---|---:|---:|---:|---:|
| plain | 24.25 / 24.68 | 20.89 / 20.85 | -14% | 40.9 -> 47.9 |
| drafted | 36.26 / 36.47 | 33.89 / 34.32 | -6.5% | 57.6 -> 61.4 |

Mean host time a launch with the switch on: 11.3 us plain, 12.5 drafted (was 18.8).

Served through Maya's OpenAI server, temperature 0, a fresh server per arm, order old / new / old / new. Tokens were
identical in all four loads on the first five prompts:

| Prompt | Old, tok/s | New, tok/s | Change |
|---|---:|---:|---:|
| short warm-up prompt | 52.8 / 54.4 | 58.3 / 59.6 | +10% |
| second warm-up (prose, 128 tokens) | 58.3 / 59.7 | 66.3 / 65.9 | +12% |
| prose | 57.9 / 59.7 | 65.5 / 65.4 | +11% |
| math | 88.0 / 89.3 | 93.6 / 93.7 | +6% |
| code (LRU cache class) | 83.8 / 87.1 | 89.6 / 89.5 | +5% |
| thinking (tokens differ between loads) | 86.0 / 83.4 | 90.0 / 90.3 | +6% |

The code edit, 31k and 68k-new-token prompts gave different tokens between two loads of the *same* build (the known
served-greedy repeat issue), and their speeds moved by about as much as the noise, so they are not counted. Prompt reads
didn't move: 31k at 827 / 828 tok/s, 68k at 757 / 758. No errors in the engine logs, the long reads included. The live
entry was checked through llama-swap after the switch: running the new build, code-word recall across a conversation
switch correct.

### Why a context per card is safe here

A kernel in a card's own context can use that card's device memory and host USM allocated in the default context, but
**reading another card's device memory from it is a `DEVICE_LOST`** ([ctxx](../../reproducers/#launch-contention-threads-launching-into-one-sycl-context-slow-each-other-down)).
This engine never does that on the decode path: card-to-card hand-offs go through pinned host memory and the
cross-card waits are flags in host USM. Only the decode queues move. Weights, loads and the prompt-path queues stay in
the default context, and the peer all-reduce that does read a partner's memory is HIP-only and not in the SYCL build.

### Tried on the way, not live

- **Eventless launches through the `dpct` wrappers (fx73, 82 sites):** exact, no gain (plain 25.74 / 26.50 -> 25.74 /
  25.62 ms a round). The 11-24 micro-benchmark's ~3-4% didn't show up in the engine.
- **Pre-queueing plain decode (fx74, `DS4_PREQ=2`):** the first two cards queue token n+1's layers behind a GPU wait on
  a host-USM gate while token n finishes, and the host opens the gate once the token and its Engram rows are known.
  Plain +16% (37.4-40.0 -> 44.3-46.2 tok/s), tokens identical in 10 of 10 runs, measured before fx78a. Staged, not live:
  the served mode is drafted, and a pending window needs a watchdog first.
- **A verify window's size and position on the device (fx75):** the routers, KV ring writes, compressor groups, RoPE
  finishes and decode attention windows read T and p0 from a small device struct, so a window can be queued before
  they're known. Exact, including a test that feeds the host path wrong values. A window launched wider than it is costs
  ~0.7 ms a padded row up to 7 rows, then a step of ~8 ms at 8.
- **Pre-queueing a drafted verify window (fx76a):** exact, but +1.3% over padding alone and -6% against no padding.
  The gate opens 2.4 ms after the window is prepared, while its 13.3 ms of launches are still being queued.
- **Queueing it earlier on a second queue (fx76c):** hangs. A kernel spinning on a host flag blocks every other queue on
  the card, whatever the priorities ([spin-blocks-queue](../../reproducers/#spin-blocks-queue-a-spinning-kernel-blocks-every-other-queue-on-the-card)).

Launches still cost ~11 us against ~6-8 us bare, and the drafted round is still mostly launch-bound. The graph replay
[plan](#next-move-replay-the-decode-as-fixed-graphs) still stood then; [part 3](#graph-replay-works-but-not-for-kernels-this-size) measured it smaller.

## Decode, part 3 (2026-11-27): a small live bundle, then a plateau

**Live since 2026-11-27: CLI drafted about -3% a round over 11-26 (33.89 / 34.32 -> 33.09 / 33.21 ms) in two steps, served +0-1.5%, tokens identical.**
After that, every remaining lever inside the engine measured small or negative. Below: where the round's time goes and
why the kernel work stopped paying.

### What went live

All on a 2k-document prompt, drafted unless marked, tokens identical in every run:

| Change | Switch | CLI, ms a round | Served |
|---|---|---|---|
| Drafter block hand-offs through each card's host-mapped rows and a flag, no runtime copy or host wait (an existing switch, untested on SYCL until now) | `DS4_DECODE_TRIM=8` | 34.13-34.23 -> 33.66-33.74 (-1.2%) | +0.0-0.6% |
| Rollback restores launch with a pointer to a per-card device copy of the batch, uploaded only when it changes (fx82) | `DS4_RB_TAB=1` | within noise | - |
| The dense Q6_K GEMV path reuses the int8 rows its producer already wrote instead of rounding x again (fx88); also turns on the two producer sites that write them | `DS4_PREQ_GG=1`, `DS4_DECODE_TRIM=11` | 33.41 -> 33.16 (-0.75%), plain 21.61 -> 21.31 (-1.4%) | bundled below |
| Each card's submit thread pinned to its own core (fx87) | `DS4_WORKER_CPUS=4:6:8:10` | 33.50 -> 33.23 (-0.8%) | bundled below |

The last two went live together: CLI 33.43 / 33.34 -> 33.09 / 33.21 ms a round. Served on six fresh loads, on the
prompts whose tokens repeat in every load: warm-up 67.5 -> 68.5 tok/s, second warm-up 66.5 -> 66.5, code 90.7 -> 90.6,
prose 65.7 -> 66.2, math 94.3 -> 94.4.

fx88's cause is worth knowing. The GEMV for the quantized-GGUF format always rounded x to int8 itself and ignored the
rounded rows a fused producer had already written. That is why the earlier "round in the producer" switches were exact
but slower: extra rounding work and no launch cut. Each launch cut saved ~3 us of round time, not the ~11 us a launch
costs on the host, because stage A (the first two cards, launched by the host) is only partly launch-bound.

### Graph replay: works, but not for kernels this size

A stand-alone model of the decode (4 threads, a context per card, stage A on cards 0 and 1, stage B on cards 2 and 3
behind an ESIMD spin on stage A's host-USM flags, a per-card round counter so the graph stays static) shows:

- A recorded graph that holds the spin hand-offs replays correctly in per-card contexts, and resubmitting a graph that
  is still running is allowed (the submit waits for the previous replay). Recording takes 7 ms and finalizing 63 ms for
  4 x 803 kernels, once.
- Tiny kernels (~1.9 us): eager 7.21 ms a round, graph **3.05**. Host submit drops to 0.08-0.24 us a kernel.
- Engine-sized kernels (~10.8 us): eager 17.29 ms, graph 17.30, either one pre-queued 17.06. Larger ones: all equal.
  **Once kernels outlast a launch, replay saves nothing.** The gap between queued kernels is the same either way.

In the engine, since fx78a, a card thread's enqueue time is about equal to its stage's GPU time (plain 8.8-10.6 vs
~9.4-10.2 ms a token, drafted 13.2-14.6 vs ~13.5). So replay can only take the stalls where runs of tiny kernels get
ahead of the host: about 5% plain and 3-5% drafted. A drafted window also changes shape every round, so it needs one
graph per window width on the device-side window path. This corrects the 11-24 estimate above (0.55 vs ~6 us a
kernel), which came from tiny kernels.

### Gates and wake-ups: closed

- **Stage A queued early behind a Level Zero event (not a spinning kernel):** the other queue on the card still can't
  finish until the gate opens, with one context or two. The B70 has a single compute engine, and any device-side wait
  holds it ([details](../../reproducers/#follow-up-2026-11-27-a-level-zero-event-gate-blocks-the-other-queue-too-and-the-b70-has-one-compute-engine)).
- **Rollback launches cost 150-370 us each** (against ~11 us normally), ~2.1 ms in a rejected window. A launch onto an
  idle card is slow ([idle-wakeup](../../reproducers/#idle-wakeup-the-first-launch-onto-a-card-that-has-been-idle-is-slow)),
  but a keep-alive thread that puts a no-op on every card every 0.5-1 ms made decode slower (drafted 34.45-34.92 vs
  34.02-34.21 ms a round; it competes with the submit threads) and left rollback launches slow. So the wake-up is not
  the cause. A rarely used kernel is not it either (6.1-6.4 us after 800 other launches). The cause is still open;
  fx82 above halves the cost.

### The dense GEMVs: memory-bound in decode, so faster kernel math does nothing

A device trace (PTI) of drafted rounds, per card: GPU compute is ~13.8 ms of a ~33 ms round. The dense Q6_K GEMV is
the largest kernel family (29% of GPU time) and reads ~5.9 GB a round. In decode, at the live verify width of 3
columns, a layer's six dense launches run at ~400-430 GB/s (the small last one ~310), against a single-launch read
ceiling of ~578 GB/s at 17 MiB ([read-ceiling](../../reproducers/#read-ceiling-how-fast-can-one-kernel-read-a-buffer)).

| Launch (one card's share) | MB | us in decode | GB/s |
|---|---:|---:|---:|
| wq_a + wkv (one launch) | 7.5 | 18 | 418 |
| wq_b | 17.2 | 41 | 420 |
| wo_a (all groups) | 13.8 | 32 | 430 |
| wo_b | 17.2 | 40 | 430 |
| shared w1 + w3 | 8.6-10.8 | 21-28 | ~400 |
| shared w2 | 4.3-5.4 | 14-17 | ~310 |

Two exact kernel changes, both rejected:

- **Next-chunk prefetch (fx89, `DS4_Q6K_PF=1`):** each sub-group loads chunk n+1's weights before chunk n's math.
  Drafted 33.13-33.51 -> 33.42-33.53 ms a round, plain 21.09 / 21.75 -> 21.99 / 21.85. The extra registers cost more
  than the overlap gains.
- **Two rows per 16-lane sub-group sharing the x loads (fx91, `DS4_Q6K_R2`):** an in-engine bench of the real tensors
  showed big wins at 4 columns with the weights hot in cache (wq_b 33.7 -> 24.9 us, wo_a 24.0 -> 15.9, w1 + w3
  23.3 -> 14.3, outputs bit-identical). The engine didn't move: drafted 33.32 / 33.13 -> 33.45 / 33.19 / 33.11 ms a
  round, plain 21.30 / 21.31 -> 21.41 / 21.43. The decode trace explains it: with fx91 on, the same launches are
  **~2% slower** (31.3 -> 32.1 us on a stage B card). In decode each weight is read once a round from DRAM, and the
  hot-cache bench measured an instruction cost that decode never sees.

Lesson: **bench decode GEMVs cold, or check them in a device trace of the real run.** Timing the same weights back to
back reads them from L2: bench figures came out at 1,050-1,160 GB/s, double the DRAM peak.

### The drafter is GPU-bound too

The drafting step (~5.0 ms of the round) is ~134 kernels with ~4.65 ms of GPU work:

- the DSpark blocks in sequence on cards 0 and 1: ~3 ms, of which the int8 GEMVs are 1.6;
- the head, split over two cards: 0.5 ms;
- the Markov bias steps on one card: 5 x 120 us (splitting them over two cards needs a cross-card spin that drafted
  mode can't use);
- sampling: 0.18 ms.

A drafter-only graph could save ~0.4-1 ms at most.

### Where that leaves decode

A drafted round is ~33.1 ms: drafting ~5.0, verify ~26.5 (stage A host-paced at about its GPU time; stage B queued
ahead and GPU-paced), rollback and seed ~1.5. What's left inside this engine is stage A graph replay (multi-day,
~3-5% CLI; served gains have come in at about half the CLI gain) and ~0.5-1% of fusions. A bigger step needs a
submission layer below SYCL or a persistent kernel. Parked here.

## Prompt lookup beside sampled drafts (2026-12-05): full-file edits +21%

**Live since 2026-12-05 (fx93): at temperature 1.0, a full-file code edit decodes at 144-146 tok/s instead of 120,
same text.** The engine's prompt lookup (it drafts the tokens that followed an earlier repeat of the context) had been
switched off for every sampled request since sampled drafts went live on 2026-11-20.

### Why it was off

Each round, the engine weighed the lookup's proposal against DSpark's drafts, and only took the lookup when its first
token matched DSpark's first draft. With `DS4_DSPARK_SAMPLE=1` that first draft is a random draw, so the choice would
hang on a draw and the output would no longer follow the model's distribution. The code skips the lookup whenever
drafts are drawn, which is any request with a temperature above 0 and no penalties. The server's default temperature
is 1.0, so served requests got no lookup.

The A/B on 2026-11-19 ran at temperature 0 (+2% on a code edit), and the 11-20 check at temperature 1.0 found
"accepted drafts identical on every prompt". Both were true, and the second was identical because the lookup never ran.

### The change

The choice between the lookup and DSpark now happens before DSpark draws, and uses only the lookup's proposal, its
match length and the draft policy's history: an average of DSpark's recent windows (1 + drafts verified, 1 for a round
with none confident), counted after 8 drafted rounds. When the lookup wins, the round skips the drafter, as a round
where DSpark rests already does. Verify takes the lookup's tokens as points and keeps a draft d with probability p(d),
so every token is still the model's own draw. Nothing in the choice depends on this round's random numbers. Off
switch: `DS4_LK_PREDRAW=0`. Temperature 0 keeps the old path. The change is ~40 lines in `ds4_main.cpp`.

### Numbers

Same build, the switch on and off, served at temperature 1.0, thinking off, warm, 3 reps each, using
[the agentic bench](../../qwen4-35b-a3b/#the-agentic-bench):

| | Off | On |
|---|---:|---:|
| Full-file edit, 2,600 tokens out | 120.5-120.8 tok/s | **145.8-146.5** (+21%), same text |
| Rounds that verified lookup drafts, whole run (edits and edit-tool JSON) | 1 of 2,315 | 677 of 1,308 |
| Tokens a round, lookup rounds | - | 13.8 (12.8 of 13.2 drafts kept) |
| Tokens a round, DSpark rounds on the edit | 5.4-5.5 | 5.4-5.5 |

The edit-tool JSON answers came out at different lengths with the switch off and on (sampling), so their tok/s
don't compare. Per request, the round log shows the slower one (474 tokens) took only 12 lookup rounds; it was slow
because DSpark kept 2.9 tokens a round on that text.

For reference, the same server at temperature 0, where the old path already ran the lookup: full-file edit 123 tok/s
with the lookup off, 135-140 on. After going live, through llama-swap at temperature 1.0: edit 144-146, short answer
59-60, explain 66-67 (before: 57-60 and 69-71).

The gain is far smaller than the same idea on [Qwen4-35B-A3B](../../qwen4-35b-a3b/#6-copy-drafting-for-agentic-coding-2026-12-05)
(~3x), for two reasons: DSpark already copies well (5.5 tokens a round on the edit, against at most 2 for Qwen4's
one-draft MTP), and
every extra token in a DeepSeek verify window costs its own routed experts, while a verify window here is capped at
16 tokens.

Also live since 2026-11-29 (fx92): restoring a saved conversation selects each tensor-parallel member's own card
before copying its state back. No speed change.

## What made the difference

1. **Cross-card flags: wait on the host, then launch (M1, decode 0.03 -> 19.9 tok/s).** Maya hands data between cards
   through flags in host USM that a kernel busy-polls. On this stack a kernel that is *already spinning* on a host-USM
   flag never sees a later write, whether it comes from the host or from another card. Volatile loads are served from its cache. A
   system-scope atomic load is worse: the host then reads the old value, because IGC lowers the load to
   `atomic_or(0)` and the stale value is written back. A kernel *launched after* the write always sees it. The fix is to wait for the flag on the host and then
   launch the consumer. It touches four sites: the layer hand-off, the flag waits, a token's CPU-lane answer, and a window's. The
   fix also makes the Windows put submit at once with `ext_oneapi_prod()`. Before it, every card-to-card hand-off cost about 15 s.
   A 3,000-round ping-pong test of 256 KiB payloads found 0 stale words.
   **Correction (2026-11-23):** "never sees a later write" holds for plain and atomic loads only. A system-scope fence
   before each load (SYCL `atomic_fence(acquire, system)` or ESIMD `fence<global, invalidate, system>`) makes the
   write and the data before it visible within ~0.3 ms. That is what made tensor parallel 2 work.
2. **Cross-device event waits fail on Windows Level Zero, even in one shared context.** `ext_oneapi_submit_barrier`
   on another card's event reports `OUT_OF_RESOURCES` / `OUT_OF_DEVICE_MEMORY` with 3 GB free. All 25 such barriers
   are host `wait()`s now, as in the GLM port.
3. **The IQ lookup tables reached every kernel as host addresses.** `dpct` turned `.get_ptr()` into plain arrays, and that was the cause of
   the DEVICE_LOST crashes. Now each device has its own USM copy.
4. **Prompt chunk 512 (39 -> 112 tok/s at 8k).** With a 10-layer-per-card pipeline, one 4096-token chunk keeps one card
   busy at a time. N chunks overlap like a 4-stage pipeline, ideally 4n / (n + 3) of one card.
5. **XMX sparse attention (112 -> 211).** The prompt attention ran on F32 tiles because the `dpct` port of CUDA's 16x16x16 WMMA
   does not JIT on Xe2: A tiles are 8 rows there. The rewrite uses f16 `joint_matrix` 8x16x16 with sub-group 16.
6. **XMX heavy experts (211 -> 280).** Experts with 64 or more rows in a chunk now run a dequant-into-shared-memory
   `joint_matrix` GEMM in place of the F32 tiles. One work-group covers an expert and 128 output rows (8 sub-groups of 16), with B tiles
   packed in SLM, 32 rows a pass. The two IQ1_S sub-block scales are folded into B, which is exact in f16 because code x scale <= 135.
   Switch: `DS4_HEAVY_XMX` (0 off, 1 both halves, 2 gate/up only, 3 down only).
7. **Hand-off copies on the copy engine (fx31, 8k 282 -> 765).** A ~33 MB copy into host USM from at most 64 work-groups
   of kernel stores took ~1.0 s a chunk. A queue `memcpy` takes ~10 ms. Profilers that time kernels by name will
   show this as ordinary kernel time, so it looked like work rather than a bubble. Only the classified
   timeline showed that the last stage was waiting on it.
8. **No host stalls inside a drafted round (fx33 + `--reserve-mib 768`, round 60.1 -> 50.7 ms).** `dpct`'s pitched
   copy frees its temporary buffer in a `host_task` that stalls the queue, and a layer that owns even one unused
   CPU-lane expert waits for the CPU every token. Plain per-row copies and a smaller reserve remove both.
9. **Kernels sized to the verify window (fx35, +1.9% drafted).** Exact-width dense Q6_K templates, and the router's
   one-launch-a-token path for windows of up to 8 rows.
10. **A dense Q6_K layout made for sub-group block loads (fx37, drafted +7%).** The weights are re-packed at load so
    each lane's words are contiguous. Bandwidth, not arithmetic, set the dense time.
11. **256 registers where a kernel spills, and nowhere else (fx38, fx43).** The global large-register option helped the
    prompt and hurt decode; per kernel it helps both. VTune's `Spill Memory Size` column finds them.
12. **16-lane sub-groups for the dense mat-vec (fx43, plain +3.3%).** Exact, by doing the 32-lane kernel's two lanes
    per lane and folding the xor-16 step in-lane.
13. **The v2 adapter's deadlock has an off switch** (`UR_L0_V2_DISABLE_ZE_LAUNCH_KERNEL_WITH_ARGS=1`).
14. **Tensor parallel 2 with device-side waits (2026-11-23, served decode +30-48%).** A wait kernel that fences each
    turn replaces ~80 host waits a token (2.3 ms each, mostly Windows sleeps), plus three hang fixes.
15. **Decode queues without profiling (2026-11-24, +4-10%) and in a context of their own card (2026-11-26, plain -14% a
    round, drafted -6.5%).** Four threads launching into one shared SYCL context wait on each other inside it.

## Bugs found on the way

### JIT drops stores from size-1 `joint_matrix` arrays

The first heavy-down kernel wrote nothing. Its accumulators were `joint_matrix acc[4][1]`, one role, and the
stores from them were silently dropped. The 8k read looked fast at 267 tok/s, but the output was wrong: rel L2 0.79 and top-5
overlap 1 of 5. The same code with two roles (`acc[4][2]`) stores correctly. The down kernel now carries a dummy second
role that is never stored (fx26c). It costs nothing measurable. **Anyone porting a WMMA kernel with a single
accumulator column should check that the output is written at all.**

### Faster kernels expose the Level Zero v2 adapter deadlock

With the heavy-expert kernels on, about half of the 8k reads hung under the default (v2) adapter. That held for both halves and for gate/up only. The bug
is not in the kernel: a check mode that ran the F32 reference on every call (about 400 calls) found every result
correct, up to the hang. A watchdog (`DS4_WATCH=<s>`, below) dumped every thread's stack after 60 s without
progress. Every card's host thread was blocked in `zeCommandListAppendLaunchKernelWithArguments` on SRW locks in
`ze_intel_gpu64.dll`. This is the deadlock in [reproducers/l0-deadlock](../../reproducers/README.md#l0-deadlock-level-zero-hang-with-several-submitting-threads--onemkl),
reported as [intel/llvm#23530](https://github.com/intel/llvm/issues/23530). Here it triggers without oneMKL `gemm`,
from plain SYCL kernels on four submitting threads. The faster kernels make submissions denser, which makes the race
likelier.

**Workaround: the v1 adapter** (`SYCL_UR_USE_LEVEL_ZERO_V2=0`, plus `UR_LOADER_USE_LEVEL_ZERO_V2=0`). It passed 7 of
7 8k reads, against about 50% stalls on v2. The GLM port already runs v1. The engine's speed on v1 against v2 is not
measured, because v2 does not finish reliably. On the llama.cpp fork, v1 was slower
([rejected-ideas](../../rejected-ideas/)). **Open caveat:** on Windows, v1 has been reported to lose the device
on the first job after the GPU has idled ([lc0#2473](https://github.com/LeelaChessZero/lc0/issues/2473)). **Idle test, passed (one run):** in serve mode,
an 8k request, then 2k after 60 s idle, 8k after 300 s, 2k after 600 s. All four answered, none lost the device:
8k 281.3 / 288.1 tok/s, 2k 211.4 / 211.4, 8 generated tokens at 30.6-30.9 tok/s. The watchdog fired once while the
server sat idle (no layers to run, a false alarm in serve mode), and the process threw its known teardown exception at
`QUIT`. Longer idle gaps (hours) are still untested.
If it fails, the fallback is a process-wide lock around kernel submission on v2, the same workaround the llama.cpp
cross-card pipeline uses.

### Smaller ones

- `dpct` mapped every `cudaStreamQuery` to "done" (11 sites, `DPCT_CHECK_ERROR(q->ext_oneapi_empty())` returns the
  error code, not the bool). Real, fixed, but not the cause of the stall it was suspected of.
- `CompBatch` was passed by value at 2,820 bytes, over the 2 KB kernel-argument limit. It is now passed through a USM slot. This was the drafter's JIT crash.
- The teardown exception at exit: the "no helper queue" sentinel was `&dpct::get_in_order_queue()`, which returns the
  queue of the *current* device, so the comparison failed on any thread that had switched device and the cleanup
  freed a queue it did not own. The sentinel is now captured once (fx29). The exception is gone. The process still
  exits with code 116 after printing its results; the source is unknown.
- `DS4_DSPARK_CONF` is declared and never read. The drafter floor is the CLI flag `--dspark-conf`.
- The `ds4` CLI feeds the prompt `--window` tokens a call (default 16). The chunked prompt path needs one feed of at least
  512 tokens, so every CLI prompt number before 2026-11-18 was windows of 16 (about 23 tok/s at 2k and 8k).

## Tried and rejected

| Idea | Result |
|---|---|
| System-scope atomic loads for the cross-card flags (fx13, fx15) | no change / the first hand-off hangs forever (see above) |
| Host-wait spin budget and wait counters (fx18) | 28.1 -> 28.4 tok/s, noise; fewer than 4,096 waits blocked in a whole run, so decode is not waiting on hand-offs. Event hand-offs (32 us vs 213 us in the ping-pong test) would not pay for decode |
| Q6_K GEMV rewrite, 2 rows a sub-group + aligned loads (fx17) | bench -5 to -21%, engine 28.2 -> 25.3-27.1; multi-column path changed tokens. The bench was miscalibrated: a hand-written `dp4a` compiles far worse than the `dpct` form, and the engine launched with `use_root_sync` |
| Q6_K per-row and block-interleaved repacks | slower than the original layout on every shape; 128-row SoA tiles won (kept, above) |
| XMX for the light experts (fewer than 64 rows, fx22, opt-in `DS4_LIGHT_XMX`) | 8k 211 -> 199, 2k 146 -> 125: too few rows to fill the tiles |
| Restructured heavy kernel alone (fx26: scale fold, one accumulator per tile) | did not fix the empty down output; the second role (fx26c) did |
| Host waits around every heavy launch (fx27, `DS4_HX_SYNC`) | did not stop the hang. Off is +1.5% on the v1 adapter (8k 281 -> 286 / 283), so the served config runs `DS4_HX_SYNC=0` |
| Engram reads as the hang cause | wrong; the stacks put it in the driver |
| Prompt chunk 256 | hung at 8k before fx31; finishes on the fx31 build (752 tok/s, one run), slower than 512 |
| Fewer host launches as the decode lever (launch benchmark) | ~7.5 us a launch however launched; the host already runs ahead of the cards inside a layer. On v2 the profiling queues were part of the cost: see [decode launch cost](#decode-launch-cost-2026-11-24-queues-without-profiling) |
| `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` | 7.5 -> 5.1 us a launch, but decode hung in 3 of 4 runs |
| Dense Q6_K with 4 output rows a work-item (`DS4_Q6T_MC=2`) | about 2x slower than exact width at every verify size |
| Cost-based draft cut (`DS4_DRAFT_COST=1`) | -4%, same tokens |
| Looser drafter floor (CUM 0.05) | -3 to -4% |
| Replicate waits as the next lever | ~0.55 ms a round: too small to pay first, parked |
| Tensor parallel 2, uneven split (`DS4_TP_GGUF_UNEVEN=1`) | loads, then hangs in threads mode (above); parked |
| Global large-register JIT option | 8k read +14% but drafted decode -2.5%; applied per kernel instead (fx38, fx43) |
| 256 registers on the light prompt experts' 16-row form (fx38b) | 780 vs 780 tok/s |
| 256 registers on the drafter's Q8_0 mat-vec (`DS4_GRF43` bit 2) | spill gone, no speed (43.49 vs 43.74) |
| Lean dense addressing by shape / everywhere (fx42 `DS4_Q6K_LEAN=1` / `=2`) | plain -1% / +0.8%; superseded by the 16-lane kernel |
| Expert down kernel on 16-lane sub-groups (fx44, `DS4_DN16=1`, exact) | plain 36.11 / 36.16 vs 36.14 / 36.16: no gain; the gate/up 16-lane rewrite skipped with it |
| Persistent dense kernels (fixed sub-groups walking rows, with or without next-row prefetch) | 5-20% slower on the bench |
| `DS4_IQ_AHEAD=1` | drafted -25% |
| Drafter on the last card (layer split 10, 11, 10, 9) | 60 experts no longer fit VRAM and went to the CPU lane; output changed |
| IQ lookup tables in device USM instead of shared USM (fx39) | flat, tokens identical |
| `--reserve-mib` 2048 / 3500 (VRAM paging check) | 780 / 772 vs 780: not paging |
| Prompt chunk 256 on the round-4 build | 8k 774, 120k 770 vs 812 / 867 |
| Two queues, or one out-of-order queue, on one card | at most +6%: the driver serializes them |
| Markov head as Q8_0 (`DS4_MARKOV_Q8=1`) | the bench gain was the last card fitting all its experts; at the served args -3% to -44% |
| D1 refit drafter, all / heads and norms only | -2.3% to +2.3% / -2 to -6% |
| Native MXFP4 drafter experts | mixed tokens a round, +3.7 GB VRAM |
| More prompt / n-gram lookup | the engine's lookup is already on and adds nothing; DSpark already copies (9-13 tokens a round on a code edit). **Corrected 2026-12-05:** measured at temperature 0 only; at temperature > 0 the lookup was off, and turning it on there is +21% on edits ([fx93](#prompt-lookup-beside-sampled-drafts-2026-12-05-full-file-edits-21)) |
| `DS4_DSPARK_MAX=3`, `--dspark-conf` 0.10 / 0.25, CUM 0.3 / 0.5 | neutral / identical / flat / -3 to -5% |
| Expert row shapes (fx45), one-sub-group router top-k (fx46), `DS4_ROUTE_FUSE` | +0.5-1%, inside spread |

## Measurement notes

- **Bench at the served args before calling a decode win.** The bench's 12k context and chunk 512 sit on a different
  VRAM boundary from the served 128k / chunk 1024: the last card left 8 experts out at the bench args and 39-44 at the
  served ones, and a change that freed a few MB looked like +4% on the bench and was a loss when served.
- Drafted greedy output is not bit-stable across draft patterns: a verify window of another size can flip a near
  tie, so a drafter change can change the text, and with it tokens a round. Compare tokens a round on prompts whose
  output stayed the same.
- **The CLI bench's prompt path is not the server's.** The bench feeds a prompt in windows of 16; the server reads it in
  chunks of 1024. On TP 2 the bench showed a 2x faster prompt read that the server does not have (the server reads
  ~25% slower), and a 108k decode drop the server does not show at 99k. Prompt and long-context claims come from served runs.
- **A served `prompt_n` counts only the tokens read new.** A prompt that shares a prefix with the previous request
  reports the rest: a "68k" read was a 99k context after a 31k prefix hit. Count the prompt with the tokenizer.
- Prompt reads need `--window 65536` (or any window of at least one chunk) on the `ds4` CLI.
- `DS4_KT=1` per-kernel timing costs about 1% at 8k (276.7 vs ~280 tok/s). It does not time `xfer_put_kernel`, which
  is why the per-kernel table above has no hand-off copy in it.
- `DS4_TL=<csv>` (the classified timeline) costs about 3-8% and must not run together with `DS4_KT`.
- The first run of a freshly built executable is slower and can give different tokens (kernel JIT). Every A/B above
  discards it, except where the table marks it.
- The check mode for the heavy kernels (`DS4_HX_CHECK=n`) poisons the light rows of its buffer, so an end-to-end result
  in that mode is invalid. It checks kernels only.
- `DS4_WATCH=<s>` starts a thread that suspends every thread and prints its stack (`StackWalk64` + `SymFromAddr`)
  after `s` seconds without a layer starting. Driver and runtime frames resolve; the engine's own did not in this build.
- The two 2k runs of the default build gave different 16-token hashes (`70b6660b` / `6fe86dce`); the 8k hash is stable
  across every build above. Unexplained.
- On the fx33-era builds the 16 drafted tokens after the 8k prompt can also differ run to run, on every build tested,
  the live one included (live `2e96bd4d` twice, fx35 `2e96bd4d` twice, one switch-only build once `258e892f`). Treat a
  single changed hash on that test as noise until it repeats; the 256-token drafted test stays byte-stable.
- The first run of a new kernel shape is slow (JIT on first use), including after a server restart: the first served
  reply decoded at 25.9 tok/s, the next two at 44.4 / 45.3.

## Future leads

After round 4 (2026-11-19): the prompt target is met; decode needs ~15% more on the benchmark prompt.

- ~~Prompt chunk 1024~~: live since 2026-11-20 ([serving 11-20](#serving-changes-2026-11-20-sampling-drafts-chunk-1024-conversation-slots)).
- **Routed experts in the verify window** are the part of a drafted token that grows with width. The exact 16-lane form
  did nothing for the down kernel, so the next try is a different load pattern, not a narrower sub-group.
- **SYCL graph replay of the whole decode:** measured 2026-11-27, ~3-5% CLI drafted at best (engine-sized kernels
  gain nothing from replay), multi-day. Parked with the other in-engine levers: [part 3](#where-that-leaves-decode).
- ~~**Tensor parallel** stays parked~~: live since 2026-11-23 with device-side waits ([details](#tensor-parallel-2-on-windows-2026-11-23-device-side-waits)).

The older list, ranked by expected gain toward 600 tok/s prompt and ~50 decode (items 1, 2 and 7 since partly done):

1. **Decode toward 50+**, in this order (see the [projection](#projection-to-50)): XMX int8 Q6_K mat-vec for verify
   windows; fusing the 838 kernels under 5 us a token; deferring hand-off and replicate waits; early stop of a verify
   window after a rejected position. Routed experts are the largest part of a verify window's extra cost (+4.1 ms at
   2 rows) and the next target after those.
2. **Prompt pipeline fill and drain.** With fx31 the largest gaps are card 3 waiting for its first chunk (~2.5 s) and
   cards 0 and 1 idle after their last (~2.2 / ~1.1 s) at 8k. A different chunk size does not recover them (see the re-sweep);
   a smaller first chunk might.
3. **Submitted but not running, 1.5-1.9 s a card.** Work is queued but the card has not started it. Next look:
   launch-to-start latency per kernel type, and whether the host waits for one hand-off flag hold up the launches behind it.
4. **Sparse attention and the light experts**, now a larger share of a shorter read. Light experts need a grouped
   kernel that batches several small experts per work-group. The ESIMD grouped GEMM that sped up
   [GLM](../../glm-5.3/sycl-port/experiments/2026-11-15-esimd-grouped-gemm/) and
   [Flash-Next](../../strata-windows-port/esimd-prefill/) is the reference.
5. **The first request after load can differ from later identical ones.** Candidates, in test order: the background GEMM
   warm-up thread, prompt-prefix reuse, the drafter's shapes on first use, the Engram row cache.
6. **Exit code 116**, the serve-mode watchdog false alarm, and a 256k context test.
7. **Whole-tensor Q6_K SoA repack** for the remaining dense shapes (wo_b, k 8192), bench -7%.
8. ~~**Tensor parallel through threads mode**~~ (solved 2026-11-23): find why the first cross-card flag of `--tp 2` is never raised. Only
   worth it if group exchanges get much cheaper than ~0.3 ms.

# Linux port on the same 4x B70 box (started 2026-12-14, updated 2026-12-29)

The test machine dual-boots **Windows 11** and **Ubuntu** (kernel 7.0, `xe` driver). Same four Arc Pro B70s,
same oneAPI 2026.x stack. This folder holds Windows vs Linux numbers for the engines that run on both.

**Why Linux matters here:** Level Zero on Windows has **no peer access** between the B70s. On Linux, every pair
reports peer access; host-timed card-to-card memcpy is about **28 GB/s** on Gen4 x16. That opened a real peer
all-reduce path for DeepSeek's tensor-parallel work. The first try, on two pairs of cards, was slower than host
memory and was dropped. **Since 2026-12-22 live DeepSeek runs on all four cards at once with direct card-to-card
swaps** ([below](#four-cards-on-every-layer-2026-12-22)). GLM runs on two pairs
of cards since 2026-12-24 ([below](#two-pairs-of-cards-on-glm-2026-12-24)). Qwen4 and Flash-Next match or beat the
Windows yardsticks on Ubuntu, and Flash-Next now also splits its GDN layers across both cards.

## How to read the tables

- **Windows** column = the live Windows numbers already in [STATUS.md](../STATUS.md) (served or CLI as noted).
- **Linux** column = measured on the Ubuntu boot of the same box, 2026-12-14 / 15.
- Compare only within a row. CLI animals / short-prompt yardsticks are not the same as served multi-prompt averages.
- Correctness: fixed-answer prompts (`7*57` → `399` for GLM, DeepSeek, Flash-Next; Qwen4 agentic prompts) unless a
  row says otherwise.

## Summary

| Model | Windows (live) | Linux (2026-12-15 / 18) | What changed |
|---|---|---|---|
| DeepSeek V4.1 Flash 1214 EXL3 (`xe-serve`, `--ep 4`, 4 cards, staged) | — | **Staged (`2.50 bpw`, bit-exact FP32 Host-USM AR):** `q-code` **111.2 - 113.0** tok/s, `q-heat` **56.8 - 63.7**, 22.9k prompt **2,319** tok/s, 22.9k decode **50.6 - 59.8** (baseline `v0.16.0` `--pp 4` `2.92 bpw`: 61.1 / 43.4 / 1,041 / 19.5) | 4-rank EP + TP4 attention/shared/Engram, fused FP32 Host-USM AR, 25 ms lock-free worker spin, 2x scratch growth, exact YOCO prefill, 100% VRAM + RAM fit (`--moe-host-gb 64`). P2P and BF16 AR rejected. See [deepseek-v4/xe-serve-ep4/](../deepseek-v4/xe-serve-ep4/). |
| DeepSeek V4.1 Flash 1214 Maya-XS, 4 cards, `--tp 4` + DSpark | - (needs peer access) | **Live:** served, ten prompts at 400k, temp 0, last pass: **116.2** tok/s stock, **117.2** abliterated on 2026-12-23 (two pairs on the same prompts: 74.7 / 72.5), **136.4 / 137.8** on [2026-12-29](#merged-jobs-third-round-2026-12-29). At 64k: **99** tok/s writing, **2,622** tok/s reading (update 3). 407k prompt: **83 s** | Every card works on every layer, then [merged jobs](#merged-jobs-16-bit-routers-and-the-engram-split-2026-12-22), then [faster drafting](#faster-drafting-2026-12-22), [prompt reading](#prompt-reading-another-quarter-off-2026-12-23-night) and [long chats](#long-chats-write-faster-2026-12-23) |
| DeepSeek V4.1 Flash Maya-XS, 4 cards, TP2 + DSpark (superseded) | served warm ~43-45; CLI drafted ~39-52 (host-USM) | Host path, CLI warm median **~103** tok/s (animals, 5 passes, bit-identical). Peer AR2 / hybrid peer measured then **not landed** for decode | Host all-reduce + teardown-safe free. Peer FP16 AR2 was 78-85 (served 86-92) but lost the later host A/B. |
| GLM-5.3-Flash Maya SYCL, 4 cards, DFlash2 | served 46.6 / 45.8 / 41.0 tok/s at 32K / 64K / 127K tokens in, short prompts ~52 | **Live (2026-12-24):** served, five seeded prompts **72.0** tok/s stock, **67.5** abliterated; 111,498 tokens to the first word in **48.8-49.7 s** | [Two pairs of cards](#two-pairs-of-cards-on-glm-2026-12-24), core weights on the matrix units. Different prompts than the Windows column. |
| Qwen4-35B-A3B megakernel + MTP, 1 card | decode ~112; prompt 2,645 / 2,546 / 2,232 at 13k / 34k / 89k | decode ~113-126; prompt **3,045 / 2,958 / 2,812** | Matched or beat Windows. |
| Qwen3.8-Flash-Next Strata IQ3_S, 2 cards | ~106 every start (104-108); 111-133 via llama-swap; prompt 2,407 @32k | **Live:** served prose warm **~110** tok/s before the 2026-12-21 changes, which cut a further ~5% and then 5-6% off a step (8-9% abliterated); `7*57` → 399; high-accept short chat ~149-153. Vision off (no `strata-vision` binary yet) | Native SYCL rebuild of the win-r7 GDN-pair tree. |

## DeepSeek V4.1 Flash (`ds4`)

Windows TP2 uses host-USM exchanges. On Linux, live since 2026-12-22, all four cards swap directly. Newest first.

### Merged jobs, third round (2026-12-29)

**Live on both 1214 models since 2026-12-29.** Sampled replies at temperature 1.0 write 1.4% faster, 119.7 -> 121.4 tok/s.
Ten fixed prompts at temperature 0, run twice, gain 1.3% stock and 2.1% abliterated.

| Switch | What it does |
|---|---|
| `DS4_ONE_KV=1` | The sparse attention layers 2, 8, 14 and 20 use the merged attention-input job. Until now they kept the separate jobs, because the index search needs rounded rows that the merged job did not hand over |
| `DS4_MTP_EVEN=1` | The DSpark drafter's experts are split evenly, 576 of 2,304 columns a card |
| `DS4_MTP_FUSE=1` | The drafter's stream-mixing jobs are merged, as in the main layers |
| `DS4_MK2=2` | Each card picks from its own share of the draft words. Greedy drafts only, no effect on sampled replies |

**Sampled, as people use it.** Abliterated model, temperature 1.0, 9 prompts x 8 seeds, two blocks a side in the order
old, new, new, old: 144 replies a side, cards otherwise idle.

| | Before | Now | Change |
|---|---:|---:|---:|
| tok/s over all replies | 119.7 | **121.4** | +1.4% (95% range +0.5% to +2.2%) |
| ms a round, mean | 19.71 | 19.43 | -1.4% |
| Words a round | 2.367 | 2.367 | same |

Median time a round by number of checked drafts:

| Drafts checked | Before (ms) | Now (ms) | Change |
|---:|---:|---:|---:|
| 0 | 12.42 | 12.15 | -2.1% |
| 1 | 16.79 | 16.43 | -2.2% |
| 2 | 18.95 | 18.60 | -1.8% |
| 3 | 22.45 | 22.15 | -1.4% |
| 4 | 27.02 | 26.96 | -0.2% |
| 5 | 29.23 | 29.13 | -0.4% |

**Ten prompts twice, temperature 0, 400k context,** one run a side, same day:

| tok/s | | Before | Now |
|---|---|---:|---:|
| All 20 replies | stock | 128.8 | **130.5** |
| | abliterated | 129.1 | **131.8** |
| Second pass only | stock | 135.4 | **136.4** |
| | abliterated | 133.4 | **137.8** |
| Two chats at once, together | stock | 132.3 | **133.7** |
| | abliterated | 127.0 | **129.3** |

**Greedy from the command line,** same executable with the switches off and on, two runs each, text identical in every run:
`p4` 99.5 -> 102.8 tok/s (+3.3%), `p8` 108.7 -> 112.8 (+3.8%), `p3` 171.4 -> 173.0 (+0.9%).

- **The main model is exact, the drafter is not.** The even split changes the last digits of the drafter's sums, so it draws
  other guesses, and seeded texts differ from the last build (14 of the 144 pairs were the same). Every guess is
  still checked against the main model with the same rule.
- **Checked before going live, both models:** 407k-token context, images, two chats at once, restart with saved chats, soak
  rounds, chats saved by the old build taken back by the new one, no card faults. Reading speed is unchanged.
- **Not part of this:** the expert-job merge below (`DS4_GU_Q8=1`, `DS4_ONE_EXP=3`). Its gain was measured with
  `DS4_DN_XE=1` on both sides. That switch changes the tokens against the live setup, so it stays off. The cause is not
  proven; a different summing order is the guess.

**Next:** the same expert-job merge with `DS4_DN_XE` off.

### Expert jobs merged into `one_go2`, and `down` kernel ceiling (2026-12-29)

**Staged (not yet switched live in llama-swap).** Continuation of the 2026-12-26 handoff ("the experts' own jobs").
Two changes sit on top of `DS4_DN_XE=1` in the `maya-ds4-own82` build (`DS4_GU_Q8=1`, `DS4_ONE_EXP=3`):

- **`DS4_ONE_EXP` bitmask (`1` = `q8k`, `2` = `win_group_par`, `3` = both, active for `T <= DS4_ONE_T`, default 4):**
  fuses 2 launches a layer (80 a round) into `one_go2`. Fixed two bugs in `ds4_one.inc` that had blocked it:
  1. `one_go2_group`: the single-thread SLM group sort hit an 8-byte `slm_block_load` truncation and IGC SLM
     reordering; replaced with 48-thread parallel `moe_win_group_par` across disjoint SLM phases.
  2. `one_go2_q8k`: magic-add rounding was FMA-contracted by IGC into `mad`, flipping odd `.5` ties by 1; replaced
     with `es::rnde<float, 32>`.
- **`DS4_GU_Q8=1`:** Q8 activation path for the gate/up expert job.

**Same-session, same-executable bit-exact ABBA** (4x B70 Linux, `DS4_DN_XE=1` on both arms; `A` = `DS4_GU_Q8=0 DS4_ONE_EXP=0`,
`B` = `DS4_GU_Q8=1 DS4_ONE_EXP=3`; every run produced the exact same tokens and round count):

| Prompt | Input tok | tok/rnd | Rounds | Match | Arm A (tok/s) | Arm B (tok/s) | Gain | Decode / verify ms delta |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `p4` | 23 | 1.59 | 252 | 408/408 | 97.64 / 98.02 | **99.76 / 100.00** | **+2.10%** | -83.5 ms / -72.3 ms |
| `p8` | 7,574 | 2.26 | 177 | 408/408 | 115.48 / 115.84 | **118.78 / 117.77** | **+2.26%** | -76.0 ms / -68.4 ms (prefill flat at 23.9 s) |
| `p3` | 72 | 4.71 | 85 | 400/400 | 172.32 / 172.09 | **173.10 / 173.24** | +0.56% | -13.0 ms / -12.5 ms (`4.71 tok/rnd` mostly > `DS4_ONE_T=4`) |

**Per-`T` round latency and 40-layer GPU profile** (ABBA against `DS4_DN_XE=0`):

| Verify batch `T` | Round latency (ms) | Experts work (us/layer) | CPU launch (ms) | 40-layer GPU total (ms) |
|---:|---:|---:|---:|---:|
| 1 | 13.32 / 13.31 -> **11.91 / 11.86** (-10.7%) | 106.1 -> **95.7** (-9.8%) | 9.98 -> 9.38 | 10.81 (attn 144.9 + AR 13.7, exp 95.7 + AR 15.9 us/layer) |
| 2 | 16.54 / 16.56 -> **15.83 / 15.99** (-3.9%) | 136.2 -> **119.5** (-12.3%) | 10.82 -> 9.97 | 12.55 (attn 159.9 + AR 16.5, exp 119.5 + AR 17.7 us/layer) |
| 3 | 18.69 / 18.64 -> **18.00 / 18.06** (-3.4%) | 170.0 -> **151.8** (-10.7%) | 11.30 -> 10.29 | 14.45 (attn 168.1 + AR 20.2, exp 151.8 + AR 21.1 us/layer) |

**Tried and rejected on the `down` kernel (`IQ1_SE`, 0.584 MB/expert, baseline `DS4_DN_RW=161`):**

Measured `live_groups` mean is `6.00 / 9.59 / 13.25` at `T=1/2/3`, putting baseline `down` at ~190-194 GB/s
(`17.8 / 29.5 / 39.8 us`). Three alternatives were built, timed, and dropped:

- **Coalesced `uint4` 128-row SLM staging (`DS4_DN_SLM=1,2,3`):** `SLM=1,2` matched bit-exact (`408/408`), cut per-WG
  `dn_w0` from `16.1 -> 9.0 us` at `T=1`, and beat `IQ2_XE` at `T=2` (`34.1 -> 31.1 us`), but `23-28 KB` SLM/WG rounds
  to `32 KB` and caps occupancy at 4 WGs/Xe-core (3 sequential waves at `T=1`), leaving `dn_full` slower
  (`21.6 / 32.0 / 40.6 us` for `SLM=1`; `26.5 / 34.1 / 43.7 us` for `SLM=2`). `SLM=3` (`RP=2`) missed a barrier before
  `wbuf` reload and was discarded.
- **32 rows a thread, 1 lane/row, zero shuffles (`DS4_DN_RW=321/322`):** not bit-exact (`15/408`, linear sum order).
  `321` spilled registers (`25.3 / 39.5 / 56.7 us`). `322` cut `IQ1_SE` by `2.3 / 2.9 us` at `T=2/3` (`27.2 / 36.9 us`,
  4x fewer 8 KB codebook loads) but hurt `IQ2_XE` (`50.1 us`) and `T=1` (`18.5 us`).
- **Large GRF mode (`DS4_IQ_GRF256=2/3`):** bit-exact (`408/408`) and cut `dn_w0` (`16.1 -> 9.0 us`), but halved
  occupancy and slowed `dn_full` (`18.0 -> 20.5`, `30.5 -> 33.1`, `40.8 -> 43.0 us`).

Conclusion: `down` is bound by `IQ1_SE` dequant and 8 KB codebook SLM gather throughput, not global load coalescing.
The experimental `down_slm_kernel` was removed from the tree so the staged source stays cleanly on `maya-ds4-own82`.

### Merged jobs, second round (2026-12-26)

**Live on both 1214 models.** Ten prompts twice, 400k context, temperature 0. Each step ran the old build and then the new
one on the same day, one run each.

| tok/s | | Before | Output job, no single-thread waits (`DS4_ONE=7`, `DS4_ONEB=7`) | + attention in the same job (`DS4_ONE=15`, `DS4_ONEB=71`) |
|---|---|---:|---:|---:|
| All 20 replies | stock | 119.9 | 126.3 | **129.3** |
| | abliterated | 121.7 | 127.4 | **129.2** |
| Second pass only | stock | 125.7 | 132.7 | **135.5** |
| | abliterated | 129.1 | 134.0 | **135.2** |
| Two chats at once, together | stock | 126.3 | 130.5 | **132.3** |
| | abliterated | 120.8 | 125.5 | **126.9** |

The old build of the second step repeated the first step's result: 125.5 stock, 127.4 abliterated.

Time a round by number of guesses (abliterated, two alternating pairs for the second step, one run a side for the first):

| Guesses | First step | Second step |
|---:|---:|---:|
| 1 | 18.07 -> 16.91 ms | 17.3 -> 16.8 ms |
| 2 | 19.92 -> 18.90 ms | 19.6 -> 19.1 ms |
| 3 | 23.65 -> 22.85 ms | 23.0 -> 22.6 ms |
| 4 | not measured | 27.4 -> 27.2 ms |

The steps used different test texts, so the two columns do not chain.

- **The whole card waited for single threads.** Clock stamps at every card-wide stop showed it. One thread a token ranked
  the six experts (15.6 us, now ~5 with a group of 48). 48 threads unpacked the last 128 tokens' rows while the rest stood
  still (11.7 -> 5.1 us for that step, now that idle threads do it). One thread loaded 80 small pieces one after
  another (20.5 -> 15.0 us, five loads at a time).
- **The attention output is one job.** Rotate back, round and two matrices were five jobs: ~56 -> 37 us at two tokens.
- **Sparse attention joined it.** It ran on 20 threads a token inside one Xe core. The first card-wide version gained
  nothing, because every picked row was unpacked twice, once for the scores and once for the sums. Keeping the unpacked
  rows (3 MB a card) took the sum step from 21.5 to 6.9 us at three tokens.
- **Lean beats fat, cause unknown.** The same job without its switched-off alternatives went from 68 to 60 us at three
  tokens. It is not register spill, and the machine code of the slow loop is the same.

**Exact.** An on-card checker runs the old and the new job on the same input: 0 differing words in 24,000+ runs of each
first-step job, and in 4,000 long and 6,000 short runs a card for the second. An earlier version differed in about 1 of 20
million rounded values, because the compiler fused a multiply and an add that the original keeps apart.

**Same seed, different text.** After the first step one seeded abliterated reply changed. The math was not the cause. The
engine drafts from DSpark or from a prompt lookup and chooses by measured round times, and the two use the random numbers
differently. With the lookup off for sampled replies (`DS4_LK_PREDRAW=0`), old and new builds gave the same text in 140 of
140 pairs. As served, 77 of 600 pairs differed, and each split first at a round with another draft choice. So compare
seeded texts with the lookup off. Tested on the abliterated model only.

**Checked before going live, both models, each step:** long context, images, two chats at once, restart with saved
chats, soak rounds, and no card faults. 18 or 19 of 20 fixed replies matched the old build. The one that varies is a long
list question, which also differs between two runs of the old build.

**Tried and not used:**

- **Five 3-way weights a byte for the experts' down step.** On one card with made-up weights: 47.9 -> 25.9 us at three
  tokens. In the engine: about 1% a round at one or two guesses, 2% at five. Only 28 of the 40 layers use that format, and
  it needs 893 MiB a card that is not free at 400k. An estimate of 4-5% made from the one-card bench was wrong.
- **Tencent's [DSpine2](https://github.com/Tencent/DSpine) drafter.** Scored offline on the same text (6,184 places) with
  the same accept rule: 0.1234 kept tokens a ms against 0.1206 for DSpark, about 2%, before compressing it to fit or
  counting its extra drafting time.
- **Expert sum and card exchange in one job**, after reading [Xenithium](https://github.com/Niluthon/Xenithium). Exact, but
  up to 2.2 us a layer faster at one or two tokens and slower from four up. No code was copied.

**Next:** the experts' own jobs, now the largest piece at ~90 us a layer for two tokens.

### Writing, and fresh text (2026-12-24)

**Live on both 1214 models.** Three small steps, each through the full safety run on stock and abliterated.

| Step | Setting | Before | After |
|---|---|---:|---:|
| Word bias of the drafter split over four cards, experts sorted in parallel | `DS4_MK2=1`, `DS4_GROUP_PAR=1` | 120.6 / 115.2 tok/s | **124.0 / 119.2** |
| Down kernel with 16 rows a thread, long 8-bit rows shared by four threads | `DS4_DN_RW=161`, `DS4_Q8X=4`, `DS4_Q8X_SH=1` | 125.8 / 119.9 tok/s | **127.1 / 129.5** |
| First read of 136k tokens never seen before | `DS4_ENGRAM_THREADS=64` | 42.2 s | **30.5 s** |

Speeds are stock / abliterated. The first row is ten prompts, the second five seeded ones, so the rows do not chain. The
second step changes rounding and therefore the texts. For the same work it takes about 2.7% less time; the rest of that
row is how well the guesses happened to fit.

**Why fresh text was slow:** the Engram looks up rows for every run of words in two 80 GB tables on the SSD. Text the box
has seen is in memory (28.9 s), new text is not. The Linux default was 16 disk readers, Windows had 64.

**Tried and rejected:** storing the dense Q6_K weights the way the GLM kernel wants them. DeepSeek's kernel is already at
the reading limit for one token (14.0 us, 13.4 for only reading), so faster math has nothing to win.

### Prompt reading, 2.5 to 4 times faster (2026-12-23)

**Live on both 1214 models.** 4x B70, Ubuntu, Maya-XS (IQ1_S), 400k context, served, right answers on every row. Three
updates went live the same day:

| | 2026-12-22 | Update 1 | Update 2 | Update 3 |
|---|---:|---:|---:|---:|
| 407k tokens, time to first word | 590 s | 433 s | 195-197 s | **140-142 s** |
| 50k tokens, time to first word | 51-53 s | 30 s | 20.5 s | **19.4-19.7 s** |
| ~33k tokens, tok/s | 948-974 (at 131k context) | 1,625-1,693 | 2,325-2,346 | **2,423** |
| Follow-up in the 50k chat, first word | not measured | 2.65 s | 0.91 s | **0.86 s** |

At 64k the live server reads **2,622 tok/s** (two fresh reads, 2,602 and 2,643).

Most of it came from two questions: is every card doing the same work, and is a kernel running small jobs one by one?

| Change | Switch | Measured alone |
|---|---|---|
| Unpack a busy expert's weights once (16+ rows) | `DS4_FAT_ROWS=16` | 948-974 -> 1,328-1,359 tok/s (32.5k, 131k context) |
| Bigger chunks, 1,024 -> 2,048 -> 3,072 | `DS4_CHUNK=3072` | 2,048 -> 3,072: 1,629 / 1,693 -> 1,688 / 1,781 |
| Direct card-to-card sums for prompts too | `DS4_AR_PF=1` | exact, 68 billion values compared |
| Split the index search over the cards | `DS4_IX_TP=1` | 206k: 1,267 -> 1,821 tok/s. 846 million picks compared, 0 different |
| All busy experts of a layer in one job | `DS4_BUSY1=1` | +4.7% at 32.5k, +6% at 8.4k. Within 4e-4 of the old path |
| Attention queries kept in VRAM, so more than one group fits on a core | `DS4_ATTN_QV=1` | 8.35 -> 3.47 ms a call, 0 of 14.3 million values different |
| Index search on the matrix units | `DS4_IX_X=1`, `DS4_IX_P=1` | see the next section |

- **Index search.** Every card scored every token against every key, the same work four times. Now each card takes a
  quarter of the tokens and they swap the picks.
- **Memory.** `DS4_ATTN_SLAB_MB=24` frees the room that chunks of 3,072 need at 400k. 4,096 was no faster and left
  almost no free memory. Dropping to 262k context gained only 3-5%, so 400k stays.
- **Short messages.** Prompts of 64 tokens and up now take the chunk path (`DS4_CHUNK_MIN=64`): 499 tokens went from
  1.98 to 0.82 s.

### Prompt reading, another quarter off (2026-12-23, night)

**Live on both 1214 models (update 6).** Same box and settings as the section below, served, right answers on every row.
Every row is one run a model; the range is stock to abliterated.

| | Update 5 | Update 6 |
|---|---:|---:|
| 407k tokens, time to first word | 112-113 s | **83 s** |
| 50k tokens, time to first word | 15.6-15.7 s | **11.5 s** |
| ~32.5k tokens, tok/s | 3,014-3,021 | **4,031-4,034** |
| Follow-up in the 50k chat, first word | 0.75-0.77 s | **0.62-0.63 s** |

Writing speed did not change: ten seeded prompts, last pass, 112.4 -> 114.9 tok/s abliterated and 120.7 -> 118.6 stock, one run each.

**Correction, same night: those prompts were a generated log of near-identical lines.** Ordinary text (READMEs and
Python source, a different document each time, abliterated, one run each) reads slower, most of all right after a start:

| Ordinary text, time to first word | Update 5 | Update 6 |
|---|---:|---:|
| 30k tokens, first document after a start | **10.3 s** | 13.2 s |
| 250k tokens, second document | 83.5 s | 80.2 s |
| 30k tokens, third | 11.4 s | **9.1 s** |
| 250k tokens, fourth | 77.4 s | **57.0 s** (4,377 tok/s) |

Update 6 starts at about 2,500 tok/s and climbs to about 3,900 over its first 200k tokens; update 5 stays near 3,050.
The cause is not known yet.

The time on a different 32.5k document, with the changes stacked in this order:

| Change | Switch | Time after it | Check |
|---|---|---:|---|
| Update 5 | | 10.06 s | |
| Each card keeps its quarter of the rows for mixing and routing, and only shares what the next step needs. Before, all four cards did that work for every row | `DS4_QH=1` | 8.64 s (with the next row) | Rounding changes, 90.35% of expert picks alike |
| Adding up the experts' rows with block reads | `DS4_COMB_X=1` | | Exact |
| Past layer 20, the last chunk drops rows that no later layer reads | `DS4_TRI=1` | 8.33 s | Identical up to layer 21, then 99.75% of picks alike |
| Busy experts: 2-bit codes looked up straight to FP16, and the rows read once per team of 12 threads | `DS4_BUSY_TAB=3` | not timed alone; `=2` gave 8.01 s | `=2` is exact |
| Experts with few rows join the merged job too: limit 16 -> 4 -> 1 row | `DS4_FAT_ROWS=1` | 7.34 s at 4, **7.21 s** at 1 | Rounding changes, 90.0% of picks alike |

The rounding change accepted in update 5 scored 90.2% on the same check, so these are the same size.

**For anyone comparing builds bit for bit:** two runs of the same binary can differ, because the engine rewrites `expert-profile.bin` when
it stops and orders the experts by it on the next start. With a frozen profile (`--expert-profile <file> --profile-readonly`)
repeat runs were identical.

**Still open:** the card with the lowest power limit (230 W against 275 and 330) runs about 7% slower, and the other three wait
for it twice in nearly every layer, about 2 of 28 ms.

### Prompt reading, 20% less time again (2026-12-23, evening)

**Live on both 1214 models (updates 4 and 5).** Same box and settings as the section below, served, right answers on every row.
Every row is one run a model; the range is stock to abliterated.

| | Update 3 | Update 4 | Update 5 |
|---|---:|---:|---:|
| 407k tokens, time to first word | 140-142 s | 125-127 s | **112-113 s** |
| 50k tokens, time to first word | 19.4-19.7 s | 17.3-17.4 s | **15.6-15.7 s** |
| ~32.5k tokens, tok/s | 2,423 | 2,682-2,925 | **3,014-3,021** |
| Follow-up in the 50k chat, first word | 0.86 s | 0.81 s | **0.75-0.77 s** |

Writing speed did not change. Update 5 gave word-for-word the same replies as update 4 on the ten seeded test prompts.

The finds came from asking where the same weights are unpacked twice, and where a card sends more than the others need:

| Change | Switch | Measured (32.5k tokens) | Check |
|---|---|---|---|
| Busy experts in one job for IQ2_XXS down weights too, and an even split of expert columns while reading | `DS4_FF_EVEN=1` | ~7% less time, ~5% of it from the kernel | split weights byte for byte the same, answers right |
| Engram: unpack once a chunk instead of 12 times, multiply only this card's rows | `DS4_EG_ONCE=1` | 11.75 -> 11.42 s | 199 compared, worst 6.6e-07 against a largest value of 8.05 |
| Index keys made side by side; one group walked the whole chunk before | `DS4_CKEY_PAR=1` | 11.40 -> 11.23 s | 144 of 144 exact |
| Index search: unpack once, wider slabs | `DS4_IX_WIDE=1` | 11.42 -> 11.38 s, near noise | 0 of 115,488 rows different |
| Engram: each card sends its quarter; before it sent full rows, three quarters zeros | `DS4_EG_GATHER=1` | 11.21 -> 11.07 s | 199 of 199 close |
| Sparse attention of a prompt chunk: 16 threads a query, 3 sync points instead of about 120 | `DS4_SA_PF=1` | 11.07 -> 10.07 s | One card, 3,072 rows: 8.4-8.6 -> 3.6-3.7 ms, and 5-7x closer to FP64 than the kernel it replaces |

**Tested and rejected:** merged writing jobs for 5-6 tokens (`DS4_ONE_T=6`) are correct, but a 6-token step went from 32.1 to
34.2 ms. The live limit stays at 4.

**Hiding the card exchanges behind math** gained nothing with the engine's own setting (`DS4_ATTN_SLAB_MB=12` or `8`: 10.10-10.26 s
against 10.06). A two-card test shows why. Each B70 has one compute engine, and a job that spins until the partner's data arrives
holds up the math queued behind it. A 24 MB swap in two rounds next to 3 ms of math:

| Where the swap and its waits run | Hidden behind math | Hidden behind memory-heavy jobs |
|---|---:|---:|
| Compute engine, spinning wait | 0-1% | 0% |
| Copy engine, hardware events | **98%** | **79-80%** |

### Long chats write faster (2026-12-23)

**Live on both 1214 models (update 3).** A step got slower as the chat grew, and all of that growth was in two places: the
index search and the sparse attention. Both ran on the ordinary vector units. They now run on the matrix units (XMX).

Update 2 against update 3, abliterated, drafting on, one run each. The average is six replies (story, code and chat at
temperature 1 and 0):

| Chat length | 2-token step, ms | 6-token step, ms | Six-reply average, tok/s |
|---|---:|---:|---:|
| Short | 21.0 -> 20.1 | 33.8 -> 32.9 | 89 -> 102 |
| ~44k tokens | 24.6 -> 21.0 | 39.6 -> 33.9 | 81 -> **99** |
| ~179k tokens | 26.1 -> 21.4 | 43.3 -> 34.3 | 80 -> **94** |

The short-chat average is mostly luck in which guesses were kept: the steps themselves are 3-5% shorter. On the live
server at 64k, 12 replies averaged **99 tok/s** (code 126, chat 88, story 84).

| Ten-prompt average, temperature 0, last pass | Update 2 | Update 3 |
|---|---:|---:|
| Stock, tok/s | 109.5 | **116.2** |
| Abliterated, tok/s | 111.1 | **117.2** |

- **Index scores (`DS4_IX_X=1`).** The old kernel unpacked 4-bit keys to FP32. At 200k keys, two tokens: 744 -> 81 us.
- **Index picks (`DS4_IX_P=1`).** One job a row instead of a stop after every 1,024 scores: 178 -> 121 us. Scores and
  picks are exact: about 90,000 calls redone the old way inside the engine, 0 different.
- **Sparse attention (`DS4_SA_X=1`).** One job a layer, 20 threads a token: 83-106 -> about 30 us a layer.
- **Sparse attention is not bit-identical.** It rounds differently: across about 290,000 calls the worst head was 2.1e-05
  off. The same prompt and seed can give different text than the build before it.
- **Two chats at once.** Two ~44k chats: 89-90 -> 93-108 tok/s together. Two short chats: no clear change (stock
  113 -> 120, abliterated 117 -> 111).

**Checked before going live, both models:** 24 and 8 mixed soak rounds, images, a 407k-token chat with a second chat beside
it, restart with saved chats, and chats saved by the old build reopened in the new one (abliterated only). 0 problems.

**Traps from these two rounds:**
- Allocating or freeing USM inside the layer loop while other cards submit work can deadlock. A debug build
  that did it froze 4 of 4 runs. Keep the buffers.
- A kernel compiles the first time it is used, about 0.9 s a card. One reply ran at 5 tok/s because of it. Run every path
  once before measuring or going live.
- The main thread checked for "all cards done" every 50 ms, which rounded every chunk read up to a multiple of that. Every
  0.1 ms fixed it.
- In an ESIMD kernel, `if (scalar) simd = value;` cleared lanes 1-15 whatever the condition said. Use `merge` with a mask.
- `DS4_INDEX_TC=1`, the engine's older matrix-unit index search, halved prompt reading (843-885 tok/s). Leave it off.

**Next:** the rest of a writing step (experts, projections, card exchanges), then the same treatment for GLM-5.3-Flash and
Qwen3.8-Flash-Next.

### Four cards on every layer (2026-12-22)

**Live on the stock and abliterated 1214 models.** 4x B70, Ubuntu, Maya-XS (IQ1_S), DSpark drafter, 400k context,
served, temperature 0, ten prompts, CPU governor on `performance` for both sides.

| Setup | Stock tok/s | Abliterated tok/s |
|---|---:|---:|
| Two pairs of cards taking turns (`--tp 2`) | 74.7 | 72.5 |
| Four cards on every layer (`--tp 4`) | 85.6 | 83.0 |
| + memory layout below (later runs) | 92-94 | 88 |

Stock numbers are the mean of two passes, abliterated the last pass. All ten stock prompts were faster.

**What was in the way.** With two pairs, a device trace never showed three or four cards computing at the same time.
`--tp 4` already existed in the engine but gave no speedup at first, and its text changed on every run. Both came from
the step that adds up the four cards' partial results:

| Card-to-card sum, 80 KB, four cards | us |
|---|---:|
| Through host memory | 71 |
| Reduce-scatter | 47 |
| Direct, each card to all three partners at once | 197 |
| **Direct, two rounds of pair swaps (0-1 / 2-3, then 0-2 / 1-3)** | **18** |

- `DS4_AR_RD=1` turns on the pair rounds. `DS4_AR_RS=0` turns off the reduce-scatter kernel that made the text change.
- Each card keeps its own SYCL context and opens its partners' memory over Level Zero IPC. One shared context roughly
  doubled the launch time in an earlier try.
- Checked against the CPU sum: 0 of 81,920 values differ after 2,400 swaps.

**Memory layout.** The fullest card limits how many experts fit on every card. Moving the drafter blocks to cards 1-3
(`DS4_DRAFT_DEV=1,2,3`) and trimming the reserve put every main-model expert on the cards at 400k (528 were on the CPU
before). Repeats at temperature 0 also stopped drifting on 9 of 10 prompts. The cost is headroom: about 260 MiB free on
the tightest card. A 407k-token prompt, images and a second chat beside it all passed.

**Tried and dropped: recording the pass.** One decode pass recorded and replayed is exact but only 0.6% faster, because
the CPU already queues work ahead of the cards. Splitting experts whole instead of in even slices was only simulated:
it would load the busiest card 1.55 to 2.23 times as much.

**Not answered on this date:** prompt reading speed (a 50k document took about 52 s to the first word; [fixed on
2026-12-23](#prompt-reading-25-to-4-times-faster-2026-12-23)) and why cards spend most
of a pass outside the big weight reads.

### Merged jobs, 16-bit routers and the Engram split (2026-12-22)

**Live on both 1214 models.** Same prompts and conditions as above, 400k context, temperature 0, second pass.

| | Before | After |
|---|---:|---:|
| Stock, ten-prompt average, tok/s | 91.9 | 103.5 |
| Abliterated, ten-prompt average, tok/s | 90.1 | 101.5 |
| Two chats at once, stock, together | 95.3 | 104.0 |
| Two chats at once, abliterated, together | 99.6 | 111.1 |
| 50k document, time to first word, stock | 52.6 s | 53.6 s |

- **Merged jobs (`DS4_ONE=3`).** A layer ran as 41 small kernel launches. The first nine (attention inputs) are now one
  kernel, and so is the group that prepares the experts' input. The nine went from 92-93 to 55-57 us with cold caches,
  same bytes.
- **16-bit routers (`DS4_GATE16=1`).** The router weights are BF16 values stored as F32. Loading them as BF16 is exact
  (163 of 163 routers) and frees about 157 MB a card.
- **Engram split (`DS4_EG_TP=1`).** The Engram projection sat whole on all four cards and every card computed the same
  rows. Each card now holds and computes a quarter, exact on decode and prompt reading.
- With that memory back, every expert fits in VRAM at 400k, the drafter's included (`DS4_DRAFT_VRAM=128`).

**Two traps.** oneMKL's FP16 GEMM rounds differently when the product has another shape, so a quarter of a matrix is not
bit-identical to the same rows of the whole: give it the full shape and fill only your rows. And a Level Zero IPC handle
opens at the base of the allocation, not at the pointer you passed. A sub-allocated buffer needs its offset added
(`zeMemGetAddressRange`), or the peer card polls the wrong address and hangs.

### Faster drafting (2026-12-22)

**Live on both 1214 models.** The DSpark drafter guesses up to five tokens, then the main model checks them in one pass.

Live build against new build, 400k context, temperature 0, second pass, one run each:

| | Stock before | Stock after | Abliterated before | Abliterated after |
|---|---:|---:|---:|---:|
| Ten-prompt average, tok/s | 103.6 | 110.4 | 101.7 | 111.3 |
| Story | 73.7 | 82.9 | 76.5 | 84.9 |
| Chat | 80.3 | 88.8 | 84.8 | 95.0 |
| Two chats at once, together | 104.1 | 112.7 | 110.9 | 117.8 |

Two more alternating pairs on the abliterated model gave 99.3 -> 110.6 and 102.2 -> 109.7. Code, story and chat replies
(800 tokens, temperature 0) are identical to the old build.

Each step at temperature 1.0, abliterated, ten prompts, two passes, fixed seed:

| Step | tok/s | ms a pass |
|---|---:|---:|
| Stop cutoff 0.25 instead of 0.40 | 88.7 | 24.9 |
| + stop guessing as soon as the cutoff is crossed (`DS4_LAZY4=1`) | 91.3 | 24.0 |
| + the drafter's three layers split over four cards (`DS4_DRAFT_TP=1`) | 95.9 | 22.7 |
| + draw each token with the whole card (`DS4_DRAW_WIDE=1`) | **98.2** | 22.2 |

- **Cutoff.** The drafter's confidence is well calibrated: when it says 0.65, 0.66 are kept. Over 20 runs a setting,
  0.25 beat 0.40 by 5.0% (standard error 2.1). 0.15 to 0.30 cannot be told apart.
- **Early stop.** All five guesses used to be made every round, then cut. All five are right only about 6% of the time.
- **Drafter split.** The three layers ran one after another, each on its own card. Making five guesses fell from 5.65 to
  4.1 ms.
- **Wide draw.** Each draw ran as one work-group, so one Xe core of 32 did the work. The whole card now cuts the
  vocabulary to a short list first. 9,000 draws compared with the old kernel, 0 different. Five guesses now take 3.3 ms.

**Checked before going live, both models:** 24 and 8 mixed soak rounds, images, a 407k-token chat with a second chat
beside it, restart with saved chats, and chats saved by the old build reopened in the new one (abliterated only).

**Tried and dropped:** sharpening the drafter's sampling temperature. 0.55, 0.7 and 0.85 measured the same, 1.0 was slower.

**Next:** split the drafter's word-bias step over the cards and merge its small launches. Prompt reading did not move here;
it did [the next day](#prompt-reading-25-to-4-times-faster-2026-12-23).

### Two pairs of cards (2026-12-15, superseded)

| Metric | Windows | Linux host (live) |
|---|---:|---:|
| CLI drafted (animals, n=256, 5 passes, temp 0) | ~39-52 | **warm median ~103** (all five passes same token hash) |
| Served warm (earlier peer AR2 config, for context) | ~43-45 | 86-92 (peer; **not** the live config now) |

### Peer / shared-context A/B (measured, not landed for decode)

| Arm | Warm median tok/s | Tokens |
|---|---:|---|
| Host path (no `DS4_AR2`) | **~103** | stable across 5 passes |
| Hybrid peer (tagged decode + peer chunk) | 94.6 | same short-prompt hash as host |
| Tagged peer decode only | ~82 | same short-prompt hash |
| Own context + `DS4_AR2=2` on the control binary | ~81 | **diverged every pass** |

Long prompt (24,396 in): peer chunk prefill **~853** tok/s vs host **~796** (~+7%). Decode after that context still
slower on peer, and long-prompt token hashes differed from host.

Tried and not kept for live decode: `DS4_AR2=2` + `DS4_AR2_DECODE=1`, F32 peer AR, shared-context peer event path
(nondeterministic decode), hybrid peer as the default serve path. Teardown / tracked host free from the control
tree **is** in the live Linux binary.

Honest gap vs published 6-card Linux runtimes (plain ~111 on six B70s): our plain with peer AR2 was ~44 on four
cards. Host drafted ~103 on four cards is the Linux number to compare against Windows ~43-45 served / ~39-52 CLI.

## GLM-5.3-Flash (Maya SYCL)

### Two pairs of cards on GLM (2026-12-24)

**Live on stock and abliterated.** Two cards work on every layer together and the two pairs form a line, instead of four
cards taking turns. Served, before (four parts) against live:

| | Four parts | Two pairs |
|---|---:|---:|
| Writing, five seeded prompts, stock / abliterated | 65.1 / 62.9 tok/s | **72.0 / 67.5** |
| Two chats at once, together | 57.2 / 55.1 tok/s | **65.8 / 61.5** |
| 49,896 tokens to the first word | 22.0-22.4 s | **21.5-22.5 s** |
| 111,498 tokens to the first word | 49.2 / 50.1 s | **48.8 / 49.7 s** |

The "four parts" column already has the Q6_K core weights on the matrix units, which went live the same night
(ten prompts, 60.1 -> 64.9 tok/s stock, 57.6 -> 62.8 abliterated).

Two things made it work. Writing only got faster once a wrong guess stopped leaving its layers in the queue. Reading only
caught up once all 64 attention heads shared one fetch of the source rows. How it works, what was rejected, the patch and
the settings: [experiment](../glm-5.3/sycl-port/experiments/2026-12-24-two-pairs-linux/).

### Same recipe as Windows (2026-12-15, superseded)

Same live Windows recipe on Linux: layer split `13,24,35`, DFlash2, `STRATA_GLM_CKPT_EVERY=65536`,
`STRATA_GLM_MV_AL16=0`, `STRATA_GLM_DSA_XMX=1`, window QCTX + tail host. Since 2026-12-23 `--prefill 2048` with the
row limit lifted (Windows: 1536), 5-8% less time on long ordinary prompts
([details](../glm-5.3/sycl-port/experiments/2026-12-23-row-limit-2048-linux/)).

| Metric | Windows | Linux |
|---|---:|---:|
| CLI decode (animals, `--max-new 128`, DFlash) | — (served ~45-47) | **78.4-79.1** tok/s, 90.5% accept |
| Early Linux smoke (incomplete env, `--max-new 16`) | — | ~33 tok/s, ~50% accept (discard) |
| Prompt read @16k / 32k (CLI `--max-new 1`) | served notes ~1,000 @9.8k / ~1,180 @100k | **1,593 / 1,882** |

Hop A/B: `MAYA_HOP_ASYNC=1` → `DEVICE_LOST` (reject); `MAYA_HOP_HOSTTASK=1` flat. Prefill hop totals were not the
wall. urakozz `--prefill-backend l0-int8` is a different AGPL engine. GLM TP was parked on 2026-11-28 and is live on Linux since 2026-12-24 (above).

## Qwen4-35B-A3B (megakernel)

| Metric | Windows | Linux |
|---|---:|---:|
| Short decode (MTP) | ~105-125 | ~113-126 |
| Full-file edit | 323-351 | 336-347 |
| Prompt read @13k / 34k / 89k | 2,645 / 2,546 / 2,232 | **3,045 / 2,958 / 2,812** |

Linux runner note: `SYCL_CACHE_PERSISTENT=0` (persistent cache caused bad first loads).

## Qwen3.8-Flash-Next (Strata)

Live Windows recipe on Linux: GDN-pair + ESIMD night stack (`STRATA_B70_GDN_PAIR=1`), IQ3_S pack, MTP, cards 0+1.

| Metric | Windows | Linux |
|---|---:|---:|
| Served short prose (warm, temp 0) | ~106 every start (104-108) | **~110** tok/s steady |
| Served `7*57` | — | **399**; high-accept short chat ~149-153 |
| Vision | on (Windows `strata-vision`) | **off** until `strata-vision` is built |

The second pair and the abliterated model have run on Linux since 2026-12-20. Long-prompt A/B vs Windows 2,407 @32k is still open.

### GDN layers split across both cards (2026-12-21)

**Live on the stock and abliterated entries.** 2x B70, IQ3_S, fixed seeds, same cards and same number of cached experts
on both sides. All 13 replies matched the old engine (code, prose, greedy, two ~21k-token prompts, a three-turn chat).

| Test | Stock, before | Stock, split | Abliterated, before | Abliterated, split |
|---|---:|---:|---:|---:|
| Code, ms a step | 21.51 | 20.25 | 22.59 | 20.76 |
| Prose | 21.38 | 20.08 | 22.57 | 20.64 |
| Greedy | 21.47 | 20.17 | 22.45 | 20.61 |
| After a ~21k prompt | 22.80 | 21.57 | 24.36 | 22.48 |
| Three-turn chat | 23.04 | 21.88 | 24.06 | 22.27 |

A device trace of the decode started this: before the even expert split below, card 0 computed for about 16 ms of a 23 ms
step and card 1 for about 7. `STRATA_GDN_TP=1` gives each card half of the 36 GDN layers while generating. The state comes back to
card 0 before a prompt, a checkpoint or a restore. An exchange costs about 6.5 us.

- Costs: 649 MiB on card 0 and 805 MiB on card 1. Prompt reading was 1-3% slower in single runs.
- One request at a time only. Prompts over ~22k tokens were not tested with the split.

Two more results from the same evening:

- **Even expert split** (`STRATA_NIGHT_EP_SHARE0` unset, was `0.15`): code 23.0 -> 21.6 ms a step, prose 22.5 -> 21.5.
  Prompt reading 2,545 -> 2,474 tok/s. Live.
- **Coupled drafting** (`STRATA_SPEC_COUPLED=1`): fewer accepted tokens a step (code 2.46 -> 2.37) and 4-5% slower.
  Rejected.

## Still Windows-only (this lab)

| Model | Notes |
|---|---|
| Inkling 2 Mini (`inkling2` engine) | Windows port live; Linux not started. |
| Listed llama.cpp SYCL entries (27B, Gemma4, …) | Still on the Windows boot. |

Community L0 reference: [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve) (Apache-2.0).

## NemoChonk-Nano-95B-A7B on `b-line` (2026-12-29)

**Staged (PR draft ready for `nxtlvlyt/b-line`, base `v1.5.12` `8ae57c1`).** Tested on two Arc Pro B70s on Ubuntu
(`--tp 2 --kv int4 --context 131072 --slots 1 --drafter 1 --lookup 0 --graphs 1 --warmup 1`, `nemo-mxfp4-q8` +
`nemochonk-dblaze2-v2` DFlash2 drafter, `temperature=0`, `seed=0`, 3 reps per arm, zero extra env vars).

- **38k context decode (`long30k`):** `184.45 -> 209.13 tok/s` (`14.58 -> 12.86 ms/step`, **+13.4%**, `-1.72 ms/step`),
  bit-exact SHA-256 `ada8311b1489`, draft acceptance unchanged at `33.8%`. Cuts 60% of the 38k long-context penalty
  over short context (`+2.85 -> +1.13 ms/step`).
- **Short context decode (`code`):** `335.26 -> 336.42 tok/s` (`11.77 -> 11.73 ms/step`, `+0.35%`), bit-exact SHA-256
  `209779ead4e1`, acceptance `58.9%`.
- **Prefill:** flat (`long30k` `6,342-6,358 -> 6,333-6,344 tok/s`, `code` `1,193 -> 1,192 tok/s`).
- **262k context smoke test:** clean boot and shutdown, verified `def merge_sorted` and `ZEBRA-7741`, 148 decode steps
  median `11.79 ms` (p90 `13.59 ms`), prefill `6,394 tok/s`.

Full stage breakdown, implementation notes, and rejected variants: [../nemochonk-b-line/](../nemochonk-b-line/).

## Linux telemetry trap: root `xpu-smi` causes `CCS0` engine resets (2026-12-17)

**Periodic `sudo xpu-smi` polling kills active SYCL compute jobs on Battlemage under Linux `xe`.** Replacing the
5-second `llama-swap` metrics wrapper with a pure `hwmon` / `gtidle` / `DRM_IOCTL_XE_DEVICE_QUERY` script
([xpu-smi-xe-safe.py](xpu-smi-xe-safe.py)) stopped the resets at stock kernel defaults and cut idle board power
across the 4 cards from ~216 W to ~59 W.

### Run conditions

Ubuntu 24.04.5 LTS, kernel `7.0.0-44-generic` (`xe` driver), GuC firmware `xe/bmg_guc_70.bin` `70.83.0`,
`libze-intel-gpu1` / `intel-opencl-icd` `26.40.40196.15-1~24.04~ppa1`, `xpu-smi` `2.2.0-1~24.04~ppa1`. Repro
workload: single-card `llama-bench` (`-ngl 99 -ncmoe 20 -sm layer -fa 1 -p 8192,32768 -n 0 -b 4096 -ub 2048 -r 1`,
Qwen3.6-35B-A3B Q4_K) looped on one B70 (`0000:87:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:2`) while `llama-swap`
polled GPU telemetry every 5 s for Grafana `/metrics`.

### What actually happened

Running `xpu-smi --query-gpu=...` as root initializes Intel's OA and EU-stall metric streams (`xe_oa_stream_init`),
which opens a kernel `RCS0` exec queue (`guc_id=17`, `flags=0x1`, `in no process [-1]`) on every card every 5 s
alongside Level Zero exec queues. On Battlemage, `RCS0` and `CCS0` are serialized, so every poll forces GuC to
preempt the running `CCS0` compute job within `preempt_timeout_us` (default `640000` us).

In an `ftrace` capture on `0000:87:00.0`, 36 of 37 polls preempted `llama-bench` in 0.09-3.04 ms. On poll 37
(1.24 s into a normal 2-3.6 s job), `llama-bench` did not yield in 640 ms (`IPEHR: 0x61050001`,
`RING_INSTDONE: 0xffdefffe`, `ROW_INSTDONE[0..31]: 0x00000000` - identical across all 19 saved devcoredumps across
all 4 cards, kernels `7.0.0-44` and `7.3.9`, and NEO `26.35` and `26.40`). At 640.18 ms GuC fired
`Engine reset: engine_class=ccs`, killed `llama-bench`, and the `RCS0` job finished 1 ms later.

Raising `engines/ccs/preempt_timeout_us` to 10 s without stopping root `xpu-smi` only moved the failure.
`engines/rcs/job_timeout_ms` stays at its 5 s default, so once the `RCS0` poll waits more than 5 s behind compute,
`RCS0` TDR fires (`Check job timeout: ... guc_id=17, not started`) and triggers a full GT reset.

### Before vs after (card `0000:87:00.0`, stock `7.0.0-44-generic`)

| Telemetry poller (5 s interval) | `preempt_timeout_us` | Result | Iterations | `dmesg` resets |
|---|---:|---|---:|---:|
| `sudo xpu-smi` (baseline run) | 640 ms | Failed at 8 min (`rc=134`) | 6 | 1 |
| `sudo xpu-smi` (ftrace run) | 640 ms | Failed at 3 min (`rc=134`) | 3 | 1 |
| `sudo xpu-smi` (CCS timeout raised, RCS default 5 s) | 10,000 ms | Failed at 25 min (`rc=134`, GT reset) | 16 | 2 |
| [xpu-smi-xe-safe.py](xpu-smi-xe-safe.py) (sysfs / hwmon / ioctl) | 640 ms | **Clean for 40 min** (`rc=0`) | 26 | 0 |

During the 40-minute clean run, `pp8192` held ~1,040 tok/s and `pp32768` held ~990 tok/s across all 26 iterations.
An 8-second `ftrace` check of `xe:xe_exec_queue_create` during live `llama-swap` polling recorded `0` events. Under
load on `0000:87:00.0`, Grafana `/metrics` reported `99.84%` util, `175.41 W`, `45 C` GPU / `44 C` VRAM, and
`14.48 GB` VRAM used. Idle board power dropped from ~54 W/card (~216 W across 4 cards) to 13-16 W/card (~59 W
total) because the cards stay in `gt-c6` instead of waking every 5 s.

This also explains why the Windows boot of the same box ran the same workload 60 min clean (no Linux root `xpu-smi`
OA poll). Same mechanism independently reported on Arc Pro B70 in `Niko1221/Strata#6445`; upstream `intel-xe`
posted `[PATCH v4 0/7] drm/xe: Generic compute preempt timeout with robust TDR handling` on 2026-12-14.

### Drop-in replacement

[xpu-smi-xe-safe.py](xpu-smi-xe-safe.py) reads the same CSV columns (`index`, `name`, `uuid`, `temperature.gpu`,
`temperature.memory`, `power.draw`, `utilization.gpu`, `memory.used`, `memory.total`, `fan.speed`) with zero
Level Zero init and zero exec queues:

- `hwmon` labels: `pkg` -> GPU temp, `vram` -> memory temp, `card` (`energy1_input` delta/dt) -> board power
- `/sys/class/drm/cardN/device/tile0/gt0/gtidle/idle_residency_ms` delta/dt -> GPU utilization
- Read-only `DRM_IOCTL_XE_DEVICE_QUERY` (`DRM_XE_DEVICE_QUERY_MEM_REGIONS`, `mem_class == 1`) on
  `/dev/dri/renderD*` -> VRAM used and total

## Hardware note

Same box as [README.md](../README.md). Ubuntu dual-boot added 2026-12-14. Peer access was checked with a small
Level Zero memcpy probe before the DeepSeek peer work.

## Flash-Next short prompts (2026-12-23)

Live on the stock and abliterated entries. Two environment settings on the same binary:

- `STRATA_NIGHT_PREFILL_GROUPED_MIN_T=64` sends prompts of 64 tokens and up through the grouped expert path.
- `STRATA_EP_SPIN_MAX=12000000` lets one card wait longer for the other. The first tokens after a start take 3-13.5 s
  while kernels compile, and the old limit ends in that range, so a start could fail with a wait error. Cutting the
  limit to a quarter reproduces the error without the first setting.

| New chat, first word | Before | After |
|---|---:|---:|
| 100- and 300-entry lookup chats | 2.1-2.3 s | 1.4-1.55 s |
| 972 tokens | - | no change |

A near-full chat of 191,766 tokens answered right on both models. 16 test chats scored 15 of 16 with the old and the new
settings, with the same wrong answer.

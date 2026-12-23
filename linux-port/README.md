# Linux port on the same 4x B70 box (started 2026-12-14, updated 2026-12-22)

The test machine dual-boots **Windows 11** and **Ubuntu** (kernel 7.0, `xe` driver). Same four Arc Pro B70s,
same oneAPI 2026.x stack. This folder holds Windows vs Linux numbers for the engines that run on both.

**Why Linux matters here:** Level Zero on Windows has **no peer access** between the B70s. On Linux, every pair
reports peer access; host-timed card-to-card memcpy is about **28 GB/s** on Gen4 x16. That opened a real peer
all-reduce path for DeepSeek's tensor-parallel work. The first try, on two pairs of cards, was slower than host
memory and was dropped. **Since 2026-12-22 live DeepSeek runs on all four cards at once with direct card-to-card
swaps** ([below](#four-cards-on-every-layer-2026-12-22)). GLM, Qwen4, and Flash-Next match or beat the Windows
yardsticks on Ubuntu, and Flash-Next now also splits its GDN layers across both cards.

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
| DeepSeek V4.1 Flash 1214 Maya-XS, 4 cards, `--tp 4` + DSpark | - (needs peer access) | **Live since 2026-12-22:** served, ten prompts at 400k, temp 0, second pass: **110.4** tok/s stock, **111.3** abliterated (two pairs on the same prompts: 74.7 / 72.5) | Every card works on every layer, then [merged jobs](#merged-jobs-16-bit-routers-and-the-engram-split-2026-12-22), then [faster drafting](#faster-drafting-2026-12-22) |
| DeepSeek V4.1 Flash Maya-XS, 4 cards, TP2 + DSpark (superseded) | served warm ~43-45; CLI drafted ~39-52 (host-USM) | Host path, CLI warm median **~103** tok/s (animals, 5 passes, bit-identical). Peer AR2 / hybrid peer measured then **not landed** for decode | Host all-reduce + teardown-safe free. Peer FP16 AR2 was 78-85 (served 86-92) but lost the later host A/B. |
| GLM-5.3-Flash Maya SYCL, 4 cards, DFlash2 | served ~45-47 / official drafted 41-47 | CLI animals **~78-79** tok/s (90.5% accept); prompt read **1,593 / 1,882** at 16k / 32k | Same live env as Windows. Early ~33 tok/s smoke was incomplete env. |
| Qwen4-35B-A3B megakernel + MTP, 1 card | decode ~112; prompt 2,645 / 2,546 / 2,232 at 13k / 34k / 89k | decode ~113-126; prompt **3,045 / 2,958 / 2,812** | Matched or beat Windows. |
| Qwen3.8-Flash-Next Strata IQ3_S, 2 cards | ~106 every start (104-108); 111-133 via llama-swap; prompt 2,407 @32k | **Live:** served prose warm **~110** tok/s before the 2026-12-21 changes, which cut a further ~5% and then 5-6% off a step (8-9% abliterated); `7*57` → 399; high-accept short chat ~149-153. Vision off (no `strata-vision` binary yet) | Native SYCL rebuild of the win-r7 GDN-pair tree. |

## DeepSeek V4.1 Flash (`ds4`)

Windows TP2 uses host-USM exchanges. Linux can peer; the live config does **not** enable peer AR for decode.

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

**Not answered yet:** prompt reading speed (a 50k document takes about 52 s to the first word) and why cards spend most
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

**Next:** split the drafter's word-bias step over the cards and merge its small launches. Prompt reading has not moved.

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

Same live Windows recipe on Linux: layer split `13,24,35`, DFlash2, `--prefill 1536`, `STRATA_GLM_CKPT_EVERY=65536`,
`STRATA_GLM_MV_AL16=0`, `STRATA_GLM_DSA_XMX=1`, window QCTX + tail host.

| Metric | Windows | Linux |
|---|---:|---:|
| CLI decode (animals, `--max-new 128`, DFlash) | — (served ~45-47) | **78.4-79.1** tok/s, 90.5% accept |
| Early Linux smoke (incomplete env, `--max-new 16`) | — | ~33 tok/s, ~50% accept (discard) |
| Prompt read @16k / 32k (CLI `--max-new 1`) | served notes ~1,000 @9.8k / ~1,180 @100k | **1,593 / 1,882** |

Hop A/B: `MAYA_HOP_ASYNC=1` → `DEVICE_LOST` (reject); `MAYA_HOP_HOSTTASK=1` flat. Prefill hop totals were not the
wall. urakozz `--prefill-backend l0-int8` is a different AGPL engine. GLM TP stays **parked** (2026-11-28).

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

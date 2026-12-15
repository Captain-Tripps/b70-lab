# Linux port on the same 4x B70 box (2026-12-14 / 15)

The test machine dual-boots **Windows 11** and **Ubuntu** (kernel 7.0, `xe` driver). Same four Arc Pro B70s,
same oneAPI 2026.x stack. This folder holds Windows vs Linux numbers for the engines that run on both.

**Why Linux matters here:** Level Zero on Windows has **no peer access** between the B70s. On Linux, every pair
reports peer access; host-timed card-to-card memcpy is about **28 GB/s** on Gen4 x16. That opened a real peer
all-reduce path for DeepSeek's tensor-parallel work. After an A/B, **live DeepSeek on Linux stays on the host
all-reduce path** (no `DS4_AR2`) - peer decode was correct but slower. GLM, Qwen4, and Flash-Next keep their
Windows recipes and match or beat the Windows yardsticks on Ubuntu.

## How to read the tables

- **Windows** column = the live Windows numbers already in [STATUS.md](../STATUS.md) (served or CLI as noted).
- **Linux** column = measured on the Ubuntu boot of the same box, 2026-12-14 / 15.
- Compare only within a row. CLI animals / short-prompt yardsticks are not the same as served multi-prompt averages.
- Correctness: fixed-answer prompts (`7*57` → `399` for GLM, DeepSeek, Flash-Next; Qwen4 agentic prompts) unless a
  row says otherwise.

## Summary

| Model | Windows (live) | Linux (2026-12-15) | What changed |
|---|---|---|---|
| DeepSeek V4.1 Flash Maya-XS, 4 cards, TP2 + DSpark | served warm ~43-45; CLI drafted ~39-52 (host-USM) | **Live: host path**, CLI warm median **~103** tok/s (animals, 5 passes, bit-identical). Peer AR2 / hybrid peer measured then **not landed** for decode | Host all-reduce + teardown-safe free. Peer FP16 AR2 was 78-85 (served 86-92) but lost the later host A/B. |
| GLM-5.3-Flash Maya SYCL, 4 cards, DFlash2 | served ~45-47 / official drafted 41-47 | CLI animals **~78-79** tok/s (90.5% accept); prompt read **1,593 / 1,882** at 16k / 32k | Same live env as Windows. Early ~33 tok/s smoke was incomplete env. |
| Qwen4-35B-A3B megakernel + MTP, 1 card | decode ~112; prompt 2,645 / 2,546 / 2,232 at 13k / 34k / 89k | decode ~113-126; prompt **3,045 / 2,958 / 2,812** | Matched or beat Windows. |
| Qwen3.8-Flash-Next Strata IQ3_S, 2 cards | ~106 every start (104-108); 111-133 via llama-swap; prompt 2,407 @32k | **Live:** served prose warm **~110** tok/s; `7*57` → 399; high-accept short chat ~149-153. Vision off (no `strata-vision` binary yet) | Native SYCL rebuild of the win-r7 GDN-pair tree. |

## DeepSeek V4.1 Flash (`ds4`)

Windows TP2 uses host-USM exchanges. Linux can peer; the live config does **not** enable peer AR for decode.

### Live on Linux (host path)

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

Pair / ablit swap entries are not on Linux yet. Long-prompt A/B vs Windows 2,407 @32k is still open.

## Still Windows-only (this lab)

| Model | Notes |
|---|---|
| Flash-Next pair / ablit ids | Stock Flash-Next is on Linux; the second pair and ablit ports are not. |
| Inkling 2 Mini (`inkling2` engine) | Windows port live; Linux not started. |
| Listed llama.cpp SYCL entries (27B, Gemma4, …) | Still on the Windows boot. |

Community L0 reference: [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve) (Apache-2.0).

## Hardware note

Same box as [README.md](../README.md). Ubuntu dual-boot added 2026-12-14. Peer access was checked with a small
Level Zero memcpy probe before the DeepSeek peer work.

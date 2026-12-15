# Linux port on the same 4x B70 box (2026-12-14 / 15)

The test machine now dual-boots **Windows 11** and **Ubuntu** (kernel 7.0, `xe` driver). Same four Arc Pro B70s,
same oneAPI 2026.x stack. This folder holds Windows vs Linux numbers for the engines that already run on both.

**Why Linux matters here:** Level Zero on Windows has **no peer access** between the B70s. On Linux, every pair
reports peer access; host-timed card-to-card memcpy is about **28 GB/s** on Gen4 x16. That unlocks real peer
all-reduce for DeepSeek's tensor-parallel path. GLM and Qwen4 keep their Windows layouts; they still gain from a
clean Linux rebuild and env parity.

Flash-Next Strata and Inkling are still Windows-only in this lab. See the open items at the bottom.

## How to read the tables

- **Windows** column = the live Windows numbers already in [STATUS.md](../STATUS.md) (served or CLI as noted).
- **Linux** column = measured on the Ubuntu boot of the same box, 2026-12-14 / 15.
- Compare only within a row. CLI animals / short-prompt yardsticks are not the same as served multi-prompt averages.
- Correctness: fixed-answer prompts (`7*57` → `399` for GLM and DeepSeek; Qwen4 agentic prompts) unless a row says
  otherwise.

## Summary

| Model | Windows (live) | Linux (2026-12-15) | What changed |
|---|---|---|---|
| DeepSeek V4.1 Flash 1017 Maya-XS, 4 cards, TP2 + DSpark | served warm ~43-45 tok/s; CLI drafted ~39-52 | CLI drafted **78-85** with peer AR2; served warm **86-92** | Peer FP16 all-reduce (`DS4_AR2=2`, `DS4_AR2_DECODE=1`). Windows stayed on host-USM. |
| GLM-5.3-Flash Maya SYCL, 4 cards, DFlash2 | served ~45-47 / official drafted 41-47; CLI animals incomplete | CLI animals **~78-79** tok/s (90.5% accept); prompt read **1,593 / 1,882** at 16k / 32k | Same live env as Windows. Early Linux smoke (~33 tok/s) was a short `--max-new` + missing env, not the engine. |
| Qwen4-35B-A3B megakernel + MTP, 1 card | decode ~112; prompt 2,645 / 2,546 / 2,232 at 13k / 34k / 89k | decode ~113-126; prompt **3,045 / 2,958 / 2,812** | Matched or beat Windows on the same prompts. |

## DeepSeek V4.1 Flash 1017 (`ds4`)

Windows TP2 used host-USM exchanges. Linux lands peer all-reduce on the same `--tp 2` layout.

| Metric | Windows | Linux |
|---|---:|---:|
| CLI drafted (animals, n=256, `--tp 2`, DSpark on) | ~39-52 | **78-85** (`DS4_AR2=2` + `DS4_AR2_DECODE=1`) |
| CLI without peer AR2 (host path) | — | 65.4 |
| Served warm decode | ~43-45 | **86-92** |
| CLI plain (`--dspark off`, peer AR2) | — | 44.0 |

Landed in the Linux engine config: `DS4_AR2=2`, `DS4_AR2_DECODE=1`. F32 peer AR (`DS4_AR2=1`) was slower than FP16 wire.

Tried and not kept (same session): large-GRF flag, `DisableIndirectAccess`, NEO 26.44 userspace for this path.
Overnight CLI peaks around 113-117 were noisy and are not claimed as the served number.

Honest gap vs published 6-card Linux runtimes (plain ~111 on six B70s): our plain is ~44 on four cards. Peer AR2
closes the Windows gap; it does not match a six-card pruned stack.

Details live with the engine notes under [deepseek-v4/maya-ds4-sycl](../deepseek-v4/maya-ds4-sycl/).

## GLM-5.3-Flash (Maya SYCL)

Same live Windows recipe on Linux: layer split `13,24,35`, DFlash2, `--prefill 1536`, `STRATA_GLM_CKPT_EVERY=65536`,
`STRATA_GLM_MV_AL16=0`, `STRATA_GLM_DSA_XMX=1`, window QCTX + tail host.

| Metric | Windows | Linux |
|---|---:|---:|
| CLI decode (animals, `--max-new 128`, DFlash) | — (served ~45-47) | **78.4-79.1** tok/s, 90.5% accept |
| Early Linux smoke (incomplete env, `--max-new 16`) | — | ~33 tok/s, ~50% accept (discard) |
| Prompt read @16k / 32k (CLI `--max-new 1`) | ~1,000 @9.8k / ~1,180 @100k (served notes); cold 45.8k ~21.5 s | **1,593 / 1,882** |

Hop A/B on Linux: `MAYA_HOP_ASYNC=1` → `DEVICE_LOST` (reject); `MAYA_HOP_HOSTTASK=1` flat (~79). Prefill hop-in
totals ~50-160 ms over a 16k-32k read - not the wall. `CKPT_EVERY=0` at 16k flat (expected). L0 v1 for prefill:
no win, teardown SIGSEGV.

urakozz's `--prefill-backend l0-int8` is a different AGPL engine; not a Maya switch. Closest published L0
reference for Battlemage kernels: [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve) (Apache-2.0).

Tensor parallel for GLM stays **parked** (2026-11-28): the TP port was exact and still slower than pipelined
DFlash. Linux P2P does not reopen that path by itself.

## Qwen4-35B-A3B (megakernel)

| Metric | Windows | Linux |
|---|---:|---:|
| Short decode (MTP) | ~105-125 | ~113-126 |
| Full-file edit | 323-351 | 336-347 |
| Prompt read @13k / 34k / 89k | 2,645 / 2,546 / 2,232 | **3,045 / 2,958 / 2,812** |

Linux build note: `SYCL_CACHE_PERSISTENT=0` in the runner (persistent cache caused bad first loads). Details:
[qwen4-35b-a3b](../qwen4-35b-a3b/).

## Still Windows-only (this lab)

| Model | Notes |
|---|---|
| Qwen3.8-Flash-Next Strata (IQ3_S pair + ablit) | Linux port started (native SYCL rebuild of the live GDN-pair tree). Not served yet. |
| Inkling 2 Mini (`inkling2` engine) | Windows port live; Linux not started. |
| Listed llama.cpp SYCL entries (27B, Gemma4, …) | Still on the Windows boot. |

Community reference for a from-scratch Linux L0 Flash-Next / Qwen4 path:
[SergiioB/xe-serve](https://github.com/SergiioB/xe-serve) (0-spill `bmg_g31` kernels, `--pp auto`, EXL3 / XeBit).

## Hardware note

Same box as [README.md](../README.md). Ubuntu dual-boot added 2026-12-14. Driver / oneAPI versions move with the
boot; Linux numbers here used the box's Ubuntu oneAPI install and the `xe` kernel driver. Peer access was checked
with a small Level Zero memcpy probe before the DeepSeek AR2 work.

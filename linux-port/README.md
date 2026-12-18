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

| Model | Windows (live) | Linux (2026-12-15 / 18) | What changed |
|---|---|---|---|
| DeepSeek V4.1 Flash 1214 EXL3 (`xe-serve`, `--ep 4`, 4 cards, staged) | — | **Staged (`2.50 bpw`, bit-exact FP32 Host-USM AR):** `q-code` **111.2 - 113.0** tok/s, `q-heat` **56.8 - 63.7**, 22.9k prompt **2,319** tok/s, 22.9k decode **50.6 - 59.8** (baseline `v0.16.0` `--pp 4` `2.92 bpw`: 61.1 / 43.4 / 1,041 / 19.5) | 4-rank EP + TP4 attention/shared/Engram, fused FP32 Host-USM AR, 25 ms lock-free worker spin, 2x scratch growth, exact YOCO prefill, 100% VRAM + RAM fit (`--moe-host-gb 64`). P2P and BF16 AR rejected. See [deepseek-v4/xe-serve-ep4/](../deepseek-v4/xe-serve-ep4/). |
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

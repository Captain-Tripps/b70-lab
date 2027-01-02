# b70-lab

Notes, patches, reproducers and benchmark numbers from running large local LLMs on **4x Intel Arc Pro B70**.
Most of the notebook is Windows 11; from 2026-12-14 the same box also dual-boots Ubuntu. I'm sharing them so
other Arc users can reuse what was debugged here, and so the numbers (including the ideas that did not work)
are in one place.

Highlights thread on X (2026-10-17): [Strata on 2x Arc Pro B70 under Windows](https://x.com/realjstaples/status/2111636473334157775).

This is a personal lab notebook, not a product. Everything was measured on one machine; your results on other
Arc cards, other drivers or other Linux setups may differ.

## The test machine

| Item | Value |
|---|---|
| GPUs | 4x Intel Arc Pro B70, 32 GB each (Xe2, BMG-G31) |
| CPU / board | AMD EPYC 7402P (Zen 2, 24 cores, no AVX-512), ASRock Rack ROMED8-2T |
| System RAM | 64 GB DDR4 RDIMM until 2026-10-13, 112 GB since (7 x 16 GB; one slot fails its BIOS memory test) |
| OS | Windows 11 Pro (build 26200); Ubuntu dual-boot since 2026-12-14 (kernel 7.0, `xe` driver) |
| Compiler / runtime | Intel oneAPI 2026.0 (DPC++ compiler, oneMKL), Level Zero UR "v2" adapter |
| GPU driver (Windows) | 32.0.101.8976 since 2026-10-11; 32.0.101.8805 before that |
| Builds | llama.cpp: AOT for the `bmg_g21` target (runs on the B70), `GGML_NATIVE=OFF` with AVX/AVX2/FMA/F16C (see [hardware-and-windows-notes.md](hardware-and-windows-notes.md)). Strata: JIT build (its AOT target would be `bmg-g31`) |

Before 2026-09-30 the box had 2 B70s and a Ryzen CPU. Numbers from that period are marked as such.

**Windows vs Linux on this box:** [linux-port/](linux-port/). Level Zero on Windows has no peer access between
the B70s; on Ubuntu every pair peers (~28 GB/s). DeepSeek on Linux runs on all four cards with
direct card-to-card swaps: ~131 tok/s on ten short prompts run twice (136-138 on the second pass), ~121 tok/s over 144 sampled replies, 99 tok/s writing at 64k, ~4,030 tok/s reading (32k prompt), and 407k tokens to the first word in 83 s (repetitive test text; ordinary text reads at ~2,300-3,100 tok/s right after a start and ~3,300-4,400 once warm). GLM runs on two pairs of cards since 2026-12-24: 72 tok/s stock over five prompts, 111k tokens to the first word in 49 s. Qwen4 and Flash-Next stock match or beat the Windows yardsticks on Ubuntu.

**Start with [STATUS.md](STATUS.md)**: one table of every idea tried, with its gain or loss and whether it is
live, staged, rejected or an open bug. [CHANGELOG.md](CHANGELOG.md) has the dated history.

## DeepSeek V4.1 action plan

[Native Windows Strata V4.1 port plan](deepseek-v4/strata-v41/PLAN.md) (2026-10-26): reuse the existing Windows/JIT
foundation, qualify four-card transfers, port the separate DeepSeek engine, then validate and profile it.
Status: **planned, not implemented or benchmarked**. Start with the
[OpenClaw/hosted DeepSeek handoff](deepseek-v4/strata-v41/OPENCLAW-START.md): qualify the native Windows runner,
then reconcile current usable RAM with historical notes. Existing Qwen and DeepSeek V4 results remain unchanged.

## What is here

| Folder | What | Status |
|---|---|---|
| [llama.cpp-sycl/](llama.cpp-sycl/) | My changes to llama.cpp's SYCL backend: what each does, measured gains, upstream PR status | 2 merged upstream ([ggml-org/llama.cpp#29604](https://github.com/ggml-org/llama.cpp/pull/29604), [ggml-org/llama.cpp#29809](https://github.com/ggml-org/llama.cpp/pull/29809)), 1 open ([ggml-org/llama.cpp#30358](https://github.com/ggml-org/llama.cpp/pull/30358)); the rest live in a local fork or staged |
| [flash-next/](flash-next/) | Qwen3.8-Flash-Next (180B MoE, 512 experts, 10 per token) tuning: 49 -> ~61 tok/s decode in llama.cpp | live |
| [deepseek-v4/](deepseek-v4/) | DeepSeek V4 Flash: IQ2_XS/IQ3_XXS MoE kernel, DSpark drafting, sparse attention at depth | live |
| [glm-5.3/](glm-5.3/) | GLM-5.3-Flash (321B MoE): first in the llama.cpp fork (16.5 -> 24-25 tok/s), now [Project Maya's engine ported to SYCL](glm-5.3/sycl-port/): 45.5-45.8 tok/s decode, ~1,000 tok/s prompt read, 128k | live (SYCL port) |
| [inkling-2-mini/](inkling-2-mini/) | Inkling 2 Mini (MoE) on one B70: steveseguin's `inkling2` engine with its exact XMX experts, ported to Windows, speculative sampling in the server: ~72 tok/s writing, ~1,146 tok/s prompt read served at 26-40k, 262k context | live (1 card) |
| [qwen4-35b-a3b/](qwen4-35b-a3b/) | Qwen4-35B-A3B on one B70: a decode megakernel with MTP inside it (37 -> ~112 tok/s), prompt read 2,232-2,645 tok/s at 13k-89k (tiled indexer, SYCL `TOP_K_MASK`, block-sparse flash attention), copy-drafting for agentic coding (full-file edits 323-351 tok/s) | live (1 card) |
| [nemochonk-b-line/](nemochonk-b-line/) | NemoChonk-Nano-95B-A7B on `nxtlvlyt/b-line` (2x B70, Linux): sparse DSA decode optimization (`184.45 -> 209.13 tok/s`, +13.4% at 38k, bit-exact) + rejected variants | staged (2 cards, Linux) |
| [linux-port/](linux-port/) | Same box, Ubuntu dual-boot: Windows vs Linux for DeepSeek (live, four cards, ~131 tok/s), GLM (live, two pairs of cards, 72 tok/s), Qwen4, Flash-Next stock; Linux `xe` root `xpu-smi` reset fix + drop-in metrics wrapper; Inkling still Windows-only | live / measured (2026-12-14 / 17) |
| [gpt-oss/](gpt-oss/) | gpt-oss-120b: MXFP4 reorder, 3-card layer split, cross-card pipeline | live; MXFP4 work merged upstream |
| [strata-windows-port/](strata-windows-port/) | Native Windows port of the Strata engine; Level Zero has no peer access between B70s on Windows | live for Qwen3.8-Flash-Next on 2 cards (IQ3_S, 1 x 200k, int8 KV, JIT build): 130 tok/s mean decode on the 7-prompt bench, 104-108 on every fresh start, prompt read 2,194 tok/s at 32k (engine bench) and ~1,600 on real 32-65k requests. [Step-by-step recipe](strata-windows-port/#how-to-run-it) with the exact versions, patches, config and how it was measured. An AOT miscompile caused the early wrong answers; the [slow-start lottery](strata-windows-port/slow-starts/) was card 0's own expert rows going through host memory ([hotschmoe/Strata#1](https://github.com/hotschmoe/Strata/pull/1)) |
| [reproducers/](reproducers/) | Standalone programs: Level Zero multi-thread submission deadlock, Windows peer-access probe | deadlock still present on driver 8976; reported to Intel ([forum](https://community.intel.com/t/144119), [intel/llvm#23530](https://github.com/intel/llvm/issues/23530)) |
| [bench/](bench/) | Benchmark scripts and how to compare fairly | |
| [rejected-ideas/](rejected-ideas/) | Things that did not help, with numbers | |
| [hardware-and-windows-notes.md](hardware-and-windows-notes.md) | Windows/driver gotchas: idle VRAM eviction, WDDM spill, build flags, downloads | |

## How to read the numbers

- **Decode** = generated tokens per second for one request, from llama-server's own `timings` or from streamed
  token times (see [bench/](bench/)). **Prompt read** = prompt tokens per second.
- Every table says which model file, runtime and harness it was measured with. **Compare numbers only within one
  table.** Different harnesses give different absolute numbers for the same server (for Flash-Next, one harness
  reads ~45 tok/s and another ~61 on the same build), because prompt length, output length and how much the
  draft model gets accepted all change the result.
- Runtimes are named after the fork build they came from: `rNN` (main fork, e.g. `r62`), `gNN` (GLM branch),
  `b70fu` etc. (older builds on upstream b11190). [llama.cpp-sycl/README.md](llama.cpp-sycl/README.md) lists what each contains.
- Speculative decoding numbers depend on the text: copy-heavy output (edits, reformatting) accepts far more
  drafts than fresh prose. Where it matters the tables give both.
- Correctness was checked with `test-backend-ops` against the CPU backend, perplexity / KL divergence, and
  fixed-answer prompts. A speed number without a correctness check is not worth much: the miscompiled int8-KV Strata
  build in [strata-windows-port/](strata-windows-port/) ran at 96 tok/s and produced garbage.

## Adding a new result

This is a living repo. Every new result, good or bad, gets:

1. A row in [STATUS.md](STATUS.md): item, model, gain or loss **with numbers** (before -> after), status, date, link.
2. The details in the topic folder: model file and quant, runtime (fork build or upstream commit), driver, cards
   and split, context, harness and sample count, and the correctness check used (op tests, perplexity / KLD,
   fixed-answer prompts).
3. A dated line in [CHANGELOG.md](CHANGELOG.md).

Results from your own hardware are welcome in Discussions: use the [benchmark report form](https://github.com/Captain-Tripps/b70-lab/discussions/new?category=show-and-tell)
in Show and tell, or reply in a topic thread ([multi-GPU tensor split](https://github.com/Captain-Tripps/b70-lab/discussions/32),
[driver and runtime issues](https://github.com/Captain-Tripps/b70-lab/discussions/33), [single-card kernel tuning](https://github.com/Captain-Tripps/b70-lab/discussions/34)).

Failures go in too, in [rejected-ideas/](rejected-ideas/) with their numbers. Nothing here is written for posting to
llama.cpp.

## Status words

- **live**: what the test machine's servers run every day.
- **staged**: built and measured, not switched on.
- **upstream**: the change (or an equivalent) is in upstream llama.cpp or in review there; see [llama.cpp-sycl/](llama.cpp-sycl/).
- **rejected**: measured and dropped; see [rejected-ideas/](rejected-ideas/).

## About AI assistance and llama.cpp

The code, measurements and these notes were prepared with AI assistance. Patches here are for people who want to
run or study them.

llama.cpp has its own rules for AI-assisted contributions. This repository is not a place to discuss llama.cpp
pull requests, and nothing here is meant to be copied into llama.cpp issues or pull requests.

## Credits

This builds on a lot of other people's work: the ggml / llama.cpp authors and the SYCL backend maintainers and
reviewers (arthw and others); MTP / DSpark speculative decoding in llama.cpp (am17an, PR #25784); the Q8_0 ESIMD /
wide-load work by cwriter (#29186) and iki007's SYCL fork; Unsloth's GGUF quants; Project Maya's GLM-5.3 engine and quants (Peasant Smith and contributors), which the SYCL port starts from; Intel's SYCLomatic;
the Strata engine (Niko1221 and contributors, with the B70 work from hotschmoe and SergiioB); ISTA-DASLab's
GSQ-RCO quant. The four-card DeepSeek work borrows ideas, not code, from Radiance (StillDeadcode) and the RadianceTP4-Lab notes
(Pearcenator). Mistakes in this repo are ours, not theirs.

## Using this work

Take whatever helps. If you reuse code from here, the MIT license asks you to keep the copyright notice. If you reuse an idea or a
number, please credit **Captain-Tripps / b70-lab** and link this repo. GitHub's "Cite this repository" button has the reference
([CITATION.cff](CITATION.cff)).

## License

Docs, scripts and kernels written for this repo: see [LICENSE](LICENSE). Patches and files derived from llama.cpp, Strata and Project Maya stay under
their MIT licenses; the original notices are in [LICENSES/](LICENSES/) and each patch file names its source.
No model weights or binaries are included.

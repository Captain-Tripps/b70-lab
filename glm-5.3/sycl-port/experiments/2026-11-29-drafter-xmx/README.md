# An XMX kernel for the DFlash2 drafter's Q8_0 products (2026-11-29)

**On one B70, an int8 matrix-engine kernel runs the drafter's 8-column Q8_0 products 1.6-2.6x faster than the
engine's kernel: 540-580 GB/s against 300-350 on the large shapes. In the engine, behind `STRATA_GLM_DFLASH_XMX=1`, it
takes the draft from 13.3 to 11.8 ms a round and served decode on the EIC copy-edit replays from 19.549 to 19.285
ms/tok (-1.35%), with identical outputs. Live since 2026-11-29 02:54 CT.** [In the engine](#in-the-engine).

The DFlash2 drafter drafts a block of 8 positions in one pass, so each of its products multiplies a dense Q8_0 matrix
by 8 activation columns. The port runs them on the dp4a kernel (`mvc_launch<8>`, `mvc_kernel_t<8, 8, R = 2>` in
`src/kernels/cuda/glm_fast.dp.cpp`). Maya's tensor-core path for this shape (`mvc_mma_q8_0`) is a stub in the SYCL
port ([why it is the lead](../2026-11-28-q6-recenter/#where-xmx-can-help-decode)).

## The kernel

`xmx_q8_0_nc8` in [`drafter-mvc-bench.cpp`](drafter-mvc-bench.cpp) computes `Y^T[8 x N] = X[8 x K] * W^T`:
- one work-group per 16 output rows; `KS` sub-groups of 16 split the K blocks;
- one int8 `joint_matrix_mad` (8x16x32) per Q8_0 block, then the int32 tile is scaled by `d_x[row] * d_w[col]`
  into a private float accumulator (`joint_matrix_apply` with coordinates, from
  `sycl::ext::intel::experimental::matrix`);
- the `KS` partials are summed in shared local memory.

The weights are repacked once on the host: each 32x16 tile in the VNNI layout the matrix engine reads (byte
`(k / 4) * 64 + n * 4 + k % 4`), with its 16 scales in a separate array. That is the same 34 bytes per 32 weights as
Q8_0. The activations are a dense int8 `[8][K]` copy of the q8_1 columns with their scales as float.

## Results

One card (`level_zero:3`, the drafter's card), GLM unloaded. Each shape's weights are rotated over enough copies to
pass 512 MB, so every launch reads DRAM. The CPU reference is in double. Times are host wall time per launch over 50
back-to-back launches on an in-order queue.

The baseline is the engine's own entry point. The fixture links the live tree's `maya_all.lib` (the Q6_K recentering
build) and calls `glmf::mv` with one 8-column Q8_0 job. Its times match the drafter's PTI-profiled launches.

| Shape (rows x inputs) | Drafter product | Engine `glmf::mv`, us | PTI, us | XMX, us | Speed-up | XMX GB/s |
|---|---|---:|---:|---:|---:|---:|
| 24576 x 4096 | gate + up | 303.7 | 306-314 | 185.1 (KS 4) | 1.64x | 578 |
| 4096 x 12288 | down | 177.6 | 155-163 | 95.3 (KS 16) | 1.86x | 561 |
| 4096 x 4096 | q, output | 56.4 | 56-58 | 32.6 (KS 4) | 1.73x | 547 |
| 1024 x 4096 | k, v, the two conv projections | 27.0 | 27-29 | 10.5 (KS 16) | 2.57x | 425 |
| 12288 x 4096 | (half of gate + up) | 157.1 | | 94.6 (KS 8) | 1.66x | 566 |

Max error against the reference, relative to the largest output: 1.2-2.4e-7 for XMX, 1.1-1.5e-7 for the engine. The
float sums run in a different order, so they are not bit for bit. The drafter's sums don't need to be: the target
verifies every draft, so the drafter's rounding can only move the acceptance rate, not the output.
[Raw](raw/bench-engine-linked.txt).

**Per round.** Four PTI-profiled rounds on the drafter's card ([launches](raw/pti-drafter-q8_0-launches.txt)) ran 31
8-column Q8_0 launches a round, 3.44 ms. Each layer runs six launches: 28 (a conv projection), ~100 (q, k, v),
57 (output), 28 (the other conv projection), ~310 (gate + up) and ~158 us (down). The same products on XMX at the
fixture's times come to ~383 us a layer against ~681, so ~1.9 ms a round against 3.44. At a ~49 ms round
(12.8 ms draft, 36.4 ms verify on a served copy-edit request) that is ~1.5 ms, or ~3% of decode time per token. That is
an estimate from the fixture. The engine number will come from a served A/B.

This corrects the 2026-11-28 estimate: the layer products are ~3.44 ms a round (plus 0.12 ms of 2-column launches) at
~51% of the memory's speed, not ~3.85 ms at ~46%.

## In the engine

[`engine/glm_dflash_xmx.hpp`](engine/glm_dflash_xmx.hpp) holds the kernel, the host repack and a dense activation
quantizer. [`engine/dflash-xmx-patch.py`](engine/dflash-xmx-patch.py) wires it into `src/core/glm_dflash.dp.cpp`
([diff](engine/glm_dflash.dp.cpp.diff), 263 lines) on Codex's live tree (the Q6_K recentering build). With
`STRATA_GLM_DFLASH_XMX` unset or `0` the engine runs as before.

- **Weights.** The 45 layer matrices (q, k, v, output, both conv projections, gate, up, down of 5 layers) and `fc`
  are repacked on the host before upload, in the same bytes. The load fails if any of them is not Q8_0 in a usable
  shape, so nothing runs half-converted. The head (the target's own Q6_K output head) and the selector are untouched.
- **Activations.** The quantize steps in front of those products write int8 `q[K]` then float `d[K / 32]` per
  column: 36 bytes per 32 values, the same as q8_1, so the existing buffers and column strides hold it. Each column
  starts 64-byte aligned for every width the drafter uses. The q8_1 quantize ahead of the head is unchanged.
- **Dispatch.** A small wrapper sends jobs whose weights are repacked to `dflash_xmx::mv` (several jobs in one launch,
  any column count: a tile of 8 columns, the last one shifted back so it never reads past the job), and the rest to
  `glmf::mv` as before. That covers the draft's six products a layer and the injection's `fc` and context K / V
  (chunks of up to 16 columns). Alpha, bias, column strides and the skip flag are honored. Drafts are enqueued from the
  drafter's own thread, which never sets a skip flag, so none is passed: the same as what `glmf::mv` reads there.
- **KS = 8** for every shape: within ~3% of each shape's best in the fixture, and it lets jobs of different shapes
  share one launch.

### The header against a CPU reference

[`engine/xmx-eng-check.cpp`](engine/xmx-eng-check.cpp) includes the same header and links the live `maya_all.lib`
([raw](raw/engine-header-check.txt), card 3, GLM unloaded):

- the dense quantizer: every byte and scale identical to a CPU copy of its rule, including an all-zero block;
- the products for `n_in` x `n_out` 4096 x 4096, 4096 x 1024, 4096 x 12288, 12288 x 4096 and 20480 x 4096 (`fc`), every
  column count from 1 to 16, alpha, bias and a padded `y` stride: max error 1.2-2.5e-7 of the largest output, nothing
  written outside a job;
- three jobs in one launch (q / k / v, 7 columns): 1.5e-7;
- the skip flag set: nothing written.

One round's layer products (5 layers, the drafter's shapes and order, 8 columns, each quantize included):

| Path | us a round |
|---|---:|
| q8_1 quantize + `glmf::mv` (the engine) | 3,407 / 3,408 |
| dense quantize + `dflash_xmx::mv` | 2,221 / 2,221 |

That is 1.19 ms a round, less than the 1.5 ms from the per-shape table: the quantize steps and launches don't shrink.
The engine path's 3.41 ms matches the PTI-profiled 3.44.

### Served A/B

[`engine/xmx-ab.ps1`](engine/xmx-ab.ps1) on Zeus: one exe (`generate.exe` MD5 `a714cca9`), the switch off (O) and on
(X), order O X X O, each pass a fresh server on the live config replaying the same four EIC copy-edit requests (~2.8k
tokens in, temperature 0.2, seed fixed). GLM unloaded from llama-swap during the run and restored after.

| Request | Tokens | O ms/tok (passes 1, 4) | X ms/tok (passes 2, 3) | Change |
|---|---:|---|---|---:|
| edit_04 | 1,833 | 19.403 / 19.465 | 19.156 / 19.179 | -1.37% |
| edit_13 | 1,146 | 19.079 / 19.083 | 18.777 / 18.798 | -1.54% |
| edit_16 | 851 | 20.669 / 20.676 | 20.286 / 20.345 | -1.73% |
| edit_21 | 2,192 | 19.445 / 19.461 | 19.246 / 19.241 | -1.08% |
| All | 6,022 | 19.549 | 19.285 | **-1.35%** |

- **Output:** content and reasoning identical across all four passes of every request.
- **Drafts:** accepted drafts moved by at most one a request (the drafter's float rounding); 2,218 rounds in both
  arms.
- **The engine's profile** ([raw](raw/engine-dflash-prof.txt)): draft 13.0-13.6 -> 11.5-12.0 ms a round. The verify
  window grows by 0.7-1.0 ms, because card 0 now starts it sooner.

The gain is what the [draft-wait measurement](../2026-11-29-draft-wait/) predicts for a draft ~1.45 ms faster: card 0
waits ~0.85 ms less a round, and the round keeps ~0.72 ms of it (85%).

## Live

Live since 2026-11-29 02:54 CT ([`live/go-live.ps1`](live/go-live.ps1), [log](raw/live-run.log)):

- the A/B's exe (MD5 `a714cca9`) copied unchanged to a new runtime dir, `rt-glm-dflash-xmx-20261129`;
- the config's `exe` pointed at it and `STRATA_GLM_DFLASH_XMX=1` added, nothing else (backup
  `.bak-pre-dflash-xmx-20261129`);
- GLM reloaded in llama-swap and six EIC copy-edit requests replayed through it ([raw](raw/live-results.jsonl)).

The engine runs the new exe and logs "Q8_0 products on XMX (46 matrices)". The four A/B requests gave the A/B's
content and reasoning hashes at its speed:

| Request | A/B X ms/tok | Live ms/tok |
|---|---|---:|
| edit_04 | 19.156 / 19.179 | 19.164 |
| edit_13 | 18.777 / 18.798 | 18.766 |
| edit_16 | 20.286 / 20.345 | 20.288 |
| edit_21 | 19.246 / 19.241 | 19.169 |

Rollback: copy the backup over the config and unload GLM in llama-swap.

## Also measured, not kept

- **Reading the existing layouts in place:**
  - A straight from the q8_1 blocks (36-byte rows);
  - B as `col_major` straight from the Q8_0 rows (34-byte blocks);
  - no repack.

  It gave wrong sums (error ~1 relative) and was slower (330-520 GB/s). The matrix loads need the repacked layout.
  [Raw](raw/bench-inplace.txt).
- **Four blocks per loop step** (`U = 4`, four tiles in flight) helped only where too few sub-groups were running
  (1024 x 4096 at KS 4: 17.1 -> 13.1 us). At each shape's best KS it was 1-12% slower than one block a step.
- **A copy of the live kernel** compiled into the fixture (`launch_dp4a`, still in the source) ran at ~123 GB/s, 2.8x
  slower than the engine's own kernel on every shape, under both `-O3` and the engine's compile and link flags. That
  copy diverges from the engine somewhere not yet found. It is not used as a baseline.

## What the engine needs

- **Weights.** Repack the drafter's Q8_0 matrices into the tile layout at load. If every product of those matrices goes
  through the new kernel, it replaces the Q8_0 layout at the same size. Card 3 has no room for a second 1.2 GB copy.
  An 8-row tile costs the same for 1 to 8 columns, so the kernel can take every column count the drafter uses.
- **Activations.** The quantize step writes the dense int8 `[8][K]` layout and float scales instead of q8_1 for these
  jobs.
- **The job contract** of `glmf::mv`: `ncol` below 8 (zero or repeat the padding rows, store only `ncol`), `alpha`,
  `bias`, `y_cstride`, several jobs in one launch, and the skip flag every kernel reads first.
- **A served A/B** on the EIC copy-edit replays: decode time, acceptance per round, and identical output.

All four are done ([In the engine](#in-the-engine)). The Q6_K head (154,880 x 4096, 2.75 ms a round at ~31% of the
memory's speed) is the next product. Its 16-value sub-blocks have their own scales, which one 32-deep int8 matrix op
cannot apply. That needs a different tile plan: [HEAD-DESIGN.md](HEAD-DESIGN.md).

## Files

- [`engine/`](engine/): the engine header, the patch and its diff, the header check, the build scripts and the served
  A/B.

- [`drafter-mvc-bench.cpp`](drafter-mvc-bench.cpp): the fixture (MD5 `541da2c8`). Its kernels:
  - `xmx_q8_0_nc8` (the XMX kernel);
  - `xmx_inplace`;
  - `launch_dp4a` (the copy that is not used).

  Built with `-DREAL_MV`, it also times `glmf::mv`.
- [`build-engine-linked.cmd`](build-engine-linked.cmd): the build with the engine's compile and link flags, linked to
  the live `maya_all.lib`.
- [`build-standalone.cmd`](build-standalone.cmd): the build without the engine.
- [`run.cmd`](run.cmd) `<iters> [-real]`: runs on `level_zero:3` with the live runtime DLLs.

The engine-linked table came from the previous revision of the source, which differs only in the list of kernels it
runs (it also ran `U = 4` and the dp4a copy, not `xmx_inplace`).

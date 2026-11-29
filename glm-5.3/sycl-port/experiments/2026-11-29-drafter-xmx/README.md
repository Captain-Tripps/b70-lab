# An XMX kernel for the DFlash2 drafter's Q8_0 products (2026-11-29, fixture only)

**On one B70, an int8 matrix-engine kernel runs the drafter's 8-column Q8_0 products 1.6-2.6x faster than the
engine's kernel: 540-580 GB/s against 300-350 on the large shapes. Per round that is ~3.4 ms of layer products down to
~1.9 ms, about 3% of decode, if it holds in the engine. Not in the engine yet.**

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

The Q6_K head (154,880 x 4096, 2.75 ms a round at ~31% of the memory's speed) is the next product. Its 16-value
sub-blocks have their own scales, which one 32-deep int8 matrix op cannot apply. That needs a different tile plan.

## Files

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

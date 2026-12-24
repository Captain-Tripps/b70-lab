# Q6_K weights fed to the matrix units without unpacking

One-card test, not in the engine yet. A 6-bit code splits into a 4-bit part and a 2-bit part, `q = lo + 16 * hi`. Both
packed parts go into `dpas` as they are, against int8 activations: `lo` as `u4`, `hi ^ 2` as `s2`. That subtracts the 32
for free. The two results are added with a shift of 4 and then scaled per group of 16.

- Hardware: Arc Pro B70, Linux, no model loaded. 300 calls per number, median of the GPU's own timestamps.
- Size: 24,576 rows x 4,096 inputs, the shape of GLM-5.3-Flash's q, k and v for one layer. 82.6 MB, the same bytes as Q6_K.
- Layout: tiles of 16 rows x 256 inputs, one tile row a thread.

| Variant | Card 0 | Card 1 |
|---|---:|---:|
| Only read the weights | 136.8-137.9 us | 137.1-137.3 us |
| **Matrix units** | **138.0 us (598 GB/s)** | **138.3-138.4 us** |
| Matrix units, prefetch 1 block ahead | 149.6 us | 149.9-150.0 us |
| Matrix units, prefetch 2 | 169.7-169.8 us | 170.1 us |
| Matrix units, prefetch 4 | 178.8-178.9 us | 179.3-179.4 us |
| Matrix units, 2 tile rows a thread | 148.1-148.4 us | 148.6-149.0 us |

**The math costs about 1 us on top of reading the weights.** The engine's current kernel took 176 us at this size in
November on Windows. I have not timed it on Linux yet, so do not read 176 -> 138 as a like-for-like gain.

## Correctness

With inputs small enough that no float can round, and strict float math, 24,576 of 24,576 outputs equal the plain
calculation. Checked with scales / activations up to 1 / 63, 63 / 1 and 7 / 9, on card 0. With full-range random inputs
and the compiler's default float math, over half of the checked rows differ from the plain calculation, by at most
1.3e-4 relative. An engine build has to be compared on its text.

## Build

`icpx -fsycl -O2 -std=c++17 q6k_dpas_test.cpp -o q6k_dpas_test`

Next: time the engine's current kernel on Linux at the same size, then build this one into the engine.

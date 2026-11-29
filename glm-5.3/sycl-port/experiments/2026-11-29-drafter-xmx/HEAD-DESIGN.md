# The drafter's Q6_K head on XMX: design notes (2026-11-29, not built)

The DFlash2 drafter's head is the next product after the layers: 154,880 x 4096 Q6_K, 7 columns a round, 2.75-2.80 ms
on the dp4a kernel at ~31% of the memory's speed (the engine's own timing at load: 2.80 ms dp4a, 2.85 ms on the
emulated tensor-core path). This is the plan, with what it is worth and what has to be checked first.

## Constraints from the code

- **The weights are shared.** The drafter's head is `head.q`, the target's own output head (`glm_dflash.dp.cpp`,
  `draft_start`). The target's verify window reads the same matrix on card 3. The Q8_0 approach (repack in place at
  load, same bytes) would change the target's input too.
- **Q6_K's scales are 16 values apart.** A value is `d * sc[j] * (q - 32)`, with a signed 8-bit scale `sc[j]` per 16
  and an fp16 `d` per 256. One int8 matrix op is 32 deep, so it spans two scales.
- **Card 3 is close to full.** A second copy of the head at 8 bits a weight is ~634 MB, plus scales. The free memory
  on card 3 with GLM loaded has to be read before choosing that.

## Options

| | Weights in memory | Matrix ops | Risk |
|---|---|---|---|
| A. A drafter-only copy as int8 `q - 32` tiles, scales apart | +~640 MB on card 3, 8 bits a weight | 2 int8 ops per 32 inputs (each with one half of the activations zeroed), each scaled by its own `sc` | the memory; the head reads 22% more bytes |
| B. Keep Q6_K, unpack each tile to int8 in shared local memory, then load it | none | as A | instruction-bound unpacking (what limits the IQ2_S experts) |
| C. Keep Q6_K, unpack to fp16 `q - 32` (exact), fp16 ops 16 deep (one scale an op) | none | 1 fp16 op per 16 inputs | the activations in fp16 (fine for a drafter), unpacking cost as B |
| D. Share one new layout with the target's head | none | the target's verify head also on XMX | changes the target's logits (outputs move; a separate audit) |

Folding `sc[j]` into the weights as int8 doesn't fit (`32 x 127` > 127), and it can't go into the activations (it
depends on the row).

## What it is worth

From the [draft-wait measurement](../2026-11-29-draft-wait/): card 0 saves `min(wait, s)` a round when the draft gets
`s` ms faster, and the round keeps 82-100% of that.

- The layers on XMX (served, the engine's profile: draft 13.3 -> 11.8 ms): `s` = ~1.45 ms, which measured -1.35%.
- The head at ~560 GB/s (A) or ~450 (B / C): ~1.1-1.2 ms instead of 2.8, so `s` = ~1.6 more.
- Together, `s` = ~3.0: ~1.57 ms of card 0's wait a round against ~0.85 for the layers alone. At the 85% the layers
  kept, the head adds ~0.6 ms a 53 ms round, ~1.1-1.2% of decode on top of the layers' 1.35%.

**It overlaps the frequency-ranked draft vocabulary (L8).** A draft head of ~32k rows would cut the same 2.8 ms to
~0.6 ms on the current kernel, with no new kernel and no card 3 memory. It costs acceptance whenever the target picks a
token outside the subset. On top of a 32k head, XMX would save only ~0.3 ms more. The two should be compared before
either is built.

## Order of work

1. Read card 3's free memory with GLM loaded (decides whether A is possible).
2. In the fixture, time B and C against the engine's Q6_K kernel at 7 columns. If either gets near 450 GB/s it is the
   choice: no memory and no change to the target.
3. Measure L8's acceptance cost offline: the share of the target's accepted tokens in the top-N most frequent tokens
   over the EIC replays, for N = 16k / 32k / 64k.
4. Build whichever wins, behind its own switch, then a served A/B on the EIC replays.

# GLM-5.3-Flash on two pairs of cards (Linux, 2026-12-24)

**Live on both GLM-5.3-Flash models, stock and abliterated.** Writing is 11% faster on the stock model and 7% on the
abliterated one, and long prompts read as fast as they did on the old four-part layout.

Four Arc Pro B70s, Ubuntu, Maya-M, DFlash2 drafter, 128k context, served through the engine's own server. Until now GLM's
45 layers were cut into four parts, one a card, so for one word three cards waited. Now two cards work on every layer
together, and the two pairs form a two-stage line: 24 layers on the first pair, 21 on the second.

## Results

"Before" is the live build of the night before: four parts, Q6_K core weights already on the matrix units.

| | Before | Pairs, first version | Pairs, live now |
|---|---:|---:|---:|
| Writing, five seeded prompts, stock | 65.1 tok/s | 72.2-72.3 | **72.0** |
| Writing, abliterated | 62.9 tok/s | 67.3 | **67.5** |
| Two chats at once, together, stock / abliterated | 57.2 / 55.1 tok/s | 65.7-65.8 / 61.5-61.6 | **65.8 / 61.5** |
| 49,896 tokens to the first word, stock | 22.0 s | 26.4-27.2 s | **21.5-22.2 s** |
| 49,896 tokens, abliterated | 22.3-22.4 s | 26.8-27.6 s | **21.8-22.5 s** |
| 111,498 tokens (near full), stock / abliterated | 49.2 / 50.1 s | 61.4 / 62.2 s | **48.8 / 49.7 s** |

By kind of text, stock, before against live: code 78.6 -> 80.9 tok/s, story 54.5 -> 64.9, chat 56.0 -> 66.1,
rewrite 62.6 -> 72.1, ads 60.9 -> 67.9.

**Limits:** four reads of the 49,896-token document per model and build, one near-full read a model. The long documents
here are generated logs. On ordinary text (Python source) the live build reads 28,996 tokens in 13.2 s and 26,023 in 11.6.
The four-part layout took about 13.3-13.5 s for the first of those in an earlier session, so call reading level, not
faster. The texts of ads and rewrite differ between builds because sums are added in another order. One card has only
about 0.6 GB of VRAM free.

## How the pairs work

- **Rows are halved.** Each card of a pair computes half the output rows of every sliced matrix from the full input, then
  the two swap halves directly, card to card. Linux only: Windows has no peer access between these cards.
- **Attention goes by heads while writing** (`STRATA_GLM_TP_HEADS=1`). Convolution, recurrence, gate and norm stay inside
  one head, so the swap moves behind them and shrinks from 48 KB to 4.6 KB.
- **At most eight swaps are queued ahead** (`STRATA_GLM_TP_AHEAD=8`). This is what made pairs pay. Without it they only
  tied with the old line: the layers of a guess already known to be wrong were still queued, and the next round waited
  behind them. A wrong guess cost 6.2 ms, now 0.6. Writing went from 61.9 to 68.6 tok/s with the same texts.
- **Core weights feed the matrix units directly** (`STRATA_GLM_Q6X=1`, `STRATA_GLM_Q6X_SH=1`), from the
  [one-card test](../2026-12-23-q6k-matrix-units/).

November's note called this layout ~25% slower on Windows. It used the pipelined window without the queue limit and
swapped through host memory.

## How reading works

The first version halved only the experts and the big matrices and read long prompts 20-25% slower than the old layout.
The first pair is the slow stage, so what counts is work both of its cards still repeated. In the order it was removed,
28,996 tokens of Python source, seconds to the first word:

| Step | Switch | Seconds |
|---|---|---:|
| Experts and matrices halved | `STRATA_GLM_TP_PREFILL=1` | 19.5 |
| Attention by heads, expert middles swapped as 16-bit, expert inputs packed once | no switch for the first two, `STRATA_GLM_PF_PACK1=1` | 15.6-15.9 |
| Each card runs the hyper-connections and the router for half of the words only | `STRATA_GLM_PF_WSPLIT=1` | 15.3 |
| Each card does all 64 heads for half of the words | `STRATA_GLM_PF_AWORDS=1` | 15.1 |
| **All 64 heads share one fetch of the source rows** | `STRATA_GLM_ATTN_SHARE=1` | **13.2** |

**The last one is the big one.** The attention kernel ran groups of 16 heads, and every group fetched the same ~2,050
source rows of a word again. With all 64 heads in one group the rows are fetched once. In a one-card test at 64 heads x
512 words that takes the kernel from 15.44 to 5.48 ms with bit-identical outputs. It needs the step before it: with the
heads divided over two cards, a group can only hold 32 (14.84 -> 11.42 ms).

The halves by words run on chunks of 32 tokens and up whose length divides by 4. Other chunks take the path by heads.

## Tried and left out

| What | Result |
|---|---|
| Drafter on a card of the first pair | Writing 70.1 -> 61.6 tok/s, same texts. The first pair is already busy with the next round while the drafter runs |
| The same plus one layer moved (split 23) | 28,996 tokens 15.9 -> 15.0 s, writing 60.3 tok/s |
| Split 22, 23 and 25 with the drafter where it is | 67.0 / 68.5 / 68.9 tok/s against 70.1 at 24. 22 and 23 also run out of room when a prompt has to be read |
| Chunks of 3,072 or 4,096 | ~1% on the longest text, slower on shorter ones |
| Short last chunk | No gain, 15.99 against 15.87 s |
| Prompts under 2,000 tokens cut in two | No gain once warm |

## Checks

- Full safety run on stock and abliterated: 24 and 8 rounds of growing chats, a near-full context with a second chat
  beside it, a restart, two chats at once. No wrong answers, no engine errors.
- Fourteen documents of 444 to 28,996 tokens with a hidden fact: 14 of 14 right on both models.
- Four turns of a 7,000-token chat are the same with and without another chat in between, on both models. An earlier build that did
  not save the partner cards' state got two of the four wrong, so this test does catch the fault.
- Layer outputs against the first pairs version, 1,176-token prompt: the last layer's input differs by 0.18 (stock) and
  0.21 (abliterated) relative. A control where only rounding can change (mixer sub-batches of 448) differs by 0.20 and
  0.19. No layer jumps.

## Files

- [`two-pairs.patch`](two-pairs.patch): the source changes on top of the Linux tree that has
  [the row limit lifted](../2026-12-23-row-limit-2048-linux/). Every step sits behind its switch.
- [`attn_fetch_bench.cpp`](attn_fetch_bench.cpp): the one-card test of the attention kernel, 16 heads against 32 and 64 a group.
- [`settings.env`](settings.env): the switches as they run live, next to `--layer-split 24 --prefill 2048`.

## Next

Not built: one shared copy of a saved chat's attention caches (both partners store their own, so a chat takes 0.48 GB
instead of 0.24), chunk lengths that do not divide by 4, and a short read at load time so the first prompt is not
0.3-0.5 s slower.

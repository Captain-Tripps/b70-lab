# How long card 0 waits for the DFlash2 drafts (2026-11-29, diagnostic build)

**On real EIC copy-edit requests, card 0 waits for the drafts in ~60% of rounds, 2.9 ms a round on average. Holding
the drafts 2 ms longer adds 1.64 ms a round (82%). So the draft is on the critical path most of the time, and a faster
drafter pays off, but less than its full saving: the drafter XMX kernel's 1.5 ms a round is worth ~0.7-0.9 ms a
round, ~1.4-1.7% of decode, not the ~3% the fixture estimate assumed.**

This tests the assumption under the [drafter XMX estimate](../2026-11-29-drafter-xmx/) and the frequency-ranked draft
vocabulary lead (L8): that draft time is on the critical path. From the earlier traces only ~1-4.5 ms of a round's
draft time could be holding anything up (drafts ready at 9.3-12.9 ms after the anchor starts, card 0's layers 8.1-8.4
ms), so it needed a direct measurement.

## How a round runs

At the end of a round the engine starts the next anchor's window on card 0 (`win_pipe_begin`), then kicks the next
draft on card 3. At the top of the next round it waits for the draft (`draft_finish`) and only then pushes the drafts
to card 0 (`win_pipe_push`). Card 0 idles from the moment it finishes the anchor until the drafts arrive. Per round:

`wait = (drafts pushed) - (card 0 done with the anchor)`, both in ms after the anchor started.

## What the diagnostic build adds

[`draftwait-patch.py`](draftwait-patch.py) on Codex's live tree (the Q6_K recentering build), two files:

- `glm_window.dp.cpp`: after the crew thread enqueues part 0 of the window's first token, it submits a barrier on
  card 0's queue. A watcher thread waits on it and stamps the time (`a0`).
- `glm_dflash.dp.cpp`:
  - the `STRATA_GLM_DFLASH_TL` timeline gets `a0` on each round;
  - `STRATA_GLM_DFLASH_DELAY_US` holds the drafts that long (host spin) before the push, only in pipelined rounds.

The delay is the causal check. If the drafts gate card 0 in every round, the round grows by the full delay. If they
never do, it doesn't grow at all.

Built from the live tree (exe MD5 `263f5b87`), not deployed.

## Run

[`draftwait-ab.ps1`](draftwait-ab.ps1) on Zeus, GLM unloaded from llama-swap and restored after. Four server starts in
the order T0 D2 D2 T0 (T0: timeline on; D2: timeline on plus a 2,000 us delay), each replaying the same four EIC
copy-edit requests (`edit_04`, `edit_13`, `edit_16`, `edit_21`, ~2.8k tokens in, temperature 0.2, seed fixed).

All 16 responses per request matched on content, reasoning, token counts and accepted drafts, across all four passes.

## Results

| Request | Tokens | Rounds | T0 ms/tok | D2 ms/tok | Added a round, ms |
|---|---:|---:|---:|---:|---:|
| edit_04 | 1,833 | 665 | 19.456 | 20.040 | 1.611 |
| edit_13 | 1,146 | 406 | 19.097 | 19.688 | 1.667 |
| edit_16 | 851 | 346 | 20.676 | 21.324 | 1.595 |
| edit_21 | 2,192 | 801 | 19.442 | 20.047 | 1.655 |
| All | 6,022 | 2,218 | 19.555 | 20.157 | 1.635 |

A round is 53.1 ms and yields 2.72 tokens. The 2 ms delay cost 1.64 ms a round, 82% of it, and the four requests
agree within 0.07 ms.

Card 0's wait per round, from the timelines ([summary](raw/draftwait-summary.txt)):

| Pass | Rounds | Drafts ready, median ms | Card 0 done, median ms | Wait p10 / p50 / p90, ms | Rounds that waited | Mean wait, ms |
|---|---:|---:|---:|---|---:|---:|
| 1 T0 | 2,220 | 13.00 | 11.46 | -10.8 / 2.1 / 7.1 | 59.4% | 2.84 |
| 2 D2 | 2,220 | 15.04 | 10.43 | 1.5 / 4.3 / 9.3 | 100% | 4.87 |
| 3 D2 | 2,220 | 15.04 | 10.48 | 1.5 / 4.3 / 9.3 | 100% | 4.84 |
| 4 T0 | 2,220 | 13.01 | 11.19 | -8.3 / 2.3 / 7.2 | 60.5% | 2.90 |

A negative wait means the drafts were already there when card 0 finished the anchor. The delay moved the mean wait by
exactly 2.0 ms, but the round by only 1.64: some of card 0's idle time is absorbed by slack further down the pipeline.

## What a faster draft is worth

If the draft were `s` ms faster, card 0 would save `min(wait, s)` in each round that waits. Averaged over the T0
rounds:

| Draft faster by, ms | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---:|---:|---:|---:|---:|
| Card 0 wait saved a round, ms | 0.29 | 0.59 | 0.88 | 1.16 | 1.57 |

The round saving is that times somewhere between the 82% the delay showed and 100%:

- **Drafter XMX, the layers** (3.44 -> ~1.9 ms, `s` = 1.5): 0.72-0.88 ms a round, **~1.4-1.7% of decode**.
  Measured since, in the engine: the draft got ~1.45 ms faster and served decode -1.35%, ~0.72 ms a round
  ([drafter XMX](../2026-11-29-drafter-xmx/#in-the-engine)), at the low end of the range.
- **Plus the Q6_K head on XMX** (2.75 ms at ~31% of the memory's speed; at the layers' ~57% it would be ~1.5 ms,
  `s` = ~2.8 together): ~1.25-1.5 ms a round, ~2.4-2.9%.
- **Frequency-ranked draft vocabulary** (L8) cuts the head's rows. A head ~80% smaller saves ~2.2 ms (`s` = 2.2):
  ~1.0-1.25 ms a round, ~1.9-2.3%, less whatever acceptance it loses. It overlaps the head XMX: both shrink the same
  2.75 ms.

The savings flatten past ~3 ms because ~40% of rounds don't wait at all.

## Caveats

- `a0` is when the host thread sees the barrier complete, a little after card 0 is really done. That makes the
  measured wait slightly short. The delay slope doesn't depend on it.
- Adding time and removing it are not exactly mirror images, and the 82% transfer was measured for adding. The ranges
  above use 82-100%.
- Four requests, one prompt type (copy-edit, ~2.8k in). The served A/B of the integrated kernel is the real number.

## Files

- [`draftwait-patch.py`](draftwait-patch.py): the diagnostic patch (`python draftwait-patch.py <tree>`).
- [`draftwait-ab.ps1`](draftwait-ab.ps1): the served run (the request replay and its fixture are not in this repo).
- [`draftwait-parse.py`](draftwait-parse.py): the wait distribution and the savings table from the timelines.
- `raw/`:
  - `tl-<pass>-<arm>.txt`: the per-round timelines;
  - `draftwait-results.jsonl`: per-request timings and output hashes (no text);
  - `engine-dflash-prof.txt`: the engine's DFlash2 round profile per request;
  - `draftwait-summary.txt`: the parser's output.

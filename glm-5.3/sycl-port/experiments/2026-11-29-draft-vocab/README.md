# A frequency-ranked draft vocabulary for the DFlash2 drafter (L8), offline (2026-11-29)

**Closed. On six live EIC copy-edit answers, a top-32k draft head misses 1.8% of the tokens with the best ranking, and
that costs more than the smaller head saves: +1.3-1.7% ms/tok. A 64k head nets -0.6-0.8%. The drafter's Q6_K head on
XMX would save about the same time as the 64k head with no misses
([head design](../2026-11-29-drafter-xmx/HEAD-DESIGN.md)).**

The idea: the drafter's head is the target's full 154,880-row Q6_K output head, 2.8 ms of each draft. A head over only
the N most frequent tokens is smaller in proportion, but the drafter can never propose a token outside it.

## What it saves and what it costs

- **Saving.** The head shrinks to N / 154,880 of its time, so the draft gets `s` = 2.8 x (1 - N / 154,880) ms faster.
  From the [draft-wait measurement](../2026-11-29-draft-wait/), card 0 then waits `E[min(wait, 1.45 + s)] -
  E[min(wait, 1.45)]` less a round (the 1.45 ms is the layers on XMX, already live). The round keeps 82-100% of that.
  It levels off because ~40% of rounds don't wait for the draft at all.
- **Cost.** A token outside the subset that the drafter would have had accepted now ends its round early: one extra
  round. Misses are taken as spread evenly over the answers' tokens. That overstates the cost, since rare tokens are
  less often accepted drafts.

## Run

- **Answers:** the six EIC copy-edit requests replayed through llama-swap right after the drafter XMX kernel went live
  (the same answers as the A/B, [live check](../2026-11-29-drafter-xmx/#live)): 9,142 tokens, 5,834 accepted drafts,
  3,308 rounds. Re-tokenizing each answer gives the engine's count less 6 (the chat template's tokens), so the
  tokenizer matches.
- **Tokenizer:** Maya's own (`tools/strata_tokenizer.py`, GLM's pre-tokenizer), on Zeus's CPU.
- **Rankings:**
  - `id`: token id order, roughly the tokenizer's merge order;
  - `prose`: frequency in 12M characters of book prose (2.75M tokens, 31,723 distinct);
  - `mix`: prose plus the other five answers (leave one out), each normalized to equal weight.
- Special tokens are always in the subset.

## Results

[`l8-estimate.py`](l8-estimate.py) over [`raw/l8-coverage.json`](raw/l8-coverage.json) and the draft-wait timelines:

| Ranking | N | Tokens missed | Draft faster by, ms | Card 0 wait saved, ms a round | Extra rounds | Net ms/tok |
|---|---:|---:|---:|---:|---:|---|
| mix | 16,384 | 5.32% | 2.50 | 1.03 | 310 | +7.2% to +7.6% |
| mix | 32,768 | 1.80% | 2.21 | 0.94 | 105 | +1.3% to +1.7% |
| mix | 65,536 | 0.33% | 1.62 | 0.74 | 19 | -0.6% to -0.8% |
| prose | 32,768 | 3.98% | 2.21 | 0.94 | 232 | +5.1% to +5.5% |
| prose | 65,536 | 0.71% | 1.62 | 0.74 | 42 | -0.2% to +0.1% |
| id | 65,536 | 5.33% | 1.62 | 0.74 | 311 | +7.9% to +8.1% |

All 15 rows are in the script's output. At 32k the extra rounds cost 3.2% while the smaller head saves 1.5-1.8%. Even
at half the cost (if misses are rarer among accepted drafts), 32k comes out about even.

## Caveats

- Six answers, one prompt type. The `mix` ranking learns from five answers of the same kind; a ranking over many more
  EIC answers could do a little better.
- The head's time is taken as linear in its rows. A real smaller head would also carry a fixed launch cost.

## Files

- [`l8-coverage.py`](l8-coverage.py): tokenizes the answers and the prose and counts misses per ranking and N (runs
  on Zeus; the answers and the prose are not in this repo).
- [`l8-estimate.py`](l8-estimate.py): the net estimate from the counts and the draft-wait timelines.
- `raw/l8-coverage.json`: the counts per request (no text).

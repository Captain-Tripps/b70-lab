# MTP against DFlash2 on the EIC copy-edit replays (2026-11-29)

**DFlash2 stays. On four real EIC copy-edit requests it decodes at 19.57 ms/tok against 21.89 for MTP on today's exe
(-10.6%) and 24.36 for the pre-DFlash MTP config as it was (-19.7%).** MTP accepts far more of its drafts (82-87%
against 58-67%), but it drafts one token at a time and DFlash2 drafts a block, so DFlash2 still gets more tokens a
second. The old MTP config to the same config on today's exe is -10.1%: the kernel work since 2026-11-19 (IQ3_XXS
down, Q6_K recentering, AL16 off).

This is item 3 of the 2026-11-29 re-evaluation: replay the same requests with the old MTP config and the current one.

## Run

[`mtp-ab.ps1`](mtp-ab.ps1) on Zeus, GLM unloaded from llama-swap 01:23:53-01:46:06 CT and restored after. Six server
starts in the order D M N N M D, each replaying the same four requests (`edit_04`, `edit_13`, `edit_16`, `edit_21`,
~2.8k tokens in, temperature 0.2, seed fixed), each after a warm-up.

| Arm | Exe (MD5) | Config |
|---|---|---|
| D | `rt-glm-dflash-q6recenter-20261128` (`1bf4dbc5`) | the live config (DFlash2, split 13,24,35) |
| M | `rt-glm-al16-20261119` (`79f714d1`) | the pre-DFlash MTP config as it was (`.bak-predflash-20261128`, split 14,25,36) |
| N | `rt-glm-dflash-q6recenter-20261128` (`1bf4dbc5`) | MTP with today's kernel settings (Q6_K recentering, AL16 off), split 14,25,36 |

Within each arm both runs of a request matched on content, reasoning, token count and accepted drafts. M and N matched
each other on every request. D differs from them: with sampling on, the draft method changes which tokens are drawn,
so D and the MTP arms write different answers of different lengths.

## Results

| Request | D tokens | D ms/tok | MTP tokens | M ms/tok | N ms/tok | D accepted | MTP accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| edit_04 | 1,833 | 19.456 | 1,331 | 24.267 | 21.819 | 63.6% | 85.2% |
| edit_13 | 1,146 | 19.112 | 1,127 | 23.886 | 21.477 | 66.7% | 87.0% |
| edit_16 | 851 | 20.701 | 921 | 24.839 | 22.324 | 57.6% | 82.5% |
| edit_21 | 2,192 | 19.452 | 3,523 | 24.416 | 21.939 | 63.0% | 84.7% |
| All | 12,044 | 19.565 | 13,804 | 24.357 | 21.891 | | |

ms/tok is the mean of the two runs. D is faster per token on every request, by 7.3-11.3% against N.

Per request, the time also depends on how long the answer is, and that changes with the sampled path, not the method:
MTP wrote 27% fewer tokens than D on `edit_04` and 61% more on `edit_21`. Four requests are not enough to say either
method writes shorter answers, so ms/tok is the comparison. Prompt read was the same in all three arms (1.145-1.167
ms a token).

## Files

- [`mtp-ab.ps1`](mtp-ab.ps1): the run (it uses Codex's request replay and the request fixture, neither in this repo).
- `raw/mtp-results.jsonl`: per-run timings and output hashes (no text).
- `raw/run.log`: the run's log: exes, arguments, times.

# DFlash2 verify-window patch stack (Windows engine, 2026-11-28)

The patch scripts that rebuild the **Windows** GLM-5.3 engine's DFlash2 verify window. The Linux engine, live since December and two pairs of cards, is in [linux-port](../../../../linux-port/#two-pairs-of-cards-on-glm-2026-12-24).

**These are the patch scripts for the verify-window step of the live GLM-5.3 engine: the edits that went live
2026-11-28 but were applied by hand on the build machine and never committed. On 2026-12-10 the whole live chain
was replayed from these scripts onto a fresh copy of the recipe L14 tree: the rebuilt engine answered the 15 test
prompts identically to the live one, word for word, at the same speed (47.4 vs 47.3 tok/s).**

`chain_apply.sh` replays the full live chain in the order the steps went live: al16
(`glm_r3_al16.py`, in [`../2026-11-19-decode-lessons`](../2026-11-19-decode-lessons)) -> the winq stack below ->
IQ3_XXS down (`../2026-11-28-iq3xxs-down`) -> Q6 recenter (`../2026-11-28-q6-recenter`) -> drafter XMX
(`../2026-11-29-drafter-xmx`). Its tree and Python paths are those of the build
machine (`D:\maya-sycl`, `/mnt/d/maya-sycl`); change them before you run it.

## The scripts

| Script | Switch | What it does | Status |
|---|---|---|---|
| `glm_winq.py` + `glm_winq.hpp` | `STRATA_GLM_WIN_QCTX=1` | The pipelined verify window runs every part but the last on queues in its own card's context; a window token's hop between parts goes through a host-USM flag + an ESIMD spin instead of a host wait. | live |
| `glm_spinfence.py` | always on with the window | A system acquire fence before every host-word spin load in `glm_fast.dp.cpp`. Without it a kernel that starts before the host's answer spins to its ~60 s clock bound - the 11-28 W3-W8 hangs and the crew-round stalls. | live |
| `glm_pti.py` | `STRATA_GLM_PTI=<csv>` | PTI device timeline for DFlash rounds (round marks + window trace to CSV). | test tree only |
| `glm_mvb.py` | `STRATA_GLM_MVBENCH=1` | In-engine GEMV microbench: times the KDA projection `mv()` jobs on the real loaded weights. | test tree only |
| `glm_mvb2.py` | `STRATA_GLM_MVBENCH=1` | TP probe: MoE gate_up/down at full expert width vs `n_ff / 4` (a tensor-parallel slice), and the `hc` launch alone. | test tree only |
| `glm_tp.py` + `glm_tp.hpp` | `STRATA_GLM_TP_PEER=<device>` | Tensor-parallel pair for part 0 (milestone 2): rows split between two ranks, halves swapped through host USM. Token path only. | exact, parked |
| `glm_tp2.py` | (on the TP pair) | Milestone 3: the batched verify window on the TP pair. | exact, parked |

The TP results and the DFlash2 cutoffs are in the 2026-11-28 STATUS / sycl-port README entries
(`f6415cf`); this folder supplies the scripts those entries reference.

## Known deltas vs the live engine (2026-12-10 audit)

The live engine also carries a `WIN_NOBOUND` diagnostic switch and three timing printouts that were hand-added and
never saved. The replay lacks them; everything else matched, including the `glm winq` / `glm hop` / `glm spec`
markers in the engine log.

## Consumer

The 2026-12-10 abliterated GLM runtime (`D:\maya-sycl\rt-glm-dflash-xmx-ablit-20261210`, llama-swap id
`glm-5.3-flash-maya-sycl-ablit`) runs this same chain plus the load-time ablation env
(`STRATA_GLM_ABLATE*`); the stock-off replay above is its regression gate.

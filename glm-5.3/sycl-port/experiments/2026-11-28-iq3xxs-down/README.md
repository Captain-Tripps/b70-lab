# IQ3_XXS expert down: sign expansion as integer bit tricks (2026-11-28, live)

**Decode is 2.1% faster on real copy-edit requests, with identical output. Live since 2026-11-28.**

fixups16 replaced SYCLomatic's byte-vector sign handling with integer bit tricks for IQ2_S and IQ3_S. It missed
IQ3_XXS, the format of the routed experts' down projection on layers 13-44 of Maya-M. That one decode dot (`dw<18>` in
`src/kernels/cuda/glm_fast.dp.cpp`) still did a `dpct::vectorized_binary<sycl::uchar4>` compare and subtract per sign
word. It now gets the same form as IQ2_S: one multiply turns 4 sign bits into 0xFF bytes, then a per-byte negate
`(g ^ m) + (m & 0x01010101)`.

- Patch: [`glm_iq3xxs_sign.py`](glm_iq3xxs_sign.py) `<tree>`. It is idempotent, and `-DSTRATA_IQ3XXS_OLDSIGN` builds
  the old form. On the tree of the previous live build, it reproduces the tested source byte for byte.
- Exactness: [`check_iq3xxs_sign.py`](check_iq3xxs_sign.py) `<tree>/third_party/ggml/ggml-common.h` compares old and
  new for every sign byte, every `iq3xxs_grid` word and both halves: 131,072 cases, 0 mismatches. The trick needs every
  grid byte to be nonzero; the grid's bytes are 4-62, so the +1 never carries into the next byte.

## Results

| Run | Before | After |
|---|---:|---:|
| Kernel bench (`STRATA_GLM_MVBENCH=1`), IQ3_XXS down a layer, cards 1-3 | 93-97 us | 65-68 us |
| CLI t200 greedy, plain decode | 32.11 ms/tok | 31.33 |
| CLI t200 greedy, DFlash2 | 19.82 ms/tok | 19.36-19.40 |
| **Served, real copy-edit requests, decode** | **20.40-20.43 ms/tok** | **19.97-20.00** |
| Served, same requests, wall time for 4 | 136.0-136.3 s | 133.4-133.6 |

IQ2_S gate/up and IQ3_S down are unchanged (they already had the bit tricks). Tokens were identical in every pair.

The served A/B is the one that counts:

- **Requests.** 4 real copy-edit requests (about 2.8k tokens in, 0.85-2.2k out, mostly thinking), replayed with the
  copy editor's own system prompt, schema, temperature 0.2 and `max_tokens`, plus `seed: 1234` so outputs can be
  compared. The requests are a book's text and are not in this folder.
- **Arms.** L = the live exe, A = the test tree without the change, K = with it. They run in the order L A K K A L, on
  the launcher llama-swap uses (start guard + `server.py --engine strata`), on a side port.
- **Script.** [`eic-ab.ps1`](eic-ab.ps1) + [`eic-replay.py`](eic-replay.py). Per request: [`results.txt`](results.txt).
- **Outcome.**
  - All 24 responses were identical across arms and passes (content, reasoning and token counts).
  - Every request was 0.41-0.46 ms/tok faster under K.
  - A matched L, so the test tree stands in for the live build.
  - Prefill was ~9.5% of the wall time.
- **Deployment.** After going live, [`eic-deploy-verify.ps1`](eic-deploy-verify.ps1) replayed two of the requests
  through llama-swap: same outputs, 19.86 / 19.88 ms/tok.

Limits: one book, 4 requests, 2 passes an arm, short prompts. The long whole-book reads (47k-85k tokens) were not
replayed. Real requests send no seed, so their lengths vary; the per-token gain should not.

## Tried the same day, not kept

| Change | Result |
|---|---|
| `GU_WARPS` 4 / 8 / 32 instead of 16 (gate/up sub-groups a work-group) | gate/up 164 / 104 / 130 us vs 104; no gain |
| `DOWN_ROWS` 8 / 16 instead of 4 (down rows a work-group) | IQ3_XXS down 60-66 us vs 65, IQ3_S down 68 / 85 vs 65; end to end 31.34 / 31.48 plain, 19.41 / 19.43 drafted vs 31.33 / 19.36-19.40: flat |
| Window-start tier boundary forced on every card (`STRATA_GLM_WIN_NOBOUND=2`, diagnostic) | 19.93 vs 19.97 ms/tok, tokens identical: not a cost. Skipping it (`=1`) crashes |

## Not done

The prompt path's decoders `dwm<18>` and `dec_sub<18>` still use the old sign form. The same math and the same proof
apply. Prefill is ~9.5% of a copy-edit call, so the upside is small.

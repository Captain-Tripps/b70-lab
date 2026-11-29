"""Net value of a top-N draft head from l8-coverage.json and the draft-wait timelines.

Usage: python l8-estimate.py <l8-coverage.json> <tl T0 files...>
Saving: the head shrinks from 2.80 ms in proportion to its rows. On top of the layers on XMX (the draft already 1.45
ms faster), card 0's wait falls by E[min(w, 1.45 + s)] - E[min(w, 1.45)] a round, of which the round keeps 82-100%
(draft-wait README). Cost: each output token outside the subset that the drafter would have had accepted ends its
round early, one extra round. Misses are assumed uniform over output tokens (conservative: rare tokens are less often
accepted drafts).
"""
import json, sys
cov = json.load(open(sys.argv[1]))
W = []
for fn in sys.argv[2:]:
    R = []
    for ln in open(fn):
        f = ln.split()
        if not f or f[0] == 'c' or 'a0' not in f: continue
        a0 = float(f[f.index('a0') + 1]); bar = f.index('|'); v = [float(x) for x in f[1:bar]]
        if a0 > 0: R.append(v[1] - a0)
    W += R[1:]
E = lambda s: sum(min(max(w, 0), s) for w in W) / len(W)
HEAD, V, XS = 2.80, 154_880, 1.45
req = cov["requests"].values()
tok = sum(r["completion_tokens"] for r in req); acc = sum(r["accepted"] for r in req); ms = sum(r["predicted_ms"] for r in req)
retok = sum(r["tokens_retok"] for r in req)
rounds = tok - acc
T0 = ms / rounds                                  # ms a round, live XMX
base = ms / tok
print(f"rounds {len(W)} of wait data; eval {tok} tokens ({retok} re-tokenized), {acc} accepted drafts, {rounds} rounds,"
      f" {T0:.2f} ms a round, {base:.3f} ms/tok")
print("rank   N      miss%   s_head  wait saved  extra rounds  net ms/tok (82% .. 100%)")
for lab in ("id", "prose", "mix"):
    for N in map(str, (4096, 8192, 16384, 32768, 65536)):
        miss = sum(r[lab][N] for r in req) / retok
        s = HEAD * (1 - int(N) / V)
        dw = E(XS + s) - E(XS)
        X = miss * acc
        out = []
        for k in (0.82, 1.0):
            new = (rounds + X) * (T0 - k * dw) / tok
            out.append(f"{100 * (new / base - 1):+.2f}%")
        print(f"{lab:5s} {N:>6s}  {100*miss:6.2f}  {s:5.2f}   {dw:6.3f}     {X:7.1f}      {out[0]} .. {out[1]}")

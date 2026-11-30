# per-round card-0 wait for the drafts (pushed - a0, ms after t_anchor) from the tl-<i>-<arm>.txt files, and what a
# faster draft would save: E[min(wait, s)] per round for s in 0.5 .. 3 ms. Also the served decode per arm.
import glob, json, statistics as st, sys
def rounds(fn):
    R = []
    for ln in open(fn):
        f = ln.split()
        if not f or f[0] == 'c' or 'a0' not in f: continue
        i = f.index('a0'); a0 = float(f[i + 1]); bar = f.index('|')
        v = [float(x) for x in f[1:bar]]
        if a0 <= 0: continue
        R.append((int(f[0]), v[0], v[1], a0))
    return R
for fn in sorted(glob.glob('tl-*.txt')):
    R = rounds(fn)
    if not R: print(fn, 'no rounds'); continue
    R = R[1:]   # the first round of the file is the warm-up's
    w = sorted(p - a for _, _, p, a in R)
    q = lambda x: round(w[min(len(w) - 1, int(len(w) * x))], 2)
    pos = [x for x in w if x > 0]
    sav = {s: round(sum(min(max(x, 0), s) for x in w) / len(w), 3) for s in (0.5, 1.0, 1.5, 2.0, 3.0)}
    print(f"{fn}: rounds {len(R)}  ready med {st.median(r[1] for r in R):.2f}  a0 med {st.median(r[3] for r in R):.2f}"
          f"  wait p10/50/90 {q(.1)}/{q(.5)}/{q(.9)}  waited {len(pos)/len(w):.3f}  mean wait {sum(pos)/len(w):.3f} ms")
    print("     saving per round if the draft were s ms faster:", sav)
res = [json.loads(l) for l in open('draftwait-results.jsonl')]
by = {}
for r in res:
    t = r.get('timings', r)
    by.setdefault((r.get('arm'), r.get('prompt') or r.get('name')), []).append(t)
print(json.dumps(res[0])[:400])

"""L8 offline check: how often GLM's copy-edit output tokens fall outside a top-N draft vocabulary.

Usage: python l8-coverage.py <tokenizer dir> <texts.jsonl> <prose.jsonl> <results.jsonl> <out.json> [prose chars]
- texts.jsonl: the six live EIC copy-edit responses (content + reasoning; stays on Zeus).
- prose.jsonl: chat-format training data; the assistant turns are a book-prose corpus for frequency ranking.
Rankings: (id) token id order, roughly BPE merge order; (prose) frequency in the prose corpus; (mix) prose plus the
other five EIC responses (leave one out), each normalized to equal mass. Special tokens are always in the subset.
Writes counts and rates only, no text.
"""
import collections, json, sys, time
sys.path.insert(0, r"D:\maya-sycl\maya\tools")
import strata_tokenizer as ST

tok_dir, texts_p, prose_p, res_p, out_p = sys.argv[1:6]
cap = int(sys.argv[6]) if len(sys.argv) > 6 else 12_000_000
tk = ST.Tokenizer.from_dir(tok_dir)
V = 154_880                                   # rows in the output head
special = set()
for name in ("special_tokens", "added_tokens", "specials"):
    s = getattr(tk, name, None)
    if isinstance(s, dict): special |= {int(v) for v in s.values() if isinstance(v, int)}
t0 = time.time()
prose = collections.Counter(); nch = 0
for ln in open(prose_p, encoding="utf-8"):
    if nch >= cap: break
    for m in json.loads(ln).get("messages", []):
        if m.get("role") == "assistant":
            s = m.get("content") or ""; prose.update(tk.encode(s)); nch += len(s)
t_prose = time.time() - t0
texts = [json.loads(l) for l in open(texts_p, encoding="utf-8")]
res = {}
for l in open(res_p, encoding="utf-8"):
    r = json.loads(l); res[r["name"]] = r
ids = {t["name"]: tk.encode(t["reasoning"]) + tk.encode(t["content"]) for t in texts}
cnt = {n: collections.Counter(v) for n, v in ids.items()}

def ranked(counter_parts):
    tot = collections.Counter()
    for c, w in counter_parts:
        z = sum(c.values()) or 1
        for k, v in c.items(): tot[k] += w * v / z
    order = sorted(range(V), key=lambda i: (-tot.get(i, 0.0), i))
    return {i: r for r, i in enumerate(order)}

r_id = {i: i for i in range(V)}
r_prose = ranked([(prose, 1.0)])
Ns = (4096, 8192, 16384, 32768, 65536)
out = {"prose_chars": nch, "prose_tokens": sum(prose.values()), "prose_distinct": len(prose), "prose_s": round(t_prose, 1),
       "special_ids": len(special), "requests": {}}
for n, v in ids.items():
    r_mix = ranked([(prose, 1.0)] + [(cnt[m], 1.0 / (len(cnt) - 1)) for m in cnt if m != n])
    t = (res.get(n) or {}).get("timings") or {}
    row = {"tokens_retok": len(v), "completion_tokens": t.get("predicted_n"),
           "draft_n": t.get("draft_n"), "accepted": t.get("draft_n_accepted"),
           "predicted_ms": t.get("predicted_ms"), "distinct": len(set(v)), "over_head": sum(1 for x in v if x >= V)}
    for lab, R in (("id", r_id), ("prose", r_prose), ("mix", r_mix)):
        row[lab] = {N: sum(1 for x in v if x not in special and R.get(x, V) >= N) for N in Ns}
    out["requests"][n] = row
json.dump(out, open(out_p, "w"), indent=1)
tot = sum(r["tokens_retok"] for r in out["requests"].values())
print(f"prose {nch/1e6:.1f}M chars -> {out['prose_tokens']} tokens ({len(prose)} distinct) in {t_prose:.0f}s; eval {tot} tokens")
for lab in ("id", "prose", "mix"):
    print(lab, {N: f"{100*sum(r[lab][N] for r in out['requests'].values())/tot:.2f}%" for N in Ns})
for n, r in out["requests"].items():
    print(n, r["tokens_retok"], "vs", r["completion_tokens"], "mix misses", r["mix"])

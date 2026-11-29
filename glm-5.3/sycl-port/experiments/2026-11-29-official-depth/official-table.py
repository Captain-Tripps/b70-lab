"""Summarize official-results.jsonl: per depth, prompt read (all runs are cold), drafted and plain decode."""
import json, sys, statistics as st
R = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
print("| Input tokens | Prompt read, tok/s | Drafted decode, tok/s | Plain decode, tok/s | Drafted / plain | Accepted drafts |")
print("|---:|---|---|---|---:|---:|")
for d in sorted({r["depth"] for r in R}):
    rs = [r for r in R if r["depth"] == d]
    assert all((r["timings"].get("cache_n") or 0) == 0 for r in rs), "a prompt-cache hit"
    pin = sorted({r["timings"]["prompt_n"] for r in rs})
    pp = [r["timings"]["prompt_per_second"] for r in rs]
    D = [r["timings"] for r in rs if r["arm"] == "D"]
    P = [r["timings"] for r in rs if r["arm"] == "P"]
    assert all(not (t.get("draft_n") or 0) for t in P), "plain run drafted"
    dv = [t["predicted_per_second"] for t in D]
    pv = [t["predicted_per_second"] for t in P]
    acc = sum(t.get("draft_n_accepted") or 0 for t in D) / max(1, sum(t.get("draft_n") or 0 for t in D))
    f = lambda v: " / ".join(f"{x:.1f}" for x in v)
    print(f"| {'-'.join(map(str, pin))} | {f(pp)} (mean {st.mean(pp):.0f}) | {f(dv)} | {f(pv)} | "
          f"{st.mean(dv) / st.mean(pv):.2f}x | {100 * acc:.1f}% |")
print()
for r in R:
    t = r["timings"]
    print(r["depth"], r["arm"], r["tag"], t["prompt_n"], t["prompt_ms"], t["predicted_n"], t["predicted_ms"],
          t.get("draft_n"), t.get("draft_n_accepted"), r["finish"], r["content_md5"], r["reasoning_md5"])

"""eic-replay.py plus the response text, for offline token analysis. The text file stays on Zeus (book text).

Usage: python eic-replay-text.py <requests.jsonl> <base_url> <arm> <out.jsonl> <texts.jsonl> [names]
"""
import hashlib, json, sys, time, urllib.request

reqs_path, base, arm, out_path, text_path = sys.argv[1:6]
only = set(sys.argv[6].split(",")) if len(sys.argv) > 6 and sys.argv[6] else None
reqs = [json.loads(l) for l in open(reqs_path, encoding="utf-8") if l.strip()]

def post(body, timeout=3600):
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer llama-swap"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

md5 = lambda s: hashlib.md5((s or "").encode("utf-8")).hexdigest()[:10]
warm = {"model": reqs[0]["body"]["model"], "messages": [{"role": "user", "content": "Say ok."}], "temperature": 0,
        "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}}
t0 = time.time(); post(warm, 900); print(f"{arm} warm-up {time.time() - t0:.1f}s", flush=True)
with open(out_path, "a", encoding="utf-8") as out, open(text_path, "a", encoding="utf-8") as tx:
    for r in reqs:
        if only and r["name"] not in only:
            continue
        t0 = time.time(); resp = post(r["body"]); wall = time.time() - t0
        msg = resp["choices"][0]["message"]
        content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
        rec = {"arm": arm, "name": r["name"], "wall_s": round(wall, 2), "usage": resp.get("usage"),
               "timings": resp.get("timings"), "finish": resp["choices"][0].get("finish_reason"),
               "content_md5": md5(content), "reasoning_md5": md5(reasoning),
               "content_len": len(content), "reasoning_len": len(reasoning), "t_end": time.strftime("%H:%M:%S")}
        out.write(json.dumps(rec) + "\n"); out.flush()
        tx.write(json.dumps({"name": r["name"], "content": content, "reasoning": reasoning}) + "\n"); tx.flush()
        t = rec["timings"] or {}
        print(f"{arm} {r['name']}: {t.get('predicted_n')} out, {t.get('predicted_per_token_ms')} ms/tok, "
              f"content {rec['content_md5']} reasoning {rec['reasoning_md5']} drafts {t.get('draft_n_accepted')}/{t.get('draft_n')}",
              flush=True)

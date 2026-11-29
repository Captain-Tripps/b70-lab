"""Replay real EIC copy-edit requests against an OpenAI-compatible GLM server, one at a time, and log timings.

Usage: python eic-replay.py <requests.jsonl> <base_url> <arm tag> <out.jsonl> [names,comma,separated]
Each request line: {"name": ..., "body": {...chat/completions body...}}. Requests run in file order.
Logs per request: wall seconds, usage, the server's timings block, and md5s of the answer and the reasoning.
"""

import hashlib
import json
import sys
import time
import urllib.request

reqs_path, base, arm, out_path = sys.argv[1:5]
only = set(sys.argv[5].split(",")) if len(sys.argv) > 5 and sys.argv[5] else None
reqs = [json.loads(l) for l in open(reqs_path, encoding="utf-8") if l.strip()]


def post(body, timeout=3600):
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer x"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def md5(s):
    return hashlib.md5((s or "").encode("utf-8")).hexdigest()[:10]


# one small warm-up request, not logged as a result (the first request after a load pays one-time costs)
warm = {"model": reqs[0]["body"]["model"], "messages": [{"role": "user", "content": "Say ok."}], "temperature": 0,
        "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}}
t0 = time.time()
post(warm, 600)
print(f"{arm} warm-up {time.time() - t0:.1f}s", flush=True)

with open(out_path, "a", encoding="utf-8") as out:
    for r in reqs:
        if only and r["name"] not in only:
            continue
        t0 = time.time()
        resp = post(r["body"])
        wall = time.time() - t0
        msg = resp["choices"][0]["message"]
        content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
        rec = {"arm": arm, "name": r["name"], "wall_s": round(wall, 2), "usage": resp.get("usage"),
               "timings": resp.get("timings"), "finish": resp["choices"][0].get("finish_reason"),
               "content_md5": md5(content), "reasoning_md5": md5(reasoning),
               "content_len": len(content), "reasoning_len": len(reasoning), "t_end": time.strftime("%H:%M:%S")}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        u = rec["usage"] or {}
        print(f"{arm} {r['name']}: {u.get('prompt_tokens')} in / {u.get('completion_tokens')} out, {wall:.1f}s, "
              f"content {rec['content_md5']} reasoning {rec['reasoning_md5']} | timings {json.dumps(rec['timings'])}",
              flush=True)

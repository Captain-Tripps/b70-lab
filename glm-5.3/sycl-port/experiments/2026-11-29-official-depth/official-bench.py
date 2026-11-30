"""Official GLM-5.3-Flash numbers at 32K / 64K / 128K: prompt read, drafted decode, plain decode.

Through llama-swap on the live config. Each depth runs D P P D (D: DFlash2 drafted, as served; P: plain decode, the
request's own "strata_tune": {"spec": 1}). Every request starts with its own run id, so none can hit the prompt cache:
every prompt read is cold. The input is the same book prose at each depth (public-domain novels from the LoRA
training data, assistant turns in file order), cut to the target length with Maya's tokenizer, under a short
editor-in-chief style instruction. Thinking on (the config's default), temperature 0.2, seed fixed, 1,024 tokens out.

Usage: python official-bench.py <out.jsonl> [depths, e.g. 32768,65536,127000]
Logs timings and output hashes only, no text.
"""
import hashlib, json, sys, time, urllib.request
sys.path.insert(0, "D:/maya-sycl/maya/tools")
import strata_tokenizer as ST

out_path = sys.argv[1]
depths = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "32768,65536,127000").split(",")]
base = "http://100.89.126.50:8080/v1"
model = "glm-5.3-flash-maya-sycl"
tk = ST.Tokenizer.from_dir("D:/maya-sycl/glm-m/pack/tokenizer")

ids = []
for ln in open("D:/AI/Training/zeus-lora/data_clean/train.jsonl", encoding="utf-8"):
    for m in json.loads(ln).get("messages", []):
        if m.get("role") == "assistant":
            ids += tk.encode((m.get("content") or "") + "\n\n")
    if len(ids) > max(depths) + 4096:
        break

SYSTEM = ("You are the editor in chief of a small press. You read finished manuscripts closely and judge them for "
          "continuity, consistency and plain sense.")
ASK = ("List the five most serious continuity, consistency or factual problems in the manuscript above. For each, quote "
       "the passage and give a one-sentence fix.")
over = len(tk.encode(SYSTEM)) + len(tk.encode(ASK)) + 40   # the template, the run line and the tags


def body(depth, tag, plain):
    text = tk.decode(ids[: depth - over])
    b = {"model": model, "temperature": 0.2, "seed": 1234, "max_tokens": 1024,
         "messages": [{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Run {tag}.\n\n<manuscript>\n{text}\n</manuscript>\n\n{ASK}"}]}
    if plain:
        b["strata_tune"] = {"spec": 1}
    return b


def post(b, timeout=3600):
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(b).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer llama-swap"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


md5 = lambda s: hashlib.md5((s or "").encode("utf-8")).hexdigest()[:10]
stamp = time.strftime("%H%M%S")
n = 0
with open(out_path, "a", encoding="utf-8") as out:
    for depth in depths:
        for arm in ("D", "P", "P", "D"):
            n += 1
            tag = f"{stamp}-{n:02d}"
            t0 = time.time()
            resp = post(body(depth, tag, arm == "P"))
            wall = time.time() - t0
            msg = resp["choices"][0]["message"]
            t = resp.get("timings") or {}
            rec = {"depth": depth, "arm": arm, "tag": tag, "wall_s": round(wall, 2), "usage": resp.get("usage"),
                   "timings": t, "finish": resp["choices"][0].get("finish_reason"),
                   "content_md5": md5(msg.get("content")), "reasoning_md5": md5(msg.get("reasoning_content")),
                   "t_end": time.strftime("%H:%M:%S")}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{depth} {arm} {tag}: prompt {t.get('prompt_n')} (cache {t.get('cache_n')}) "
                  f"{t.get('prompt_per_second')} tok/s | decode {t.get('predicted_n')} at "
                  f"{t.get('predicted_per_second')} tok/s | drafts {t.get('draft_n_accepted')}/{t.get('draft_n')} | "
                  f"{wall:.1f}s {rec['finish']}", flush=True)

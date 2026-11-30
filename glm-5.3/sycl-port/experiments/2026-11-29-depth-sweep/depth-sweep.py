"""Item 1: decode speed against context depth under the live DFlash2 config, one request (EIC copy-edit edit_04) with
the same edit target and padding of 0..123k tokens of GLM source ahead of it (Codex's q6-long padding). Two server
starts, depths ascending then descending. Records timings, output hashes and the engine's DFlash2 round profile."""
import json, runpy, sys
from pathlib import Path

root = Path(__file__).resolve().parent
harness = runpy.run_path(str(root / "glm-iq3xxs-prefill-ab.py"))
lab, compare, complete = (harness[k] for k in ("lab", "compare", "complete"))
config_path = lab["CONFIG"]
config = config_path.read_bytes()
live = json.loads(config.decode("utf-8-sig"))
exe = Path(live["exe"])
model = lab["MODEL"]
if [(r["model"], r["state"]) for r in lab["running"]()] != [(model, "ready")]:
    raise RuntimeError("Expected only the ready GLM entry")
if lab["health"](lab["SIDECAR"]):
    raise RuntimeError("Sidecar port is in use")
saved = [json.loads(l) for l in harness["fixture"].read_text(encoding="utf-8").splitlines() if l.strip()]
bodies = {r["name"]: r["body"] for r in saved}
ref = (root.parent / "codex-glm-q6-soa-20261128" / "long-prompt.txt").read_text(encoding="utf-8")
ref = ref.split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
sys.path.insert(0, str(config_path.parent.parent / "maya" / "tools"))
from strata_tokenizer import Tokenizer
tok = Tokenizer.from_dir(Path(live["tokenizer"]))
ids = tok.encode(ref)
DEPTHS = [0, 16000, 32000, 64000, 96000, 123000]
def case(n):
    body = dict(bodies["edit_04"], max_tokens=768)
    if n == 0:
        return body
    system, user = body["messages"]
    pad = tok.decode(ids[:n])
    body["messages"] = [system, dict(user, content=(
        "The following reference material is padding for a long-context test. Edit only the target after it.\n"
        f"<benchmark_reference>\n{pad}\n</benchmark_reference>\n\n{user['content']}"))]
    return body
cases = {n: (f"depth-{n // 1000}k", case(n)) for n in DEPTHS}
warmup = dict(bodies["edit_16"], max_tokens=32)
with (root / "depth-results.jsonl").open("x", encoding="utf-8") as results:
    try:
        try:
            lab["request"](f"{lab['PROXY']}/api/models/unload/{model}", method="POST", timeout=60)
        except (OSError, ValueError) as e:
            print("unload reply:", type(e).__name__, flush=True)
        print("Unloaded GLM for the depth sweep", flush=True)
        compare("depth-up", exe, [cases[n] for n in DEPTHS], warmup, results)
        compare("depth-down", exe, [cases[n] for n in reversed(DEPTHS)], warmup, results)
    finally:
        if config_path.read_bytes() != config:
            print("Live config changed during benchmark", file=sys.stderr, flush=True)
        lab["restore"]()

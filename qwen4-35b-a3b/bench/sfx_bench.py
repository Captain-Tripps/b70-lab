"""sfx_bench.py <base_url> <src_file> [api_key_file] - agentic decode bench over an OpenAI-compatible server (streaming).
Tasks: short / edit (whole-file copy) / editjson (edit-tool call) / explain; 2 reps, greedy, thinking off.
Decode tok/s = completion tokens after the first / time from first to last token. Prints a short content hash.
Env: SFX_TEMP (default 0), SFX_REPS (2), SFX_TASKS (comma list, default all), SFX_MODEL (model field, default 'x'),
SFX_EXTRA (JSON merged into the request body, e.g. '{"strata_tune": {"suffix_draft": 0}}')."""
import hashlib, json, sys, time, urllib.request

base, srcf = sys.argv[1], sys.argv[2]
key = open(sys.argv[3]).read().strip() if len(sys.argv) > 3 else None
src = open(srcf, encoding='utf-8').read()
tasks = {
    'short': 'Write a short paragraph about why the sky is blue.',
    'edit': f'Here is a C++ source file:\n\n{src}\n\nRename the function top_k_mask_density to top_k_mask_block_density everywhere. Output the complete updated file and nothing else.',
    'editjson': f'Here is a C++ source file:\n\n{src}\n\nYou are calling an edit tool. In top_k_mask_sycl, make the kernel skip picks whose score is NaN as well as -inf, and add a comment saying why. Reply with only a JSON object {{"oldString": ..., "newString": ...}} where oldString is the exact current text of the whole for-loop over picks and newString is its replacement.',
    'explain': f'Here is a C++ source file:\n\n{src}\n\nExplain in plain English what this file does, in about 200 words.',
}


import os
TEMP = float(os.environ.get('SFX_TEMP', '0'))
EXTRA = json.loads(os.environ.get('SFX_EXTRA', '{}'))      # extra body fields, e.g. {"strata_tune": {"suffix_draft": 0}}
MODEL = os.environ.get('SFX_MODEL', 'x')
ONLY = [t for t in os.environ.get('SFX_TASKS', '').split(',') if t]
REPS = int(os.environ.get('SFX_REPS', '2'))


def run(prompt):
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': 2600, 'temperature': TEMP,
            'stream': True, 'stream_options': {'include_usage': True}, 'chat_template_kwargs': {'enable_thinking': False}}
    body.update(EXTRA)
    r = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(), method='POST')
    r.add_header('Content-Type', 'application/json')
    if key:
        r.add_header('Authorization', 'Bearer ' + key)
    t0 = time.time(); t1 = None; tlast = None; chunks = 0; text = []; usage = None
    with urllib.request.urlopen(r, timeout=1800) as f:
        for raw in f:
            ln = raw.decode('utf-8', 'replace').strip()
            if not ln.startswith('data:'):
                continue
            d = ln[5:].strip()
            if d == '[DONE]':
                break
            j = json.loads(d)
            if j.get('usage'):
                usage = j['usage']
            for ch in j.get('choices') or []:
                c = (ch.get('delta') or {}).get('content') or ''
                if c:
                    now = time.time()
                    if t1 is None:
                        t1 = now
                    tlast = now
                    chunks += 1
                    text.append(c)
    n = (usage or {}).get('completion_tokens') or chunks
    dec = (n - 1) / (tlast - t1) if t1 and tlast and tlast > t1 else 0.0
    s = ''.join(text)
    return n, dec, (t1 - t0) if t1 else 0.0, hashlib.md5(s.encode()).hexdigest()[:10]


for rep in range(1, REPS + 1):
    for k, p in tasks.items():
        if ONLY and k not in ONLY:
            continue
        n, dec, ttft, h = run(p)
        print(f'{k:8s} rep{rep}: {n:5d} tok  decode {dec:6.1f} tok/s  first token {ttft:5.1f} s  md5 {h}', flush=True)

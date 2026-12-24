"""glmdet.py: GLM, same input read twice per setting: are the logits of the last 64 positions the same bytes, and how good are they?"""
import hashlib, json, os, pathlib, re, subprocess, sys, time, numpy as np
IN, OUT, CONFIG, LIVE, NEW, PACK_CWD = sys.argv[1:7]   # token files, scratch, the server's engine config, the two run scripts, the engine's folder
O = pathlib.Path(OUT); O.mkdir(exist_ok=True); K = 64
c = json.load(open(CONFIG))
ARM = dict(live1536=(LIVE, 1536, {}), rows1536=(NEW, 1536, dict(STRATA_GLM_ROWS_ANY='1')), rows2048=(NEW, 2048, dict(STRATA_GLM_ROWS_ANY='1')))
def one(case, arm, r):
    exe, pf, env = ARM[arm]; t = O / f'{case}-{arm}-{r}'; b = f'{t}.bin'
    e = dict(os.environ); e.update(c['env']); e.update(env); e.update(STRATA_GLM_NO_SPEC='1', STRATA_GLM_KL_DUMP=f'{b},{K}')
    if os.path.exists(b): os.remove(b)
    a = [exe, '--glm-pack', c['args'][c['args'].index('--glm-pack') + 1], '--tokens-file', f'{IN}/{case}.txt', '--max-new', '1', '--max-context', '131072', '--greedy', '--expert-cache', 'auto', '--layer-split', '13,24,35', '--prefill', str(pf)]
    t0 = time.time(); rc = subprocess.run(a, stdout=open(f'{t}.out', 'w'), stderr=open(f'{t}.err', 'w'), cwd=PACK_CWD, env=e, timeout=400).returncode
    ms = re.findall(r'glm prefill: \d+ tokens in ([\d.]+) ms', open(f'{t}.err', errors='ignore').read())
    if rc or not os.path.exists(b): print(case, arm, r, 'FAILED', rc, open(f'{t}.err', errors='ignore').read()[-300:], flush=True); return None
    x = np.fromfile(b, np.float32).reshape(K, -1); ids = np.array([int(v) for v in re.findall(r'\d+', open(f'{IN}/{case}.txt').read())])[-K:]
    y = x[:-1].astype(np.float64); y -= y.max(1, keepdims=True); y -= np.log(np.exp(y).sum(1, keepdims=True)); loss = -y[np.arange(K - 1), ids[1:]].mean()
    print(case, arm, r, f"{hashlib.md5(open(b, 'rb').read()).hexdigest()[:10]} loss {loss:.4f} read {'+'.join(ms)} ms, {time.time() - t0:.0f} s in all", flush=True); return x
for case in ('long32k', 'long115k'):
    X = {}
    for r, order in enumerate((list(ARM), list(ARM)[::-1])):
        for arm in order: X[arm, r] = one(case, arm, r)
    ref = X['live1536', 0]
    for arm in ARM:
        a, b = X[arm, 0], X[arm, 1]
        if a is None or b is None or ref is None: continue
        print(case, arm, f'run to run: same {np.array_equal(a, b)}, biggest difference {np.abs(a - b).max():.3f}; same top pick as live {int((a.argmax(1) == ref.argmax(1)).sum())} and {int((b.argmax(1) == ref.argmax(1)).sum())} of {K}', flush=True)

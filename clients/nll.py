#!/usr/bin/env python3
"""nll.py HOST MODEL_ID FIXTURE OUT.json -- per-token scores of a fixture through the app (score_continuation),
written to OUT.json as {case: [[token, logprob], ...]}, each case's mean NLL printed as it comes and the set's
SCORE line last. HOST is mbp, studio, another machine's name or an address (jw.py's hosts); FIXTURE is a folder
holding a manifest.tsv, or the name of one under engine/gguf-tools/quality-testing/data. NLL_BODY, a JSON object,
is merged into every request: a set's own fields, a null dropping one (Muse Spark's set: reasoning_effort high
and no thinking field, as its README says)."""
import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import jw

if len(sys.argv) != 5:
    print(__doc__)
    sys.exit(2)
host, mid, fixture, out = jw.host_of(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
root = fixture if os.path.isdir(fixture) else os.path.join(jw.DS4, "gguf-tools/quality-testing/data", fixture)
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(root, "manifest.tsv")) if l.strip() and not l.startswith("#")]


def first_logprob_list(x):
    if isinstance(x, list) and x and all(isinstance(e, dict) and "logprob" in e for e in x): return x
    for v in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else []):
        r = first_logprob_list(v)
        if r: return r
    return None


res = {}
for r in rows:
    cid, pf, cf = r[0], jw.fixture_path(r[1]), jw.fixture_path(r[2])
    t0 = time.time()
    body = {"model": mid, "messages": [{"role": "user", "content": open(pf).read()}],
            "thinking": False, "score_continuation": open(cf).read()}
    for k, v in json.loads(os.environ.get("NLL_BODY", "{}")).items():
        if v is None: body.pop(k, None)
        else: body[k] = v
    s, d = jw.call(host, "/v1/chat/completions", body, timeout=1800)
    t = first_logprob_list(d) if isinstance(d, dict) else None
    if not t: print(f"{cid}: HTTP {s} no per-token scores {str(d)[:200]}", flush=True); continue
    res[cid] = [[e.get("token"), e["logprob"]] for e in t]
    print(f"{cid}: {len(t)} tokens, mean nll {-sum(e['logprob'] for e in t)/len(t):.5f} ({time.time()-t0:.1f}s)", flush=True)
json.dump(res, open(out, "w"))
n = sum(len(v) for v in res.values()); print(f"SCORE {fixture}: {-sum(lp for v in res.values() for _, lp in v)/max(n,1):.5f} nats/token over {n} tokens, {len(res)} cases")

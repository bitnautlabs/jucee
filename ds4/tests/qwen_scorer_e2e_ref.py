#!/usr/bin/env python3
import argparse
import json
import sys

import qwen_numerical_ref as num
import qwen_scorer_select_ref as sel


def run(prompt, draft_ids, offsets, messages, lookahead,
        pool, chunk, keep, delimiter):
    tensors = num.load_tensors
    return _run_impl(tensors, prompt, draft_ids, offsets, messages,
                     lookahead, pool, chunk, keep, delimiter)


def _run_impl(tensors, prompt, draft_ids, offsets, messages,
              lookahead, pool, chunk, keep, delimiter):
    import numpy as np
    tc = None
    return _impl(tensors, tc, prompt, draft_ids, offsets, messages,
                 lookahead, pool, chunk, keep, delimiter)


def _impl(tensors, tc, prompt, draft_ids, offsets, messages,
          lookahead, pool, chunk, keep, delimiter):
    import numpy as np
    S = len(draft_ids)
    out1 = num.run_forward(tensors, tc, draft_ids)
    logits1 = out1["top_logits"]
    fh = np.array(out1["final_hidden"]).reshape(S, -1)
    token_embd = tensors["token_embd.weight"][1]
    logits_last = fh[-1] @ token_embd
    tok1 = int(np.argmax(logits_last))

    ids2 = draft_ids + [tok1]
    out2 = num.run_forward(tensors, tc, ids2)
    layer_scores = out2["layer_scores"]
    T = len(ids2)
    step_imp = np.zeros(S, dtype=np.float32)
    for ls in layer_scores:
        v = np.array(ls).reshape(-1)
        step_imp = np.maximum(step_imp, v[:S])
    imps = [step_imp]
    cur = tok1
    for _ in range(1, lookahead):
        outn = num.run_forward(tensors, tc, ids2)
        ls2 = outn["layer_scores"]
        v2 = np.zeros(S, dtype=np.float32)
        for ls in ls2:
            vv = np.array(ls).reshape(-1)
            v2 = np.maximum(v2, vv[:S])
        imps.append(v2)
        fhn = np.array(outn["final_hidden"]).reshape(-1, -1)[-1]
        cur = int(np.argmax(fhn @ token_embd))
        ids2 = ids2 + [cur]
    imp = np.mean(np.stack(imps), axis=0)

    r = sel.run(prompt, messages, imps, offsets, pool=pool, chunk=chunk,
                keep=keep, delimiter=delimiter)
    r["lookahead"] = tok1
    r["imp"] = imp.tolist()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("fixture")
    ap.add_argument("--config", default="gguf-tools/data/qwen35-08b/config.json")
    args = ap.parse_args()

    fx = json.load(open(args.fixture, encoding="utf-8"))
    tensors = num.load_tensors(args.gguf)
    tc = num.load_config(args.config)
    r = _impl(tensors, tc, fx["prompt"], fx["draft_ids"], fx["offsets"],
              fx["messages"], fx.get("lookahead", 1), fx.get("pool", 13),
              fx.get("chunk", 32), fx.get("keep", 0.25),
              fx.get("delimiter", "[...]"))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()

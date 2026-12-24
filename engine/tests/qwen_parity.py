import json, sys, math

def load(p):
    with open(p) as f:
        return json.load(f)

def main():
    py = load(sys.argv[1] if len(sys.argv) > 1 else "/tmp/py_ref.json")
    cu = load(sys.argv[2] if len(sys.argv) > 2 else "/tmp/c_ref.json")

    tol_strict = 1e-3
    tol_state = 5e-3
    fails = []
    n_checked = 0
    max_rel = 0.0

    def cmp(name, a, b, tol):
        nonlocal n_checked, max_rel
        if len(a) != len(b):
            fails.append(f"{name}: length {len(a)} != {len(b)}")
            return
        worst = 0.0
        for i, (x, y) in enumerate(zip(a, b)):
            d = abs(x - y)
            scale = max(1.0, abs(x), abs(y))
            rel = d / scale
            if rel > max_rel:
                max_rel = rel
            if rel > tol:
                if len(fails) < 12:
                    fails.append(f"{name}[{i}]: {x} vs {y} rel={rel:.3g}")
                return
        n_checked += 1

    if len(py.get("gdn_states", [])) != len(cu.get("gdn_states", [])):
        fails.append(f"gdn_states layer count {len(py.get('gdn_states',[]))} != {len(cu.get('gdn_states',[]))}")
    else:
        for L in range(len(py["gdn_states"])):
            cmp(f"gdn_states[L={L}]", py["gdn_states"][L], cu["gdn_states"][L], tol_state)

    if py.get("layer_scores", []) != cu.get("layer_scores", []):
        if len(py.get("layer_scores", [])) != len(cu.get("layer_scores", [])):
            fails.append("layer_scores layer count differs")
        else:
            for L in range(len(py["layer_scores"])):
                cmp(f"layer_scores[L={L}]", py["layer_scores"][L], cu["layer_scores"][L], tol_strict)

    cmp("final_hidden", py["final_hidden"], cu["final_hidden"], tol_strict)

    pt = py.get("top_logits", [])
    ct = cu.get("top_logits", [])
    if len(pt) != len(ct):
        fails.append(f"top_logits token count {len(pt)} != {len(ct)}")
    else:
        for t in range(len(pt)):
            if pt[t]["indices"] != ct[t]["indices"]:
                pi, ci = pt[t]["indices"], ct[t]["indices"]
                pv, cv = pt[t]["values"], ct[t]["values"]
                swapped = False
                for i in range(len(pi)):
                    if pi[i] != ci[i]:
                        if abs(pv[i] - cv[i]) > tol_strict * max(1.0, abs(pv[i]), abs(cv[i])):
                            swapped = True
                if swapped:
                    fails.append(f"top_logits[t={t}].indices differ beyond boundary noise")
            cmp(f"top_logits[t={t}].values", pt[t]["values"], ct[t]["values"], tol_strict)

    print(f"max_rel={max_rel:.3g} n_checked={n_checked}")
    if fails:
        print(f"PARITY FAIL ({len(fails)} failures)")
        for f in fails[:12]:
            print("  " + f)
        sys.exit(1)
    print(f"PARITY PASS (strict {tol_strict}, state {tol_state})")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import importlib.util, os, sys
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gate", os.path.join(here, "long-path-gate.py"))
gate = importlib.util.module_from_spec(spec); spec.loader.exec_module(gate)
TSV = os.path.join(here, "..", "supervisor", "defaults.tsv")
OFF = {"spec_prefill": ["specPrefill"], "batched_session": ["batchedSession"], "warm_weights": ["warmWeights"],
       "ssd_streaming, ssd_streaming_cache_experts, ssd_streaming_full_layers": ["ssdStreaming"],
       "extra_args, extra_env": ["extraArgs", "extraEnv"], "mtp_draft": ["mtpDraft"], "prefill_chunk": ["prefillChunk"],
       "threads": ["threads"]}
SWITCH = {"glm5-next": "dflash", "glm-dsa": "dflash", "deepseek4": "dspark", "deepseek41": "dflash",
          "qwen4exp": "mtp", "muse-spark": "dflash", "hy_v4_flash": "dflash", "ergo": "dspark",
          "mistral5": "mtp"}
off, drafts = [], {}
for l in open(TSV):
    if l.startswith("#") or not l.strip(): continue
    c = l.rstrip("\n").split("\t")
    if c[0] == "model" and c[1] in OFF and c[5] in ("absent", "absent or false", "empty"): off += OFF[c[1]]
    if c[0] == "drafter" and len(c) >= 4 and c[2] in ("alone", "pipeline"): drafts.setdefault(c[1], c[3] == "yes")
VISION = ("deepseek4", "deepseek41", "glm5-next", "qwen4exp", "hy_v4_flash")
ctx_set = any(l.split("\t")[:2] == ["model", "ctx"] and l.split("\t")[5:6] == ["set"] for l in open(TSV))
vision_set = any(l.split("\t")[:2] == ["model", "vision"] for l in open(TSV))
bad = 0
for h in sys.argv[1:]:
    s, d = gate.call(h, "/models")
    rows = (d or {}).get("models", []) if isinstance(d, dict) else []
    for m in rows:
        arch = (m.get("gguf") or {}).get("arch") or ""
        if not m.get("model") or m.get("onDisk") is False: continue
        if ctx_set and not (isinstance(m.get("ctx"), int) and m["ctx"] > 0):
            bad += 1; print(f"{h}: {m['id']}: no context set; shipped, every entry holds one (supervisor/defaults.tsv)")
        if vision_set and arch in VISION and not m.get("vision"):
            bad += 1; print(f"{h}: {m['id']} ({arch}) ships with its vision encoder, and its entry has none (supervisor/defaults.tsv)")
        for k in off:
            v = m.get(k)
            if v not in (None, False, "", 0):
                bad += 1; print(f"{h}: {m['id']}: {k} is {v!r}; shipped, it is off or empty (supervisor/defaults.tsv)")
        if drafts.get(arch):
            sw = SWITCH.get(arch)
            if not (m.get(sw) is True and (arch in ("qwen4exp", "mistral5") or m.get("mtpModel"))):
                bad += 1; print(f"{h}: {m['id']} ({arch}) drafts as shipped, but its entry has {sw}={m.get(sw)} "
                                f"mtpModel={m.get('mtpModel') or '(none)'} (supervisor/defaults.tsv)")
print(f"defaults check: {bad} disagree" if bad else "defaults check: every entry as shipped")
sys.exit(1 if bad else 0)

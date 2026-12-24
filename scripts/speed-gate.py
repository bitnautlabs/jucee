#!/usr/bin/env python3
"""speed-gate.py -- a landing is not slower than the landings before it.

A model's decode once fell about 4% over a day of landings, and nothing that
ran on them looked at the speed: the long-path gate scores the text, the
golden set compares it. This runs after the long-path gate, on the leading
machine alone, for every model its file holds:

  the speculative prefill off and no engine variables but a trace's --env
  (the app's own defaults otherwise), one short request to warm the engine, then a fixed
  decode (48 texts of 750-1,000 tokens, the same every landing, 128 tokens out:
  the engine's own `decode.tps` in the request's record, asked for with
  `X-Jucee-Timings: 1`, decodeTexts) and three
  rounds of a fixed prefill (the long-path gate's ~12K-token prompt with a
  fresh first line, one token out: the record's `prefill.tps`, with
  `prompt.raw` and `prompt.evaluated`). The decode figure is the mean of the 48 texts, the
  prefill's the median; the decode figure is judged from its second reading. Many texts, because a speculative decode's rate is how
  many drafts the text keeps: a change that alters output moves each text's
  rate by about 8.5% either way, and a rerun gives the same answer, so the
  mean has to be of enough texts that such a change does not reach the bar. Three texts
  read GLM-5.3 Flash 5.5% and V4 Flash 7% slower after a change that 28 texts
  read 1.3% and 2.9% faster (the Studio, 2026-11-08). Then a long prompt, because a coding agent's work runs at long
  context and a gate that reads only short prompts cannot see what happens
  there: about 116K tokens of bench/corpus.txt, its length set from a
  40,000-character sample's token count, under a fresh first line, and three
  questions asked of that text, 128 tokens out, the first read for the
  prompt's prefill (prefillLong) and all three for their mean decode
  (decodeLong). A model whose entry
  holds under 131,072 tokens of context has no long figures. A long figure is
  judged once it has three earlier readings, since one reading says nothing
  about how far minutes of sustained load move the next.

  check [MODEL...]   each figure against the best level the model has held,
      the highest mean of five readings in a row in its baseline, the readings
      that passed since its last `record`, so a slow slide cannot drag the bar
      down with it: it fails when it is under that level by more than two
      standard errors of the difference, the readings' noise (from one reading
      to the next, so a step in level is not counted as noise; at least 1.5%
      of the mean, the spread main's own readings showed, and 3.5% for the long
      decode, whose readings moved 3.7% and 7.7% with where the model fell in
      its job, the machine's heat) times sqrt(1 + 1/n),
      n the five readings or the baseline if shorter; the failure is
      appended to the flag file and the gate exits 1, and the line says when
      the reading before it was already under, so that this landing did not
      open the gap. There are no open gaps: a figure under its line fails
      every landing, whoever caused it, and nothing an agent types passes it.
      It is fixed before anything else lands, or a person records the new
      level; the failure is how the next agent knows. When explained readings
      joined the mean, six of them pulled GLM-5.3 Flash's down until a decode
      5% under its old level passed with no explanation (the Studio,
      2026-11-08). A record kept
      before the history starts its history with its previous landing's
      figures; a model with no reading at all is recorded and the line says
      so. A landing's figures join the history and the baseline and become
      the previous ones only when every model of the run passed, so a build
      that never lands cannot raise a bar. A store that exists and will not
      read refuses the run: with no readings every figure would pass and the
      save would erase them.
      A drafted model's line also gives the decode prompts' mean target step
      (the engine's decoding seconds over its drafts line's steps) and each
      one's drafts kept, beside the previous landing's. Both a slower step and
      fewer drafts kept are a slower decode and count as a loss; the two
      figures only say where to look. A model that passed on the same
      machine, with no file changed since that reaches its family, is not
      measured again (engine/docs/TESTING.md, "A gate model that passed before").
  record MODEL...    accept the figures as the model's new level: store them in
      the history and as the previous ones, the anchor too when the model has
      none, and start the baseline over from them. A model's first reading
      needs nothing more; for a model that has readings, only a person at a
      terminal typing the model's id (or consuming a single-use approval they
      created earlier with `approve`) starts its baseline over.
  approve MODEL...   interactive terminal only: record a single-use, time-bounded
      operator approval in ~/.jucee/speed-gate-approvals.json (--ttl HOURS,
      default 12; --branch NAME, default current branch) so a subsequent queued
      `record` can reset that model's baseline once and consume the approval.

  The previous landing's figures and the anchor's (the model's first, never
  replaced) stay in the file and in the line, for the record; neither
  decides. A fixed 3% under either did, and noise failed it: one model's
  readings over three days spread further than that under its anchor, and a
  round that changed nothing the model runs failed.

  --leader HOST (default 127.0.0.1), --file FILE (default
  ~/.jucee/speed-gate.json), --flag FILE (default ~/.jucee/LONG-GATE-FAILED),
  --explained WHY: accepted and ignored; it passes nothing. A model named
      MODEL:stream is
  launched with SSD streaming. A model too large for the leading machine
  alone is not measured here: streamed alone it decodes too slowly to read,
  and it runs as a pipeline.

  --env VAR=VALUE (repeatable; `check` alone): the assignment is each
  launch's extraEnv for this run, in place of none, and goes with the gate's
  own settings when the run ends, so a batch's gate failure is traced by
  switching one change off without an install. Such a run is a trace, not a
  gate result: its first line names the assignments, it measures a model that
  passed before, its figures are judged and printed, and it writes no reading,
  no pass and no failure flag (the writers refuse inside a trace).

A run measured soon after sustained load reads the machine slow (about 15%
for some 20 minutes at thermal level 0), so it waits for the machine to have
been quiet: --settle SECONDS (default 120) after the last stop, and again
between models after a long prompt, whose minutes of load would read on the next.
Every launch goes through the supervisor's own API, as the console's does. The
speculative prefill and extraEnv the gate clears for its runs go back to what
each model had when it was measured, whatever ended the run.
"""
import json, math, os, re, signal, statistics, sys, threading, time, urllib.error, urllib.request
import gate_reach

SPREAD_FLOOR = 0.015
LONG_DECODE_FLOOR = 0.035
FIGURES = (("decodeTexts", "{:.1f}", 1, SPREAD_FLOOR), ("prefill", "{:.0f}", 1, SPREAD_FLOOR),
           ("decodeLong", "{:.1f}", 3, LONG_DECODE_FLOOR), ("prefillLong", "{:.0f}", 3, SPREAD_FLOOR))
JUDGED_FROM = 1
STANDARD_ERRORS = 2.0
MEDIAN_STEP_TO_SD = 1.4826 / math.sqrt(2)
LEVEL_READINGS = 5
PINNED_ENV = {"muse": "DS4_MUSE_CURRENT_DATE=2026-11-24"}
TRACE = []
ENV_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=\S*")
APPROVALS_DEFAULT = "~/.jucee/speed-gate-approvals.json"
APPROVAL_DEFAULT_TTL_HOURS = 12.0
APPROVAL_MAX_TTL_HOURS = 48.0
CONFIRM_CHECK = None
FALLBACK_POLICY = {"allow": True, "require_long": False}
LONG_CLOCK_FIRST_DELAY_SECONDS = 0.25
LONG_CLOCK_POLL_SECONDS = 2.0


def pinned_env(mid):
    return " ".join(v for k, v in PINNED_ENV.items() if k in mid)


def jucee_port():
    try:
        return int(os.environ.get("JUCEE_PORT") or open(os.path.expanduser("~/.jucee/port")).read().strip())
    except (OSError, ValueError):
        return 8000 if any(os.path.exists(os.path.expanduser(f"~/{d}/models.ini")) for d in (".jucee", ".ds4")) else 47291


_API_KEY = []


def jucee_api_key():
    if not _API_KEY:
        key = os.environ.get("JUCEE_API_KEY", "").strip()
        if not key:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{jucee_port()}/cluster/apikey", timeout=5) as r:
                    key = json.loads(r.read().decode()).get("apiKey") or ""
            except (OSError, ValueError):
                key = ""
        _API_KEY.append(key)
    return _API_KEY[0]


HERE = os.path.dirname(os.path.abspath(__file__))
LONG_PROMPT = os.path.join(HERE, "..", "tests", "long_path_gate_prompt.txt")
CORPUS = os.path.join(HERE, "..", "bench", "corpus.txt")
LONG_TOKENS = 116000
LONG_CONTEXT = 131072
LONG_SAMPLE_CHARS = 40000
CODE_TEXTS = 12
PROSE_TEXTS = 36
LONG_ASKS = ("Summarize the passage above.", "List the main events in the passage above.",
             "Continue the passage above from where it stops.")
SERVING = ("ready", "running", "serving", "up")
PUT_BACK_TRIES = 3
SETTINGS = ["model", "ctx", "vision", "specPrefill", "specPrefillModel", "specPrefillDraftCtx",
            "specPrefillMinBytes", "mtp", "mtpModel", "mtpDraft", "dspark", "dflash", "prefillChunk",
            "batchedSession", "threads", "warmWeights", "ssdStreaming", "ssdStreamingCacheExperts",
            "ssdStreamingFullLayers", "extraArgs", "tpKdaSplit", "tpDenseSplit", "tpVocabSplit",
            "tpAttnSplit", "tpSharedSplit", "tpDeltaSplit", "tpRowSplit", "tpReducedMerge", "extraEnv",
            "temperature", "top_p", "top_k", "min_p", "maxTokens", "ngramTables", "ttl",
            "role", "layers", "coordinator", "listen", "transport", "tensorParallel"]


def call(host, path, body=None, method=None, timeout=60, headers=None):
    data = json.dumps(body, separators=(",", ":")).encode() if body is not None else None
    req = urllib.request.Request(f"http://{host}:{jucee_port()}{path}", data=data,
                                 method=method or ("POST" if data else "GET"))
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items(): req.add_header(k, v)
    if jucee_api_key():
        req.add_header("Authorization", f"Bearer {jucee_api_key()}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode())
        except Exception: return e.code, None
    except Exception as e:
        return 0, str(e)


def state(host):
    s, d = call(host, "/instance")
    return d.get("state") if isinstance(d, dict) else f"?{s}"


def wait(host, wanted, limit):
    t0, starting = time.time(), False
    while time.time() - t0 < limit:
        st = state(host)
        if st in wanted or st == "failed": return st
        if st == "off" and starting: return st
        starting = starting or st == "starting"
        time.sleep(3)
    return state(host)


def settings(host, mid):
    s, d = call(host, "/models")
    e = next((m for m in (d or {}).get("models", []) if m.get("id") == mid), None) if isinstance(d, dict) else None
    if not e: raise SystemExit(f"{host}: no model {mid}")
    body = {k: e[k] for k in SETTINGS if e.get(k) is not None}
    body.update({"id": mid, "specPrefill": False, "extraEnv": " ".join(filter(None, [pinned_env(mid), *TRACE]))})
    if call(host, "/models", body)[0] != 200: raise SystemExit(f"{host}: saving {mid}'s settings failed")
    return e


def entry_of(host, mid):
    s, d = call(host, "/models")
    return next((m for m in (d or {}).get("models", []) if m.get("id") == mid), None) if isinstance(d, dict) else None


def entry_state(host, mid):
    e = entry_of(host, mid)
    return (e.get("specPrefill") is True, e.get("extraEnv") or "") if e else None


def put_back(host, mid, was):
    if was is None: return True
    for attempt in range(PUT_BACK_TRIES):
        if attempt: time.sleep(5)
        e = entry_of(host, mid)
        if e is None: continue
        body = {k: e[k] for k in SETTINGS if e.get(k) is not None}
        body.update({"id": mid, "specPrefill": was[0], "extraEnv": was[1]})
        if call(host, "/models", body)[0] == 200 and entry_state(host, mid) == was: return True
    return False


def loaded_model(host):
    s, d = call(host, "/instance")
    return d.get("modelId") if isinstance(d, dict) and d.get("state") not in ("off", "failed", None) else None


def stop_own(host, mid):
    if loaded_model(host) == mid:
        call(host, "/instance", {"by": "speed-gate"}, "DELETE")
        wait(host, ("off",), 300)


def raw_log_lines(host):
    s, d = call(host, "/logs")
    if s != 200 or not isinstance(d, dict):
        return []
    text = d.get("text", "") if isinstance(d.get("text"), str) else ""
    return text.splitlines() if text else []


def log_lines(host, pattern):
    s, d = call(host, "/logs")
    if not isinstance(d, dict):
        return []
    text = d.get("text", "") if isinstance(d.get("text"), str) else ""
    return [l for l in text.split("\n") if re.search(pattern, l)]


def chat(host, mid, prompt, out, prompt_cache=False):
    body = {"model": mid, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": out, "temperature": 0, "stream": False}
    if not prompt_cache:
        body["prompt_cache"] = False
    s, d = call(host, "/v1/chat/completions", body, timeout=1800, headers={"X-Jucee-Timings": "1"})
    record = d.get("timings") if isinstance(d, dict) else None
    return s, record if isinstance(record, dict) else {}


def decode_rate(record):
    tps = ((record.get("decode") or {}).get("tps"))
    return float(tps) if tps else None


def target_step(record):
    drafts = record.get("drafts") or {}
    if not drafts.get("steps"): return None
    step_ms = (record.get("decode") or {}).get("stepMs")
    if step_ms is None or float(step_ms) <= 0.0: return None
    return float(step_ms), int(drafts.get("accepted") or 0)


def prefill_rate(record):
    prefill = record.get("prefill") or {}
    prompt = record.get("prompt") or {}
    tps, raw, ev = prefill.get("tps"), prompt.get("raw"), prompt.get("evaluated")
    if not tps or raw is None or ev is None: return None, None
    return float(tps), (int(raw), int(ev))


def decode_texts(code, prose):
    n = len(code) // CODE_TEXTS
    return ([code[k * n:(k + 1) * n] + "\n\nExplain what this code does." for k in range(CODE_TEXTS)] +
            [prose[100000 + k * 30000:100000 + k * 30000 + n] + "\n\nContinue this passage." for k in range(PROSE_TEXTS)])


def _valid_finite_num(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def sample_long_gpu_clock(host, stop_event, samples_out):
    if LONG_CLOCK_FIRST_DELAY_SECONDS > 0 and stop_event.wait(LONG_CLOCK_FIRST_DELAY_SECONDS):
        return
    while not stop_event.is_set():
        try:
            s, d = call(host, "/supervisor", timeout=5)
            if s == 200 and isinstance(d, dict):
                h = d.get("host")
                if isinstance(h, dict) and _valid_finite_num(h.get("gpuClockMHz")) and float(h["gpuClockMHz"]) > 0:
                    clk = float(h["gpuClockMHz"])
                    usage = float(h["gpuUsagePercent"]) if _valid_finite_num(h.get("gpuUsagePercent")) else None
                    power = float(h["gpuPowerWatts"]) if _valid_finite_num(h.get("gpuPowerWatts")) else None
                    temp = float(h["gpuTempC"]) if _valid_finite_num(h.get("gpuTempC")) and float(h["gpuTempC"]) > 0 else None
                    active = ((usage is not None and usage >= 20.0) or
                              (power is not None and power >= 15.0) or
                              (usage is None and power is None))
                    samples_out.append((clk, temp, active))
        except Exception:
            pass
        if stop_event.wait(max(0.01, float(LONG_CLOCK_POLL_SECONDS))):
            break


def summarize_gpu_clock_samples(samples):
    chosen = [(c, t) for c, t, active in (samples or ()) if active]
    if not chosen:
        return None
    clocks = [c for c, _ in chosen]
    temps = [t for _, t in chosen if t is not None]
    out = {
        "samples": len(clocks),
        "minMHz": round(min(clocks)),
        "meanMHz": round(statistics.mean(clocks)),
        "maxMHz": round(max(clocks)),
    }
    if temps:
        out["maxTempC"] = round(max(temps), 1)
    return out


def merge_gpu_clock_long(a, b):
    if not isinstance(a, dict) or not a.get("samples"):
        return b if isinstance(b, dict) and b.get("samples") else None
    if not isinstance(b, dict) or not b.get("samples"):
        return a
    n1, n2 = int(a["samples"]), int(b["samples"])
    out = {
        "samples": n1 + n2,
        "minMHz": min(int(a["minMHz"]), int(b["minMHz"])),
        "meanMHz": round((float(a["meanMHz"]) * n1 + float(b["meanMHz"]) * n2) / (n1 + n2)),
        "maxMHz": max(int(a["maxMHz"]), int(b["maxMHz"])),
    }
    temps = [t for t in (a.get("maxTempC"), b.get("maxTempC")) if _valid_finite_num(t)]
    if temps:
        out["maxTempC"] = round(max(float(t) for t in temps), 1)
    return out


def format_gpu_clock_long(stats):
    if not isinstance(stats, dict) or not stats.get("samples"):
        return ""
    lo, hi, mean, n = stats.get("minMHz"), stats.get("maxMHz"), stats.get("meanMHz"), stats.get("samples")
    if not all(_valid_finite_num(x) for x in (lo, hi, mean, n)) or int(n) <= 0:
        return ""
    span = f"{float(lo):.0f} MHz" if round(float(lo)) == round(float(hi)) else f"{float(lo):.0f}..{float(hi):.0f} MHz (mean {float(mean):.0f})"
    temp = f", peak {float(stats['maxTempC']):.1f} C" if _valid_finite_num(stats.get("maxTempC")) else ""
    return f"; long GPU clock {span}, n={int(n)}{temp}"


def measure_long(host, mid):
    text = open(CORPUS).read()
    s, record = chat(host, mid, f"Speed gate long sample {time.time()}.\n" + text[:LONG_SAMPLE_CHARS], 1)
    _, counts = prefill_rate(record)
    if s != 200 or counts is None:
        return None, f"{mid}: the long prompt's sample answered HTTP {s} with no record"
    chars = min(len(text), int(LONG_TOKENS * LONG_SAMPLE_CHARS / counts[0]))
    head = f"Speed gate long {time.time()}.\n" + text[:chars] + "\n\n"
    dec, steps, rate, raw = [], [], None, 0
    clock_samples = []
    stop_clock = threading.Event()
    clock_thread = threading.Thread(target=sample_long_gpu_clock, args=(host, stop_clock, clock_samples), daemon=True)
    clock_thread.start()
    try:
        for ask in LONG_ASKS:
            s, record = chat(host, mid, head + ask, 128, prompt_cache=True)
            r = decode_rate(record)
            if s != 200 or r is None:
                return None, f"{mid}: a question on the long prompt answered HTTP {s} with no record"
            if rate is None:
                rate, counts = prefill_rate(record)
                if rate is None:
                    return None, f"{mid}: the long prompt's first question carried no prefill rate"
                raw, ev = counts
                if ev < raw:
                    return None, f"{mid}: the target evaluated {ev} of {raw} tokens of the long prompt"
            dec.append(r)
            steps.append(target_step(record))
    finally:
        stop_clock.set()
        clock_thread.join(timeout=2.0)
    got = {"decodeLong": statistics.mean(dec), "prefillLong": rate, "decodeLongRuns": dec, "longPromptTokens": raw}
    drafted = [x for x in steps if x]
    if drafted:
        got.update(stepLongRuns=[round(ms, 2) for ms, _ in drafted], keptLongRuns=[kept for _, kept in drafted])
    clock_stats = summarize_gpu_clock_samples(clock_samples)
    if clock_stats:
        got["gpuClockLong"] = clock_stats
    return got, None


def resident_bytes(entry):
    val = ((entry or {}).get("gguf") or {}).get("residentBytes")
    return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0


def order_models(models, entry_lookup, files=None):
    if len(models) < 2:
        return list(models), []
    entries = {name: entry_lookup(name.partition(":")[0]) for name in models}
    by_size = sorted(models, key=lambda n: -resident_bytes(entries[n]))
    if not files:
        return by_size, []
    return gate_reach.prioritize_models(
        by_size,
        lambda n: ((entries.get(n) or {}).get("gguf") or {}).get("arch"),
        files,
    )


def baseline_has_long(rec):
    if not isinstance(rec, dict):
        return False
    history = rec.get("history")
    if isinstance(history, list) and history:
        if any("decodeLong" in r for r in baseline(history) if isinstance(r, dict)):
            return True
    prev = rec.get("previous")
    return isinstance(prev, dict) and "decodeLong" in prev


def memory_guard_fallback(status, answer, entry_was, require_long):
    if status != 409 or not isinstance(answer, dict) or answer.get("memoryGuard") is not True:
        return None, None
    best_fit = answer.get("bestFitCtx")
    if not isinstance(best_fit, int) or isinstance(best_fit, bool) or best_fit <= 0:
        return None, None
    if require_long and best_fit < LONG_CONTEXT:
        return None, (f"bestFitCtx {gate_reach.fmt_ctx(best_fit)} is under "
                      f"{gate_reach.fmt_ctx(LONG_CONTEXT)} required for long-context baseline")
    raw_req = answer.get("requestedCtx")
    req_ctx = raw_req if isinstance(raw_req, int) and not isinstance(raw_req, bool) and raw_req > 0 else entry_was.get("ctx")
    if isinstance(req_ctx, int) and not isinstance(req_ctx, bool) and req_ctx > 0 and best_fit >= req_ctx:
        return None, None
    wired_bytes = answer.get("wiredBytes")
    ceiling_bytes = answer.get("ceilingBytes")
    wired_gib = (round(float(wired_bytes) / (1024 ** 3), 2)
                 if isinstance(wired_bytes, (int, float)) and not isinstance(wired_bytes, bool) else None)
    ceiling_gib = (round(float(ceiling_bytes) / (1024 ** 3), 2)
                   if isinstance(ceiling_bytes, (int, float)) and not isinstance(ceiling_bytes, bool) else None)
    wired_txt = f"{wired_gib:.2f}" if wired_gib is not None else "?"
    ceiling_txt = f"{ceiling_gib:.2f}" if ceiling_gib is not None else "?"
    req_txt = gate_reach.fmt_ctx(req_ctx) if isinstance(req_ctx, int) and not isinstance(req_ctx, bool) and req_ctx > 0 else "?"
    best_txt = gate_reach.fmt_ctx(best_fit)
    note = f"{req_txt} refused by memory guard (wired {wired_txt} GiB, ceiling {ceiling_txt} GiB), measured at {best_txt}"
    meta = {"ctx": best_fit, "note": note}
    if isinstance(req_ctx, int) and not isinstance(req_ctx, bool) and req_ctx > 0:
        meta["registeredCtx"] = req_ctx
    if wired_gib is not None:
        meta["wiredGib"] = wired_gib
    if ceiling_gib is not None:
        meta["ceilingGib"] = ceiling_gib
    return meta, None


def measure(host, mid, stream=False, allow_ctx_fallback=None, require_long=None):
    allow_fb = FALLBACK_POLICY["allow"] if allow_ctx_fallback is None else allow_ctx_fallback
    need_long = FALLBACK_POLICY["require_long"] if require_long is None else require_long
    entry_was = settings(host, mid)
    before_logs = raw_log_lines(host)
    body = {"modelId": mid}
    if stream: body["ssdStreaming"] = True
    fallback = None
    status, answer = call(host, "/instance", body)
    if status != 202 and allow_fb:
        meta, reason = memory_guard_fallback(status, answer, entry_was, need_long)
        if meta is not None:
            fallback = meta
            status, answer = call(host, "/instance", dict(body, ctx=str(meta["ctx"])))
        elif reason:
            return None, f"{mid}: the launch was refused, HTTP {status} ({reason}): {str(answer)[:300]}"
    if status != 202:
        return None, f"{mid}: the launch was refused, HTTP {status}: {str(answer)[:300]}"
    if wait(host, SERVING, 1200) not in SERVING:
        return None, f"{mid}: the launch did not serve"
    if loaded_model(host) != mid:
        return None, f"{mid}: {loaded_model(host)} is what serves on {host}, not this launch; left running"
    _, sup_now = call(host, "/supervisor", timeout=10)
    b_app = ((sup_now or {}).get("build") or {}).get("app") if isinstance(sup_now, dict) else None
    drafter = gate_reach.active_drafter_line(log_lines(host, gate_reach.DRAFTER_LINE.pattern))
    print(f"{mid}: running on {host} build={b_app or '?'}" + (f" | {drafter}" if drafter else ""), flush=True)
    if fallback:
        print(f"{mid}: {fallback['note']}", flush=True)
    long_text = open(LONG_PROMPT).read()
    texts = decode_texts(long_text, open(CORPUS).read())
    chat(host, mid, f"Warm {time.time()}.\n" + texts[0], 16)
    clamped = gate_reach.gpu_clamped_error(call, host)
    if clamped:
        return None, f"{mid}: {clamped}"
    dec, pre, steps = [], [], []
    show_each = sys.stdout.isatty()
    for k, text in enumerate(texts):
        s, record = chat(host, mid, f"Speed gate decode {k}.\n" + text, 128)
        r = decode_rate(record)
        if s != 200 or r is None:
            return None, f"{mid}: the decode request answered HTTP {s} with no record"
        dec.append(r)
        steps.append(target_step(record))
        if show_each or (k + 1) % 12 == 0 or k + 1 == len(texts):
            print(f"{mid}: short decode {k + 1}/{len(texts)} ({r:.1f} t/s, mean {statistics.mean(dec):.1f} t/s)", flush=True)
        if k >= 3: continue
        s, record = chat(host, mid, f"Speed gate prefill {k} {time.time()}.\n" + long_text, 1)
        r, counts = prefill_rate(record)
        if s != 200 or r is None:
            return None, f"{mid}: the prefill request answered HTTP {s} with no record"
        raw, ev = counts
        if ev < raw:
            return None, f"{mid}: the target evaluated {ev} of {raw} prompt tokens"
        pre.append(r)
    launch_ctx = fallback["ctx"] if fallback else (entry_was.get("ctx") or 0)
    if launch_ctx >= LONG_CONTEXT:
        print(f"{mid}: running long-context measurement (~{LONG_TOKENS} tokens) on {host}...", flush=True)
    long_got, err = measure_long(host, mid) if launch_ctx >= LONG_CONTEXT else ({}, None)
    if err: return None, err
    got = {"decodeTexts": statistics.mean(dec), "prefill": statistics.median(pre),
           "decodeRuns": dec, "prefillRuns": pre}
    drafted = [x for x in steps if x]
    if drafted:
        got.update(stepRuns=[round(ms, 2) for ms, _ in drafted], keptRuns=[kept for _, kept in drafted])
    got.update(long_got)
    if fallback:
        got["ctxFallback"] = fallback
    if callable(CONFIRM_CHECK) and "decodeLong" in got and not STOP_REQUEST["seen"] and CONFIRM_CHECK(got):
        first_long = got["decodeLong"]
        print(f"{mid}: decodeLong {first_long:.1f} t/s under line on {len(got['decodeLongRuns'])} texts; "
              f"confirming with {len(LONG_ASKS)} more texts while loaded...", flush=True)
        more_got, more_err = measure_long(host, mid)
        if more_err:
            return None, more_err
        got["decodeLongRuns"] = got["decodeLongRuns"] + more_got["decodeLongRuns"]
        got["decodeLong"] = statistics.mean(got["decodeLongRuns"])
        if "stepLongRuns" in got and "stepLongRuns" in more_got:
            got["stepLongRuns"] = got["stepLongRuns"] + more_got["stepLongRuns"]
        if "keptLongRuns" in got and "keptLongRuns" in more_got:
            got["keptLongRuns"] = got["keptLongRuns"] + more_got["keptLongRuns"]
        merged_clock = merge_gpu_clock_long(got.get("gpuClockLong"), more_got.get("gpuClockLong"))
        if merged_clock:
            got["gpuClockLong"] = merged_clock
        print(f"{mid}: decodeLong confirmation -> {got['decodeLong']:.1f} t/s over "
              f"{len(got['decodeLongRuns'])} texts", flush=True)
    stalls = gate_reach.pre_gpu_start_stalls(gate_reach.log_new(before_logs, raw_log_lines(host)))
    if stalls["count"] > 0:
        got["preGpuStartStalls"] = stalls
    stop_own(host, mid)
    return got, None


def baseline(history):
    start = max((i for i, r in enumerate(history) if r.get("recorded")), default=0)
    return [r for r in history[start:] if not r.get("explained")]


def noise(xs, floor_share=SPREAD_FLOOR):
    floor = floor_share * statistics.mean(xs)
    steps = [abs(b - a) for a, b in zip(xs, xs[1:])]
    return max(statistics.median(steps) * MEDIAN_STEP_TO_SD, floor) if steps else floor


def best_level(xs):
    run = min(LEVEL_READINGS, len(xs))
    return max(statistics.mean(xs[i:i + run]) for i in range(len(xs) - run + 1))


def drafting(got, previous, steps="stepRuns", kept="keptRuns", label="a target step"):
    if not got.get(steps): return ""
    said = f"; {label} {statistics.mean(got[steps]):.2f} ms, {statistics.mean(got[kept]):.1f} drafts kept a text"
    if (previous or {}).get(steps) and previous.get(kept):
        said += f" (previous landing {statistics.mean(previous[steps]):.2f} ms, {statistics.mean(previous[kept]):.1f})"
    return said


def judge(history, got):
    base = baseline(history)
    n = len(base)
    if history and not base:
        return ({"baseline": f"none of its readings since its last record passed unexplained, so there is "
                             f"nothing to judge it by; fix the gap or record the new level"}, "no baseline")
    if n < JUDGED_FROM:
        return {}, (f"warning: {n} reading{'' if n == 1 else 's'} in its history, "
                    f"recorded and not judged before {JUDGED_FROM}")
    slow, said = {}, []
    for k, form, judged_from, floor_share in FIGURES:
        if k not in got: continue
        xs = [r[k] for r in base if k in r]
        if len(xs) < judged_from:
            said.append(f"{k} {form.format(got[k])}, {len(xs)} earlier reading{'' if len(xs) == 1 else 's'}, judged from {judged_from}")
            continue
        n = len(xs)
        level = best_level(xs)
        sd = noise(xs, floor_share)
        line = level - STANDARD_ERRORS * sd * math.sqrt(1 + 1 / min(LEVEL_READINGS, n))
        said.append(f"{k} best level {form.format(level)}, sd {form.format(sd)}, fails under {form.format(line)}")
        if got[k] < line:
            slow[k] = (f"{k} {form.format(got[k])} is under {form.format(line)}, more than two standard errors "
                       f"below the best level of its {n} readings, {form.format(level)} (sd {form.format(sd)})")
    left_out = len(history) - len(base)
    return slow, (f"baseline of {len(base)}" + (f" ({left_out} explained or before its last record, left out)"
                                         if left_out else "") + ": " + "; ".join(said))


def already_open(history, slow):
    if not history: return ""
    before = judge(history[:-1], history[-1])[0]
    shared = [k for k in slow if k in before]
    return (f"; {', '.join(shared)} was already under its line at the previous reading, so this landing did not "
            f"open it") if shared else ""


def person_accepts(mid):
    if not sys.stdin.isatty(): return False
    try:
        return input(f"{mid} has readings. Type its id to start its baseline over from this one: ").strip() == mid
    except EOFError:
        return False


def should_confirm_long(history, got):
    if "decodeLong" not in got:
        return False
    slow, _ = judge(history, got)
    return list(slow) == ["decodeLong"]


def current_branch(where):
    out = gate_reach.git(where, "rev-parse", "--abbrev-ref", "HEAD")
    return out[0].strip() if out and out[0].strip() else ""


def load_approvals(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_approvals(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".new", path)


def write_approval(path, mid, branch, ttl_hours):
    now = time.time()
    data = {k: v for k, v in load_approvals(path).items()
            if isinstance(v, dict) and float(v.get("expiresAt", 0)) > now}
    entry = {
        "branch": branch or "*",
        "at": time.strftime("%Y-%m-%d %H:%M"),
        "expiresAt": now + ttl_hours * 3600.0,
    }
    data[mid] = entry
    save_approvals(path, data)
    return entry


def consume_approval(path, mid, branch):
    now = time.time()
    data = load_approvals(path)
    if not data:
        return None
    pruned = {k: v for k, v in data.items()
              if isinstance(v, dict) and float(v.get("expiresAt", 0)) > now}
    entry = pruned.get(mid)
    if not entry:
        if len(pruned) != len(data):
            save_approvals(path, pruned)
        return None
    want = entry.get("branch") or "*"
    if want != "*" and branch and want != branch:
        return None
    del pruned[mid]
    save_approvals(path, pruned)
    return entry


def trace_refuses(what):
    if TRACE: raise SystemExit(f"a trace (--env {' '.join(TRACE)}) writes no {what}")


def record_pass(key, name, builds, meta=None):
    trace_refuses("pass")
    if meta is None:
        gate_reach.record_pass(key, name, builds)
    else:
        gate_reach.record_pass(key, name, builds, meta)


def flag_failures(flag, lines):
    trace_refuses("failure flag")
    with open(flag, "a") as f:
        for x in lines: f.write(x)


def save(path, store):
    trace_refuses("reading")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "w") as f:
        json.dump(store, f, indent=1)
    os.replace(path + ".new", path)


def kv_mem_cache_of(sup_info):
    if not isinstance(sup_info, dict):
        return ""
    val = sup_info.get("kvMemCache")
    return str(val).strip() if val is not None else ""


def kv_mem_cache_mismatch(host, mid, rec, sup_ok, sup_info):
    if not sup_ok or not isinstance(rec, dict) or "kvMemCache" not in rec:
        return None
    want = str(rec.get("kvMemCache") or "").strip()
    got = kv_mem_cache_of(sup_info)
    if want.lower() == got.lower():
        return None
    return (f"{mid}: {host} has kvMemCache={got or 'off'} (baseline expects {want or 'off'}); "
            f"restore {host}'s engine.ini or record a new baseline")


def load_store(path):
    if not os.path.exists(path): return {}
    with open(path) as f: store = json.load(f)
    if not isinstance(store, dict): raise ValueError("it does not hold an object")
    return store


STOP_REQUEST = {"deferred": False, "seen": False}


def terminated(*_):
    if STOP_REQUEST["deferred"]:
        STOP_REQUEST["seen"] = True
        return
    sys.exit("stopped by SIGTERM")


def quality_baselines(host, models):
    sys.path.insert(0, os.path.join(gate_reach.REPO, "clients"))
    from jw import call as jw_call
    from jw import kernel_env_override, quality_access, quality_experiment, studio, verify_quality_baselines
    s, d = call(host, "/supervisor", timeout=10)
    build = d.get("build") if s == 200 and isinstance(d, dict) else None
    try:
        repo = gate_reach.REPO
        gate = quality_access(repo)
        main = gate.commit(repo, gate.MAIN)
        installed, base = quality_experiment(repo, build.get("app") if isinstance(build, dict) else None, main)
        paths = gate.kernel_paths(repo, base, installed)
        override = kernel_env_override(" ".join(TRACE))
        if not paths and not override:
            return True
        source = gate.Studio({"studio": studio()}, jw_call)
        required = set()
        for mid in sorted({name.partition(":")[0] for name in models}):
            model = source.model(mid)
            arch = gate.arch_of(model)
            if not gate_reach.family_of(arch):
                raise ValueError(f"{mid}: unknown quality reach for GGUF architecture {arch}")
            if not override and not gate.model_reached(paths, arch):
                continue
            _, target = gate.control_build(repo, mid, arch, installed, main, base)
            required.add((mid, target))
    except (OSError, ValueError, SystemExit) as e:
        print(f"FAILED: {host}: {e}; nothing measured")
        return False
    ok = verify_quality_baselines(gate, source.host, repo, required)
    if not ok:
        print("FAILED: quality baseline preflight; nothing measured, and the speed file is left as it is")
    return ok


def main(argv):
    global CONFIRM_CHECK
    opts = {"--leader": "127.0.0.1", "--file": "~/.jucee/speed-gate.json",
            "--flag": "~/.jucee/LONG-GATE-FAILED", "--explained": "", "--settle": "120",
            "--expect-build": "", "--approvals": APPROVALS_DEFAULT,
            "--ttl": str(int(APPROVAL_DEFAULT_TTL_HOURS)), "--branch": ""}
    args, trace, i = [], [], 0
    while i < len(argv):
        if argv[i] == "--explained" and i + 1 == len(argv): i += 1
        elif argv[i] == "--env" and i + 1 < len(argv) and ENV_WORD.fullmatch(argv[i + 1]): trace.append(argv[i + 1]); i += 2
        elif argv[i] == "--env": print("FAILED: --env takes one VAR=VALUE, no space in it; nothing measured"); return 2
        elif argv[i] in opts and i + 1 < len(argv): opts[argv[i]] = argv[i + 1]; i += 2
        elif argv[i].startswith("--"): print(f"speed gate: no option {argv[i]}\n\n{__doc__}"); return 2
        else: args.append(argv[i]); i += 1
    if not args or args[0] not in ("check", "record", "approve"):
        print(__doc__); return 2
    mode, models = args[0], args[1:]
    approvals_path = os.path.expanduser(opts["--approvals"])
    branch = opts["--branch"] or current_branch(gate_reach.REPO)
    if mode == "approve":
        if trace:
            print("FAILED: --env is not valid with approve"); return 2
        if not models:
            print("FAILED: approve needs one or more model ids"); return 2
        try:
            ttl = float(opts["--ttl"])
        except ValueError:
            print(f"FAILED: invalid --ttl {opts['--ttl']}"); return 2
        if ttl <= 0 or ttl > APPROVAL_MAX_TTL_HOURS:
            print(f"FAILED: --ttl must be between 0 and {APPROVAL_MAX_TTL_HOURS:g} hours"); return 2
        for name in models:
            mid = name.partition(":")[0]
            if not person_accepts(mid):
                print(f"FAILED: {mid}: operator approval requires a person at a terminal typing the model id")
                return 1
            entry = write_approval(approvals_path, mid, branch, ttl)
            print(f"approved {mid} for one record on {entry['branch']} (expires in {ttl:g}h)", flush=True)
        return 0
    if trace and mode != "check":
        print("FAILED: --env traces a check; record stores a level and a trace stores nothing; nothing measured")
        return 2
    TRACE[:] = trace
    if TRACE:
        print(f"speed gate (check): a trace with {' '.join(TRACE)} as each launch's extraEnv, not a gate result: "
              f"it records no reading, no pass and no failure flag", flush=True)
    host = opts["--leader"]
    if opts["--explained"]: print("speed gate: --explained passes nothing and is ignored", flush=True)
    path, flag = os.path.expanduser(opts["--file"]), os.path.expanduser(opts["--flag"])
    try:
        store = load_store(path)
    except (OSError, ValueError) as e:
        print(f"FAILED: {path} cannot be read ({e}); nothing measured, and the file is left as it is"); return 1
    if not models: models = sorted(store) if mode == "check" else []
    if not models:
        print("FAILED: no models to measure: name them, or point --file at a store that has readings"); return 1
    if state(host) not in ("off", "failed"):
        print(f"FAILED: {host} is {state(host)}; nothing measured and nothing stopped"); return 1
    clamped = gate_reach.gpu_clamped_error(call, host)
    if clamped:
        print(f"FAILED: {clamped}; nothing measured"); return 1
    sup_status, sup_info = call(host, "/supervisor", timeout=10)
    sup_ok = sup_status == 200 and isinstance(sup_info, dict)
    host_build = ((sup_info or {}).get("build") or {}).get("app") if isinstance(sup_info, dict) else None
    if opts["--expect-build"] and not gate_reach.build_matches_expected(gate_reach.REPO, host_build, opts["--expect-build"]):
        print(f"FAILED: {host} runs build {host_build or '?'}, expected {opts['--expect-build']}; nothing measured")
        return 1
    if mode == "check" and not TRACE:
        for name in models:
            mid = name.partition(":")[0]
            kv_err = kv_mem_cache_mismatch(host, mid, store.get(mid), sup_ok, sup_info)
            if kv_err:
                print(f"FAILED: {kv_err}; nothing measured")
                return 1
    total_ram = ((sup_info or {}).get("host") or {}).get("memoryTotalBytes") if isinstance(sup_info, dict) else None
    for name in models:
        mid, _, how = name.partition(":")
        if how == "stream": continue
        ent = entry_of(host, mid)
        res = ((ent or {}).get("gguf") or {}).get("residentBytes")
        if total_ram and res and res > total_ram:
            hint = "; pass --leader <studio>" if host in ("127.0.0.1", "localhost") else ""
            print(f"FAILED: {mid} needs {res / 1024 ** 3:.1f} GiB resident and {host} has "
                  f"{total_ram / 1024 ** 3:.1f} GiB RAM{hint}; nothing measured")
            return 1
    if not quality_baselines(host, models): return 1
    builds = gate_reach.builds_of(call, [host]) if mode == "check" else None
    measured = []
    for name in models:
        arch = ((entry_of(host, name.partition(":")[0]) or {}).get("gguf") or {}).get("arch")
        already = None if TRACE else gate_reach.passed_before("speed check", "speed", name, arch, builds)
        if already: print(f"{name}: {already}; not measured again", flush=True)
        else: measured.append(name)
    if not measured:
        print("speed gate: passed")
        return 0
    models = measured
    if len(models) > 1:
        change = gate_reach.change_of(gate_reach.REPO) if mode == "check" else None
        models, moved = order_models(models, lambda mid: entry_of(host, mid), change[0] if change else None)
        if moved:
            print(f"speed gate: running branch-touched model(s) first: {', '.join(moved)}", flush=True)
    settle = float(opts["--settle"])
    if settle > 0:
        print(f"speed gate: settling {settle:.0f}s before measuring {', '.join(models)} on {host} "
              f"(build {host_build or '?'}; pass --settle 0 if already idle)", flush=True)
        time.sleep(settle)
    failures, when, heated, store_dirty = [], time.strftime("%Y-%m-%d %H:%M"), False, False
    for name in models:
        if failures:
            print(f"speed gate: stopped at the first failure, {len(models) - models.index(name)} model(s) not run",
                  flush=True)
            break
        if heated: time.sleep(float(opts["--settle"]))
        mid, _, how = name.partition(":")
        rec_before = store.get(mid, {})
        hist_before = rec_before.get("history") or (
            [{k: rec_before["previous"][k] for k in ("decode", "decodeTexts", "prefill") if k in rec_before["previous"]}]
            if rec_before.get("previous") else [])
        was = entry_state(host, mid)
        CONFIRM_CHECK = (lambda g, h=hist_before: should_confirm_long(h, g)) if mode == "check" else None
        FALLBACK_POLICY["allow"] = mode == "check"
        FALLBACK_POLICY["require_long"] = baseline_has_long(rec_before)
        try:
            try:
                got, err = measure(host, mid, how == "stream")
            except Exception as e:
                got, err = None, f"{mid}: the measurement failed: {e!r}"
            except SystemExit as e:
                got, err = None, f"{mid}: {e}"
            heated = bool(got and "decodeLong" in got)
            if err: failures.append(err)
        finally:
            CONFIRM_CHECK = None
            FALLBACK_POLICY["allow"] = True
            FALLBACK_POLICY["require_long"] = False
            STOP_REQUEST["deferred"] = True
            stop_own(host, mid)
            if not put_back(host, mid, was):
                failures.append(f"{mid}: its settings could not be put back")
            STOP_REQUEST["deferred"] = STOP_REQUEST["seen"]
            if STOP_REQUEST["seen"]: failures.append("stopped by SIGTERM")
        if err:
            continue
        fallback = got.get("ctxFallback") if isinstance(got, dict) else None
        rec = store.get(mid, {})
        history = rec.get("history") or ([{k: rec["previous"][k] for k in ("decode", "decodeTexts", "prefill") if k in rec["previous"]}]
                                         if rec.get("previous") else [])
        said = f"{mid}: decode {got['decodeTexts']:.1f} t/s over {len(got['decodeRuns'])} texts, prefill {got['prefill']:.0f} t/s"
        for label, ref in (("previous landing", rec.get("previous")), ("anchor", rec.get("anchor"))):
            if ref and "decodeTexts" in ref: said += f"; {label} {ref['decodeTexts']:.1f} / {ref['prefill']:.0f}"
        if "decodeLong" in got:
            said += f"; at {got['longPromptTokens']} tokens decode {got['decodeLong']:.1f} t/s, prefill {got['prefillLong']:.0f} t/s"
            if (rec.get("previous") or {}).get("decodeLong"):
                said += f" (previous landing {rec['previous']['decodeLong']:.1f} / {rec['previous']['prefillLong']:.0f})"
        elif fallback:
            said += f"; no long figures, launched at {gate_reach.fmt_ctx(fallback['ctx'])}"
        else:
            said += f"; no long figures, its entry holds under {LONG_CONTEXT} tokens of context"
        if fallback and fallback.get("note"):
            said += f"; {fallback['note']}"
        steps = (drafting(got, rec.get("previous"))
                 + drafting(got, rec.get("previous"), "stepLongRuns", "keptLongRuns", "at long context a target step"))
        clock_note = format_gpu_clock_long(got.get("gpuClockLong"))
        stall_note = gate_reach.format_pre_gpu_start_stalls(got.get("preGpuStartStalls"), host)
        roof_note = ""
        if how != "stream":
            try:
                node = sup_info.get("node") if isinstance(sup_info, dict) else None
                chip_bw = gate_reach.chip_peak_bw_gbs(node.get("chipId") if isinstance(node, dict) else None)
                if chip_bw:
                    ent_now = entry_of(host, mid)
                    active_bytes = gate_reach.active_weight_bytes_from_gguf(
                        ent_now.get("gguf") if isinstance(ent_now, dict) else None
                    )
                    roof_note = gate_reach.format_roofline_note(got.get("decodeTexts"), active_bytes, chip_bw)
            except Exception:
                roof_note = ""
        slow, verdict = judge(history, got)
        print(f"{said}{steps}{clock_note}{stall_note}{roof_note}; {verdict}", flush=True)
        if slow and mode == "check":
            prefix = f"{mid} ({fallback['note']}): " if fallback and fallback.get("note") else f"{mid}: "
            failures.append(prefix + "; ".join(slow.values()) + steps + clock_note + stall_note + already_open(history, slow) +
                            ("" if TRACE else "; fix it before anything else lands, or a person records the new level"))
            continue
        if TRACE:
            continue
        if fallback:
            if mode == "check":
                record_pass("speed check", name, builds, fallback)
            continue
        if mode == "record" and history:
            approved = consume_approval(approvals_path, mid, branch)
            if approved:
                print(f"{mid}: using operator approval from {approved['at']} for {approved['branch']} (consumed)",
                      flush=True)
            elif not person_accepts(mid):
                print(f"FAILED: {mid}: it has readings, and starting its baseline over takes a person at a terminal")
                return 1
        entry = {k: v for k, v in got.items() if k != "preGpuStartStalls"}
        entry["at"] = when
        if got.get("stepRuns"):
            entry["stepShort"] = round(statistics.mean(got["stepRuns"]), 2)
        if got.get("stepLongRuns"):
            entry["stepLong"] = round(statistics.mean(got["stepLongRuns"]), 2)
        if mode == "record": entry["recorded"] = True
        if sup_ok and (mode == "record" or "kvMemCache" not in rec):
            rec["kvMemCache"] = kv_mem_cache_of(sup_info)
        rec["previous"] = entry
        rec.setdefault("anchor", entry)
        rec["history"] = history + [{k: entry[k] for k in ("decodeTexts", "prefill", "decodeLong", "prefillLong",
                                                           "stepShort", "stepLong", "at", "explained", "recorded")
                                     if k in entry}]
        store[mid] = rec
        store_dirty = True
        if mode == "check": record_pass("speed check", name, builds)
        if mode == "record": save(path, store)
    if failures:
        if TRACE:
            print("speed gate: a trace, so no failure flag is written", flush=True)
        else:
            flag_failures(flag, [f"speed gate {when}: {x}\n" for x in failures])
        for x in failures: print("FAILED:", x)
        return 1
    if TRACE:
        print(f"speed gate: a trace with {' '.join(TRACE)}, no figure under its line; nothing recorded")
        return 0
    if mode == "check" and store_dirty: save(path, store)
    print("speed gate: passed")
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminated)
    sys.exit(main(sys.argv[1:]))

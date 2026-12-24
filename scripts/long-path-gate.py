#!/usr/bin/env python3
"""long-path-gate.py -- the gate every landing passes before anything else runs
on its build (CONTRIBUTING.md, "Every landing passes the long-path gate").

The checks a change used to land on use short prompts, and what only a long
prompt reaches -- the speculative prefill's draft, several chunks, the
2,048-row chunks the cache's store point leaves, the halves, the rows split --
broke unseen four times (4a68950, 0e53a44, 066e554, a2c4476). One prompt of
11-12.5k tokens (tests/long_path_gate_prompt.txt) reaches them, in two
launches a model:

  the speculative prefill off: the whole prompt goes through the target with
      `prompt_cache: false` (so cold KV checkpoints never split the prompt across
      ranks or truncate `engine.tp.gates`), and the request's record must say so
      (`prompt.raw` = `prompt.evaluated`, from the answer's `timings`, asked for
      with `X-Jucee-Timings: 1`); a chat request answers HTTP 200 with content or
      reasoning, and the score of the model's stored continuation is read beside
      the leading machine alone's, made the same way, and the model's anchor. It
      is not a quality budget: 64 tokens of one prompt move ~12% with the
      prompt's first line alone, so it fails only a score more than 25% from
      either, which is a broken long path (the halves' wrong rows read 1.075
      against 0.581). Quality is CONTRIBUTING.md's budget, read on each family's
      large official set. On the pair the same launch then sends a conversation,
      another conversation, and the first one's follow-up (with prompt caching
      on): the follow-up must prefill only its new turn, its checkpoint restored
      from the memory cache on every rank or still held in its own session (a
      launch with two sessions keeps it there), read from the record's
      `prompt.cached` and `prompt.evaluated`, decode above its baseline-relative
      floor (half of conversation A's rate, clamped to 5..15 t/s) by its record's
      `decode.tps`, and log no speculative rewind rebuild (a rewind past a stop
      token once rebuilt the whole context inside the decode: 32 tokens in 8 s). Every
      rank of the pair reports its gate waits for the long prompt
      (`/state`'s `engine.tp.gates`, from each machine's own supervisor): a rank's
      longest wait past a quarter of a gate's bound fails, and so does one
      rank spending far more of the prefill at the gates than the other.
      The prefill by rank split V4.1's rows 7 to 1 and left the light rank
      waiting at every gate: its waits grew with the context until the GPU
      driver killed one at 5 s (2026-11-04, position 79,215), and no check
      read the waits that led there.
  as a pipeline, the speculative prefill off: the supervisor plans it
      (`POST /plan`, the console's own plan) and the gate sends that body
      through the plan's leader as the console does; the same long prompt,
      the drafter as the defaults say for a pipeline, the score against the
      machine alone (none for a pair-only model), and the follow-up. No gate
      launched a pipeline before, so a change to the launch path reached
      pipelines unchecked (2026-11-07).
  as co-prefill, the speculative prefill off (for families that offer
      Co-Prefill and fit on the leader alone): the supervisor plans it
      (`POST /plan`, `placement`/`mode` `"helper"`), the gate launches it
      through the plan's leader and checks the helper seated, then runs the
      same long prompt, verifies the leader logged co-prefill chunks with no
      helper drop or fallback, checks the standalone drafter, scores against
      the machine alone, and runs the follow-up.
  the speculative prefill on (the app ships it off; on, the draft keeps a
      quarter of the prompt, keep=0.250), so this launch answers for the
      draft's path only -- HTTP 200 with text, and a line saying the prompt
      was compressed.

  long-path-gate.py check [MODEL...]   each model on the pair (the machine
      its references were made on leading, found by its name among this
      Mac's peers, and its peer with a measured route), the app's defaults, and
      the split its references pin ("pairSplit": the launch body's tpShares,
      tpDenseShares, tpPrefillShares, tpPrefillDenseShares, the golden set's),
      so the pair's score moves only when the arithmetic does; the planner's
      split when they pin none. A failure is appended to the flag file; exit 1.
      A model that passed on the same machines, with no file changed since
      that reaches its family, is not run again (engine/docs/TESTING.md, "A gate
      model that passed before").
  long-path-gate.py refs MODEL...      the leading machine alone, the
      speculative prefill off: the stored score made again, the machine's
      name kept as the one the pair leads from, the pinned split kept (the continuation
      is made once, from its greedy answer, and kept). Run it when a landing
      moves one machine's numbers. The first score is the model's anchor and
      is never replaced; a later one is stored as the previous score and
      refused more than 25% from the anchor, a broken path (CONTRIBUTING.md, "Kernel
      quality budget").
  long-path-gate.py pair-only MODEL... --leader HOST   a model no machine
      holds alone (DeepSeek V4.1 MXFP4, 278 GiB) has no score to compare, so
      it is recorded as pair-only, led from HOST: `check` runs its long
      prompt, its gate waits, its follow-up and its decode on the pair and
      reads no score. It is the model whose tensor pair the gate waits broke
      first, and the one no gate ran.

  --leader HOST (default: the machine a model's references name, else
  127.0.0.1), --refs FILE (default
  ~/.jucee/long-path-gate.json), --flag FILE (default ~/.jucee/LONG-GATE-FAILED).
  `check` with no models takes every model the refs file holds.

  --env VAR=VALUE (repeatable; `check` alone): the assignment joins each
  launch's extraEnv for this run, after a pinned one, and goes with the
  gate's own settings when the run ends, so a batch's gate failure is traced
  by switching one change off without an install. Such a run is a trace, not
  a gate result: its first line names the assignments, it runs a model that
  passed before, and it writes no reference, no pass and no failure flag (the
  writers refuse inside a trace).

Every launch goes through the supervisors' own API, as the console's does.
"""
from contextlib import ExitStack, contextmanager
import json, os, re, signal, sys, time, urllib.error, urllib.parse, urllib.request
import gate_reach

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
PROMPT = os.path.join(HERE, "..", "tests", "long_path_gate_prompt.txt")
QUESTION = "\n\nWhat does the code above do? Answer in three sentences."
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
        if st in wanted: return st
        if st == "failed": return st
        if st == "off" and starting: return st
        starting = starting or st == "starting"
        time.sleep(3)
    return state(host)


def machine_name(host):
    s, d = call(host, "/peers")
    me = next((p for p in d.get("peers", []) if p.get("self")), None) if isinstance(d, dict) else None
    return (me or {}).get("name")


def host_named(name):
    s, d = call("127.0.0.1", "/peers")
    row = next((p for p in d.get("peers", []) if p.get("name") == name), None) if isinstance(d, dict) else None
    if not row:
        raise SystemExit(f"this Mac's peers name no machine {name!r}, the one the references lead from")
    return "127.0.0.1" if row.get("self") else ((row.get("route") or {}).get("addr") or row.get("host"))


def peer_by_node(node):
    s, d = call("127.0.0.1", "/peers")
    row = next((p for p in d.get("peers", []) if p.get("nodeId") == node), None) if isinstance(d, dict) else None
    if not row: return None, None
    return ("127.0.0.1" if row.get("self") else ((row.get("route") or {}).get("addr") or row.get("host"))), row


def host_node_ids(hosts):
    ids = []
    for h in hosts or ():
        s, d = call(h, "/supervisor")
        nid = (d or {}).get("nodeId") if s == 200 and isinstance(d, dict) else None
        if isinstance(nid, str) and nid and nid not in ids:
            ids.append(nid)
    return ids


def cluster_worker_hosts(leader, hosts):
    out = [h for h in hosts if h and h != leader]
    s, d = call(leader, "/peers")
    peers = (d or {}).get("peers") if s == 200 and isinstance(d, dict) else ()
    for p in peers if isinstance(peers, list) else ():
        if not isinstance(p, dict) or p.get("self") or p.get("offline") or not p.get("member"):
            continue
        addr = (p.get("route") or {}).get("addr") or p.get("ip") or p.get("host")
        if addr and addr != leader and addr not in out:
            out.append(addr)
    return out


COPREFILL_ARCHES = ("deepseek41", "qwen4exp", "glm5-next", "muse-spark", "hy_v4_flash", "hy4", "ergo", "mistral5")
COPREFILL_DROP_LINES = ("no co-prefill helper", "co-prefill helper dropped", "run lost its co-prefill helper")
COPREFILL_CHUNKS = re.compile(
    r"ds4: co-prefill: (\d+) chunks of up to (\d+) rows in ([\d.]+) ms: the helper ([\d.]+) ms a chunk on layers "
    r"(0:\d+), this machine ([\d.]+) ms a chunk on layers (\d+:\d+)"
)
SPEC_REWIND_REBUILD_PHRASE = "rewinding a speculative block"
PAIR_TP_FAILURE_LINES = (
    "without an armed verify window",
    "TP gate exchange failed",
    "striped big gate window barrier failed",
    "the barrier with the peer failed",
    "the tensor-parallel world failed",
    SPEC_REWIND_REBUILD_PHRASE,
)
PAIR_GPU_STALL = re.compile(r"ds4: waited ([\d.]+) ms on '([^']+)' \(command batch\)")
PAIR_GPU_STALL_MS = 5000.0
CHECKPOINT_RESTORE = re.compile(
    r"ds4: tensor checkpoint restored on (\d+) ranks: (\d+) tokens, ([\d.]+) MiB, "
    r"sent in ([\d.]+) ms, loaded and acknowledged in ([\d.]+) ms"
)
CHECKPOINT_RESTORE_MAX_MS = 10000.0


def annotate_pre_gpu_stalls(failures, before_len, logs_by_host):
    if len(failures) <= before_len or not logs_by_host:
        return
    notes = []
    for host, lines in logs_by_host.items():
        stalls = gate_reach.pre_gpu_start_stalls(lines)
        if stalls["count"] <= 0:
            continue
        already = any(
            "OS VM/IOGPU pre-GPU-start stalls" in f and (f"({host})" in f or f"on {host}" in f)
            for f in failures[before_len:]
        )
        if not already:
            notes.append(gate_reach.format_pre_gpu_start_stalls(stalls, host))
    if notes:
        failures[-1] = failures[-1] + "".join(notes)


def pair_logs_check(failures, what, logs_by_host):
    for host, lines in logs_by_host.items():
        seen_tp = set()
        worst_stall = None
        pre_stalls = gate_reach.pre_gpu_start_stalls(lines)
        for line in lines:
            for phrase in PAIR_TP_FAILURE_LINES:
                if phrase in line and phrase not in seen_tp:
                    seen_tp.add(phrase)
                    failures.append(f"{what} ({host}): {line.strip()}")
            m = PAIR_GPU_STALL.search(line)
            if m:
                ms = float(m.group(1))
                if ms > PAIR_GPU_STALL_MS and (worst_stall is None or ms > worst_stall[0]):
                    worst_stall = (ms, m.group(2))
            r = CHECKPOINT_RESTORE.search(line)
            if r:
                tokens, mib = int(r.group(2)), float(r.group(3))
                sent, loaded = float(r.group(4)), float(r.group(5))
                total = sent + loaded
                print(
                    f"{what} ({host}): checkpoint restore {tokens} tokens ({mib:.1f} MiB): "
                    f"sent {sent:.1f} ms, loaded {loaded:.1f} ms",
                    flush=True,
                )
                if total > CHECKPOINT_RESTORE_MAX_MS:
                    failures.append(
                        f"{what} ({host}): checkpoint restore took {total:.1f} ms "
                        f"(sent {sent:.1f} ms, loaded {loaded:.1f} ms), over {CHECKPOINT_RESTORE_MAX_MS:.0f} ms"
                    )
        if worst_stall is not None:
            stall_note = gate_reach.format_pre_gpu_start_stalls(pre_stalls)
            failures.append(
                f"{what} ({host}): GPU stalled {worst_stall[0]:.1f} ms on '{worst_stall[1]}' (command batch), "
                f"over {PAIR_GPU_STALL_MS:.0f} ms{stall_note}"
            )


def rewind_rebuild_check(failures, what, host, lines):
    for line in lines:
        if SPEC_REWIND_REBUILD_PHRASE in line:
            failures.append(f"{what} ({host}): {line.strip()}")
            return


def coprefill_dropped(lines):
    return [l for l in lines if any(k in l for k in COPREFILL_DROP_LINES)]


def log_new(before, after):
    if len(after) >= len(before) and after[:len(before)] == before:
        return after[len(before):]
    seen = set(before)
    return [l for l in after if l not in seen]


PAIR_TENSOR_FALLBACK_CTX = 32768
COPREFILL_FALLBACK_CTX_CAP = 65536
COPREFILL_MIN_FALLBACK_CTX = 32768
COPREFILL_MIN_CHECKPOINT_HEADROOM_BYTES = 4 * 1024 * 1024 * 1024
MEMORY_GUARD_SYNC_WAIT_S = 15.0
LAST_LAUNCH_RESULT = {"status": 0, "answer": None, "worker_node": None}


def planner_busy_refusal(plan):
    if not isinstance(plan, dict): return False
    msg = str(plan.get("refusal") or "")
    return "already serving" in msg or "already running" in msg


def error_message(answer):
    if isinstance(answer, dict):
        err = answer.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or "")
        if isinstance(err, str) and err:
            return err
        return str(answer.get("message") or answer.get("refusal") or "")
    return str(answer or "")


def memory_refusal_text(msg):
    if not msg:
        return False
    return (
        "mandatory memory needs" in msg
        or "memory ceiling" in msg
        or "live available memory" in msg
        or ("needs " in msg and " can hold" in msg)
        or ("for one session" in msg and "of memory" in msg)
    )


def pipeline_memory_refusal(status, plan):
    if status != 200 or not isinstance(plan, dict):
        return False
    if plan.get("launchStreamsOffered") is not True:
        return False
    if plan.get("body") and not plan.get("refusal"):
        return False
    if plan.get("leaderRefusal") or plan.get("weightsRefusal") or plan.get("benchBlocking") or planner_busy_refusal(plan):
        return False
    plan_obj = plan.get("plan")
    if isinstance(plan_obj, dict) and isinstance(plan_obj.get("issues"), list):
        errors = [i for i in plan_obj["issues"] if isinstance(i, dict) and i.get("level") == "error"]
        if not errors:
            return False
        return all(
            i.get("size") is True and not i.get("busy") and not i.get("split") and not i.get("ngrams")
            for i in errors
        )
    return memory_refusal_text(str(plan.get("refusal") or ""))


def coprefill_ctx_fallback(status, plan):
    if status != 200 or not isinstance(plan, dict):
        return None
    if plan.get("body"):
        return None
    if plan.get("savedCtxFits") is not False:
        return None
    if plan.get("leaderRefusal") or plan.get("weightsRefusal") or plan.get("benchBlocking") or planner_busy_refusal(plan):
        return None
    refusal = str(plan.get("refusal") or "")
    if not memory_refusal_text(refusal):
        return None
    plan_obj = plan.get("plan")
    if isinstance(plan_obj, dict) and isinstance(plan_obj.get("issues"), list):
        errors = [i for i in plan_obj["issues"] if isinstance(i, dict) and i.get("level") == "error"]
        if errors and not all(
            not i.get("busy")
            and not i.get("split")
            and not i.get("ngrams")
            and (i.get("size") is True or memory_refusal_text(str(i.get("text") or "")))
            for i in errors
        ):
            return None
    best_ctx = plan.get("bestFitCtx")
    if not isinstance(best_ctx, int) or isinstance(best_ctx, bool) or best_ctx < COPREFILL_MIN_FALLBACK_CTX:
        return None
    raw_saved = plan.get("savedCtx")
    if not isinstance(raw_saved, int) or isinstance(raw_saved, bool) or raw_saved <= 0:
        raw_saved = plan.get("requestedCtx")
    if not isinstance(raw_saved, int) or isinstance(raw_saved, bool) or raw_saved <= 0:
        return None
    if best_ctx >= raw_saved:
        return None
    fallback_ctx = min(best_ctx, COPREFILL_FALLBACK_CTX_CAP)
    return fallback_ctx, best_ctx, raw_saved, refusal


def coprefill_low_headroom_ctx(status, plan):
    if status != 200 or not isinstance(plan, dict) or not plan.get("body") or plan.get("refusal"):
        return None
    raw_saved = plan.get("savedCtx")
    if not isinstance(raw_saved, int) or isinstance(raw_saved, bool) or raw_saved <= 0:
        raw_saved = plan.get("requestedCtx")
    if not isinstance(raw_saved, int) or isinstance(raw_saved, bool) or raw_saved <= COPREFILL_FALLBACK_CTX_CAP:
        return None
    leader = plan.get("leader")
    plan_obj = plan.get("plan")
    if not leader or not isinstance(plan_obj, dict):
        return None
    per = next((p for p in (plan_obj.get("per") or ()) if isinstance(p, dict) and p.get("id") == leader), None)
    cost = per.get("cost") if isinstance(per, dict) else None
    if not isinstance(cost, (int, float)) or isinstance(cost, bool) or cost <= 0:
        return None
    ceiling = None
    for src in (plan_obj.get("nodes") or (), plan.get("ceilings") or ()):
        row = next((r for r in src if isinstance(r, dict) and r.get("id") == leader), None)
        val = row.get("ceiling") if isinstance(row, dict) else None
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            ceiling = val
            break
    if ceiling is None:
        return None
    headroom = ceiling - cost
    if headroom >= COPREFILL_MIN_CHECKPOINT_HEADROOM_BYTES:
        return None
    return COPREFILL_FALLBACK_CTX_CAP, raw_saved, headroom


def tensor_memory_refusal(status, answer):
    if status != 409:
        return False
    return memory_refusal_text(error_message(answer))


def model_ctx(host, mid):
    s, d = call(host, "/models")
    e = next((m for m in (d or {}).get("models", []) if m.get("id") == mid), None) if isinstance(d, dict) else None
    try:
        return int((e or {}).get("ctx") or 0)
    except (TypeError, ValueError):
        return 0


def memory_guard_is_aggressive(value):
    return str(value or "").strip().lower() in ("true", "1")


def engine_memory_guard(host):
    s, d = call(host, "/engine")
    if s != 200 or not isinstance(d, dict):
        return False, None, None
    raw = d.get("memoryGuardAggressive")
    return True, dict(d), "" if raw is None else str(raw)


def write_engine_memory_guard(host, value, fallback_engine=None):
    s, cur = call(host, "/engine")
    base = dict(cur) if s == 200 and isinstance(cur, dict) else (dict(fallback_engine) if isinstance(fallback_engine, dict) else None)
    if base is None:
        return False, s
    body = dict(base)
    body["memoryGuardAggressive"] = value
    ps, pd = call(host, "/engine", body)
    if ps != 200:
        return False, ps
    if isinstance(pd, dict) and "memoryGuardAggressive" in pd:
        return str(pd.get("memoryGuardAggressive") or "") == str(value), ps
    ok, _, now_val = engine_memory_guard(host)
    return (ok and now_val == str(value)), ps


def restore_engine_memory_guard(host, orig_val, orig_engine):
    for attempt in range(PUT_BACK_TRIES):
        if attempt:
            time.sleep(5)
        wrote, _ = write_engine_memory_guard(host, orig_val, fallback_engine=orig_engine)
        if wrote:
            return True
    return False


def wait_peer_memory_guard(leader, worker_node, want_guard):
    if not leader or not worker_node:
        return
    deadline = time.time() + MEMORY_GUARD_SYNC_WAIT_S
    while True:
        s, d = call(leader, "/peers")
        peers = (d or {}).get("peers") if s == 200 and isinstance(d, dict) else None
        if not isinstance(peers, list):
            return
        row = next((p for p in peers if isinstance(p, dict) and p.get("nodeId") == worker_node), None)
        if not isinstance(row, dict):
            return
        probe = row.get("probe")
        sup = probe.get("supervisor") if isinstance(probe, dict) else None
        hinfo = sup.get("host") if isinstance(sup, dict) else None
        if not isinstance(hinfo, dict):
            hinfo = row.get("host") if isinstance(row.get("host"), dict) else None
        guard = hinfo.get("memoryGuard") if isinstance(hinfo, dict) else None
        if guard not in ("aggressive", "balanced") or guard == want_guard:
            return
        if time.time() >= deadline:
            return
        time.sleep(0.5)


@contextmanager
def temporary_memory_guard(worker_hosts, leader=None, worker_nodes=None, failures=None, label=""):
    saved = []
    switched = []
    nodes = worker_nodes or {}
    try:
        for host in worker_hosts:
            ok, orig_engine, orig_val = engine_memory_guard(host)
            if not ok or memory_guard_is_aggressive(orig_val):
                continue
            saved.append((host, orig_val, orig_engine))
            wrote, ps = write_engine_memory_guard(host, "true", fallback_engine=orig_engine)
            if not wrote:
                if ps not in (0, 200):
                    ok_now, _, now_val = engine_memory_guard(host)
                    if ok_now and now_val == orig_val:
                        saved.pop()
                continue
            switched.append(host)
            wait_peer_memory_guard(leader, nodes.get(host), "aggressive")
        yield switched
    finally:
        if saved:
            prev_deferred = STOP_REQUEST["deferred"]
            STOP_REQUEST["deferred"] = True
            try:
                for host, orig_val, orig_engine in reversed(saved):
                    if not restore_engine_memory_guard(host, orig_val, orig_engine):
                        if failures is not None:
                            prefix = f"{label}: " if label else ""
                            failures.append(f"{prefix}{host}: memoryGuard could not be restored")
            finally:
                STOP_REQUEST["deferred"] = prev_deferred or STOP_REQUEST["seen"]
            if not prev_deferred and STOP_REQUEST["seen"] and sys.exc_info()[0] is None:
                sys.exit("stopped by SIGTERM")


def launch_with_sender(lead, row, body, plan):
    sender = plan.get("weightsSender") if isinstance(plan, dict) else None
    if isinstance(sender, dict) and sender.get("id"):
        shost, srow = peer_by_node(sender.get("id"))
        if shost and shost != "127.0.0.1":
            via_port = (srow or {}).get("port") or sender.get("port") or jucee_port()
            return call("127.0.0.1", "/cluster/launch", {
                "host": "" if lead == "127.0.0.1" else lead,
                "port": 0 if lead == "127.0.0.1" else row.get("port", jucee_port()),
                "viaHost": shost, "viaPort": via_port, **body,
            })
    if lead == "127.0.0.1": return call(lead, "/instance", body)
    return call("127.0.0.1", "/cluster/launch", {"host": lead, "port": row.get("port", jucee_port()), **body})


def coprefill_launch(mid, members=None):
    plan_base = {"model": mid, "placement": "helper", "mode": "helper"}
    if members:
        plan_base["members"] = list(members)
    for _ in range(30):
        s, plan = call("127.0.0.1", "/plan", dict(plan_base))
        if not planner_busy_refusal(plan): break
        time.sleep(2)
    fb = coprefill_ctx_fallback(s, plan)
    if fb is not None:
        fallback_ctx, best_ctx, saved_ctx, why_mem = fb
        if fallback_ctx < best_ctx:
            target_desc = (
                f"ctx {gate_reach.fmt_ctx(fallback_ctx)} ({fallback_ctx}, "
                f"capped from bestFitCtx {gate_reach.fmt_ctx(best_ctx)} ({best_ctx}))"
            )
        else:
            target_desc = f"bestFitCtx {gate_reach.fmt_ctx(fallback_ctx)} ({fallback_ctx})"
        print(
            f"{mid} as co-prefill: saved ctx {gate_reach.fmt_ctx(saved_ctx)} ({saved_ctx}) exceeded memory ceiling ({why_mem}); "
            f"retrying with {target_desc}",
            flush=True,
        )
        for _ in range(30):
            s, plan = call("127.0.0.1", "/plan", {**plan_base, "ctx": fallback_ctx})
            if not planner_busy_refusal(plan): break
            time.sleep(2)
    else:
        lh = coprefill_low_headroom_ctx(s, plan)
        if lh is not None:
            fallback_ctx, saved_ctx, headroom = lh
            gib = 1024 ** 3
            print(
                f"{mid} as co-prefill: saved ctx {gate_reach.fmt_ctx(saved_ctx)} ({saved_ctx}) leaves only "
                f"{headroom / gib:.2f} GiB under leader ceiling (need >= "
                f"{COPREFILL_MIN_CHECKPOINT_HEADROOM_BYTES / gib:.0f} GiB for KV checkpoint cache); "
                f"retrying with ctx {gate_reach.fmt_ctx(fallback_ctx)} ({fallback_ctx})",
                flush=True,
            )
            for _ in range(30):
                s, plan = call("127.0.0.1", "/plan", {**plan_base, "ctx": fallback_ctx})
                if not planner_busy_refusal(plan): break
                time.sleep(2)
    if s != 200 or not isinstance(plan, dict) or not plan.get("body"):
        said = plan.get("refusal") if isinstance(plan, dict) else str(plan)[:200]
        return None, f"the planner gave no co-prefill launch (HTTP {s}): {said}"
    if plan.get("refusal"): return None, f"the planner refused co-prefill: {plan['refusal']}"
    lead, row = peer_by_node(plan.get("leader"))
    if not lead: return None, f"the plan's leader {plan.get('leader')} is not among this Mac's peers"
    body = {"modelId": mid, **plan["body"]}
    workers = body.get("workers") or []
    if not workers: return None, "the co-prefill plan named no helper worker"
    helper_layers = ",".join(w.get("layers", "?") for w in workers)
    helper_hosts = []
    for w in workers:
        hh, _ = peer_by_node(w.get("node"))
        if not hh: hh = w.get("host")
        if hh and hh not in helper_hosts: helper_hosts.append(hh)
    before_lead = log_text(lead).splitlines()
    s, d = launch_with_sender(lead, row, body, plan)
    if s not in (200, 202): return None, f"the launch (helper {helper_layers}) was refused, HTTP {s}: {str(d)[:300]}"
    if wait(lead, SERVING, 1200) not in SERVING: return None, f"the launch (helper {helper_layers}) did not serve"
    for helper_host in helper_hosts:
        deadline = time.time() + 30
        hst = est = None
        while True:
            _, inst = call(helper_host, "/instance")
            eng = (inst.get("engine") or {}) if isinstance(inst, dict) else {}
            hst = inst.get("state") if isinstance(inst, dict) else None
            est = eng.get("state")
            if hst in SERVING or est in ("seated", "serving", "serving_alone"): break
            if hst in ("failed", "off") or est in ("failed", "exited") or time.time() >= deadline:
                return None, f"the co-prefill helper on {helper_host} did not seat (state={hst}, engine={est})"
            time.sleep(0.5)
    return (lead, helper_layers, before_lead), None


def pipeline_launch(mid):
    for _ in range(30):
        s, plan = call("127.0.0.1", "/plan", {"model": mid, "placement": "pipeline", "mode": "pipeline"})
        if not planner_busy_refusal(plan): break
        time.sleep(2)
    streamed = False
    if pipeline_memory_refusal(s, plan):
        why_mem = plan.get("refusal") or "resident pipeline exceeded memory ceiling"
        print(
            f"{mid} as a pipeline: resident pipeline exceeded memory ceiling ({why_mem}); "
            f"retrying with SSD streaming (streamRun=true)",
            flush=True,
        )
        streamed = True
        for _ in range(30):
            s, plan = call("127.0.0.1", "/plan", {"model": mid, "placement": "pipeline", "mode": "pipeline", "streamRun": True})
            if not planner_busy_refusal(plan): break
            time.sleep(2)
    kind = "streamed pipeline" if streamed else "pipeline"
    if s != 200 or not isinstance(plan, dict) or not plan.get("body"):
        said = plan.get("refusal") if isinstance(plan, dict) else str(plan)[:200]
        return None, f"the planner gave no {kind} launch (HTTP {s}): {said}"
    if plan.get("refusal"): return None, f"the planner refused a {kind}: {plan['refusal']}"
    lead, row = peer_by_node(plan.get("leader"))
    if not lead: return None, f"the plan's leader {plan.get('leader')} is not among this Mac's peers"
    body = {"modelId": mid, **plan["body"]}
    streamed = streamed or bool(body.get("ssdStreaming")) or bool(plan.get("streams"))
    layers = " | ".join([body.get("layers", "?")] + [w.get("layers", "?") for w in body.get("workers", [])])
    s, d = launch_with_sender(lead, row, body, plan)
    if s not in (200, 202): return None, f"the launch ({layers}) was refused, HTTP {s}: {str(d)[:300]}"
    if wait(lead, SERVING, 1200) not in SERVING: return None, f"the launch ({layers}) did not serve"
    return (lead, layers, streamed), None


def worker_of(leader):
    for _ in range(18):
        s, d = call(leader, "/peers")
        others = [p for p in (d or {}).get("peers", []) if not p.get("self")] if isinstance(d, dict) else []
        w = next((p for p in others if (p.get("route") or {}).get("addr")), None)
        if w: return w
        time.sleep(5)
    raise SystemExit(f"{leader}: no peer with a measured route")


PINNED_ENV = {"muse": "DS4_MUSE_CURRENT_DATE=2026-10-25"}
TRACE = []
ENV_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=\S*")
SPEC_DRAFT = "Qwen3.5-0.8B-Q4_K_M.gguf"
SPEC_PREFILL_ARCHES = ("deepseek41", "qwen4exp", "glm5-next", "hy_v4_flash", "hy4")


def spec_draft(leader):
    s, d = call(leader, "/models/scan")
    files = (d or {}).get("files") or [] if isinstance(d, dict) else []
    drafts = [f.get("file") for f in files
              if f.get("file") and ((f.get("gguf") or {}).get("arch") or "").lower() == "qwen35"
              and (f.get("gguf") or {}).get("readable")]
    return SPEC_DRAFT if SPEC_DRAFT in drafts else (drafts[0] if drafts else "")


def pinned_env(mid):
    return " ".join(v for k, v in PINNED_ENV.items() if k in mid)


def trace_refuses(what):
    if TRACE: raise SystemExit(f"a trace (--env {' '.join(TRACE)}) writes no {what}")


def entry_state(hosts, mid):
    out = {}
    for h in hosts:
        s, d = call(h, "/models")
        e = next((m for m in (d or {}).get("models", []) if m.get("id") == mid), None) if isinstance(d, dict) else None
        if e:
            out[h] = (
                e.get("specPrefill") is True,
                e.get("extraEnv") or "",
                e.get("specPrefillModel") or "",
                int(e.get("specPrefillDraftCtx") or 0),
                int(e.get("specPrefillMinBytes") or 0),
            )
    return out


def put_back(hosts, mid, was):
    not_back = []
    for h in hosts:
        if h not in was: continue
        for attempt in range(PUT_BACK_TRIES):
            if attempt: time.sleep(5)
            s, d = call(h, "/models")
            e = next((m for m in (d or {}).get("models", []) if m.get("id") == mid), None) if isinstance(d, dict) else None
            if not e: continue
            body = {k: e[k] for k in SETTINGS if e.get(k) is not None}
            body.update({
                "id": mid,
                "specPrefill": was[h][0],
                "extraEnv": was[h][1],
                "specPrefillModel": was[h][2],
                "specPrefillDraftCtx": was[h][3],
                "specPrefillMinBytes": was[h][4],
            })
            if call(h, "/models", body)[0] == 200 and entry_state([h], mid).get(h) == was[h]: break
        else:
            not_back.append(h)
    return not_back


def settings(hosts, mid, spec, run=True, spec_keys=None):
    for h in hosts:
        s, d = call(h, "/models")
        e = next((m for m in (d or {}).get("models", []) if m.get("id") == mid), None) if isinstance(d, dict) else None
        if not e: raise SystemExit(f"{h}: no model {mid}")
        body = {k: e[k] for k in SETTINGS if e.get(k) is not None}
        body.update({"id": mid, "specPrefill": spec, "extraEnv": " ".join(filter(None, [pinned_env(mid), *TRACE])) if run else ""})
        if spec_keys: body.update(spec_keys)
        s, _ = call(h, "/models", body)
        if s != 200: raise SystemExit(f"{h}: saving {mid}'s settings answered HTTP {s}")


def launch(leader, mid, pair, split=None, ctx=None):
    LAST_LAUNCH_RESULT.update({"status": 0, "answer": None, "worker_node": None})
    if pair:
        w = worker_of(leader)
        LAST_LAUNCH_RESULT["worker_node"] = w.get("nodeId")
        worker = {"host": w["route"]["addr"], "port": w.get("port", jucee_port()), "node": w.get("nodeId"),
                  "modelId": mid, "role": "worker", "tensorParallel": True, "transport": "auto"}
        body = {"modelId": mid, "role": "coordinator", "coordinator": "", "listen": "0.0.0.0 9911",
                "tensorParallel": True, "transport": "auto", "tpWorkers": 2, "workers": [worker]}
        body.update({k: v for k, v in (split or {}).items() if v})
    else:
        body = {"modelId": mid}
    if ctx is not None:
        body["ctx"] = str(int(ctx))
    status, answer = call(leader, "/instance", body)
    LAST_LAUNCH_RESULT.update({"status": status, "answer": answer})
    if status != 202 and status != 200:
        print(f"  {leader}: the launch was refused, HTTP {status}: {str(answer)[:300]}")
        return False
    return wait(leader, SERVING, 1200) in SERVING and loaded_model(leader) == mid


def loaded_model(host):
    s, d = call(host, "/instance")
    return d.get("modelId") if isinstance(d, dict) and d.get("state") not in ("off", "failed", None) else None


def stop(hosts, mid):
    ours = [h for h in hosts if loaded_model(h) == mid]
    for h in ours: call(h, "/instance", {"by": "long-path-gate"}, "DELETE")
    for h in ours: wait(h, ("off",), 300)


def cleanup_worker_slices(leader, worker_hosts, model_ids=None):
    if os.environ.get("JUCEE_KEEP_WORKER_SLICES") == "1" or not leader or not worker_hosts:
        return 0
    s_lead, d_lead = call(leader, "/models", timeout=15)
    lead_models = (d_lead or {}).get("models") if s_lead == 200 and isinstance(d_lead, dict) else None
    if not isinstance(lead_models, list):
        return 0
    whole_by_id = {}
    for m in lead_models:
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        mfile = os.path.basename(str(m.get("model") or ""))
        if mid and mfile and m.get("onDisk") is True and not m.get("sliced"):
            whole_by_id[mid] = mfile
    if not whole_by_id:
        return 0
    wanted_ids = set(model_ids) if model_ids is not None else set(whole_by_id)
    wanted_whole = {mid: whole_by_id[mid] for mid in wanted_ids if mid in whole_by_id}
    if not wanted_whole:
        return 0
    wanted_files = set(wanted_whole.values())
    cleaned = 0
    for wh in dict.fromkeys(worker_hosts):
        if not wh or wh == leader:
            continue
        s_wm, d_wm = call(wh, "/models", timeout=15)
        w_models = (d_wm or {}).get("models") if s_wm == 200 and isinstance(d_wm, dict) else []
        worker_whole_files = {
            os.path.basename(str(m.get("model") or ""))
            for m in (w_models if isinstance(w_models, list) else ())
            if isinstance(m, dict) and m.get("onDisk") is True and not m.get("sliced")
        }
        s_sl, d_sl = call(wh, "/models/slices", timeout=15)
        slices = (d_sl or {}).get("slices") if s_sl == 200 and isinstance(d_sl, dict) else None
        if not isinstance(slices, list):
            continue
        for sl in slices:
            if not isinstance(sl, dict) or sl.get("onlyCopy"):
                continue
            sl_file = sl.get("model")
            sl_id = sl.get("modelId")
            if not isinstance(sl_file, str) or not sl_file or sl_file in worker_whole_files:
                continue
            if sl_id:
                if sl_id not in wanted_whole or wanted_whole[sl_id] != sl_file:
                    continue
            elif sl_file not in wanted_files:
                continue
            if sl.get("inUse"):
                wait(wh, ("off", "failed"), 30)
            ds, _ = call(wh, f"/models/slices?model={urllib.parse.quote(sl_file, safe='')}",
                         method="DELETE", timeout=60)
            if ds == 200:
                gib = float(sl.get("bytes") or 0) / (1024 ** 3)
                print(f"{wh}: cleaned worker slice {sl_file} ({gib:.1f} GiB)", flush=True)
                cleaned += 1
    return cleaned


def load_refs(path):
    if not os.path.exists(path): return {}
    with open(path) as f: refs = json.load(f)
    if not isinstance(refs, dict): raise ValueError("it does not hold an object")
    return refs


def save_refs(path, refs):
    trace_refuses("reference")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "w") as f:
        json.dump(refs, f, indent=1)
    os.replace(path + ".new", path)


def record_pass(key, mid, builds):
    trace_refuses("pass")
    gate_reach.record_pass(key, mid, builds)


def flag_failures(flag, text):
    trace_refuses("failure flag")
    os.makedirs(os.path.dirname(flag), exist_ok=True)
    with open(flag, "a") as f: f.write(text)


STOP_REQUEST = {"deferred": False, "seen": False}


def terminated(*_):
    if STOP_REQUEST["deferred"]:
        STOP_REQUEST["seen"] = True
        return
    sys.exit("stopped by SIGTERM")


def body(mid, first, **kw):
    nonce = f"Request {first}."
    return {"model": mid, "messages": [{"role": "user", "content": nonce + "\n" + open(PROMPT).read() + QUESTION}],
            "thinking": False, **kw}


DEFAULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "supervisor", "defaults.tsv")


def drafter_default(arch, mode):
    try:
        with open(DEFAULTS) as f:
            for l in f:
                if l.startswith("#") or not l.strip(): continue
                c = l.rstrip("\n").split("\t")
                if len(c) >= 7 and c[0] == "drafter" and c[1] == arch and c[2] == mode:
                    return c[3] == "yes", c[4], c[5], c[6]
    except OSError:
        pass
    return None


def drafter_flag(desc, line):
    if "--dflash" in desc or "DFlash" in line or "DFly2" in line:
        return "--dflash"
    if "--dspark" in desc or "DSpark" in desc or "DSpark" in line:
        return "--dspark"
    return None


def last_launch(host):
    s, d = call(host, "/instance")
    launch = (d or {}).get("lastLaunch") if isinstance(d, dict) else None
    return [w for w in launch if isinstance(w, str)] if isinstance(launch, list) else []


def log_text(host):
    s, d = call(host, "/logs")
    return d.get("text", "") if isinstance(d, dict) and isinstance(d.get("text"), str) else ""


def arch_of(host, mid):
    s, d = call(host, "/models")
    e = next((m for m in (d or {}).get("models", []) if m.get("id") == mid), None) if isinstance(d, dict) else None
    return ((e or {}).get("gguf") or {}).get("arch") or ""


LONGEST_SHARE_OF_BOUND = 0.25
AT_GATES_SPREAD_POINTS = None
GATE_WAITS_POLL_S = 2.0


def gate_waits(host):
    s, d = call(host, "/state")
    link = ((d or {}).get("engine") or {}).get("tp") if isinstance(d, dict) else None
    gates = (link or {}).get("gates") if isinstance(link, dict) else None
    return gates if isinstance(gates, dict) else None


def gate_waits_check(failures, what, hosts, tokens):
    ranks, world, seen = {}, None, {}
    deadline = time.time() + GATE_WAITS_POLL_S
    while True:
        for h in hosts:
            g = gate_waits(h)
            if g:
                seen[h] = g.get("tokens")
                if g.get("tokens") == tokens:
                    ranks[int(g["rank"])] = g
                    world = int(g["world"])
        if world and len(ranks) >= world:
            break
        if time.time() >= deadline:
            break
        time.sleep(0.1)
    if not world:
        detail = f" (expected {tokens} tokens, saw " + ", ".join(f"{h}={t}" for h, t in sorted(seen.items())) + ")" if seen else ""
        failures.append(f"{what}: no rank reported its gate waits for the prompt{detail}"); return
    missing = [r for r in range(world) if r not in ranks]
    if missing:
        detail = f" (expected {tokens} tokens, saw " + ", ".join(f"{h}={t}" for h, t in sorted(seen.items())) + ")" if seen else ""
        failures.append(f"{what}: rank {', '.join(map(str, missing))} reported no gate waits for the prompt{detail}"); return
    shares = {}
    for r in range(world):
        g = ranks[r]
        longest, bound, share = float(g["longestMs"]), int(g["boundMs"]), float(g["share"])
        shares[r] = share
        print(f"{what}: rank {r} of {world}: {g['gates']} gates, longest {longest:.1f} ms (layer {g['longestLayer']} "
              f"gate {g['longestGate']}), {share:.1f}% of the prefill at the gates", flush=True)
        if longest > LONGEST_SHARE_OF_BOUND * bound:
            failures.append(f"{what}: rank {r} waited {longest:.1f} ms at layer {g['longestLayer']} gate {g['longestGate']}, "
                            f"over {LONGEST_SHARE_OF_BOUND:.0%} of a gate's {bound} ms bound")
    spread = max(shares.values()) - min(shares.values())
    print(f"{what}: the ranks' time at the gates differs by {spread:.1f} points", flush=True)
    if AT_GATES_SPREAD_POINTS is not None and spread > AT_GATES_SPREAD_POINTS:
        failures.append(f"{what}: the ranks' time at the gates differs by {spread:.1f} points, over "
                        f"{AT_GATES_SPREAD_POINTS}: one rank waits on the other ({', '.join(f'rank {r} {s:.1f}%' for r, s in shares.items())})")


def drafter_check(failures, what, arch, mode, record, launch, streamed=False):
    row = drafter_default(arch, mode)
    if row is None:
        failures.append(f"{what}: supervisor/defaults.tsv has no drafter row for {arch} {mode}"); return
    want, desc, line, measured = row
    flag = drafter_flag(desc, line)
    words = launch or []
    if streamed and want and flag in ("--dflash", "--dspark") and flag not in words:
        print(f"{what}: SSD streaming omits external drafter ({flag}) by default ({arch} {mode})", flush=True)
        return
    loaded = (flag in words) if flag else True
    drafted = int(((record or {}).get("drafts") or {}).get("accepted") or 0) > 0
    if want and (not loaded or not drafted):
        need = f"{flag} in the launch and drafts kept" if flag else "drafts kept"
        failures.append(f"{what}: ran without its drafter; the defaults say {arch} drafts {mode} "
                        f"({need} expected; measured: {measured})")
    elif not want and (drafted or any(f in words for f in ("--dflash", "--dspark", "--mtp"))):
        failures.append(f"{what}: drafted, where the defaults say {arch} does not {mode} (measured: {measured})")
    else:
        print(f"{what}: the drafter as the defaults say ({arch} {mode}: {'drafts' if want else 'no drafter'})", flush=True)


def chat(leader, mid):
    t0 = time.time()
    s, d = call(leader, "/v1/chat/completions",
                body(mid, "200001", max_tokens=64, temperature=0, stream=False, prompt_cache=False),
                timeout=1800, headers={"X-Jucee-Timings": "1"})
    msg = ((d or {}).get("choices") or [{}])[0].get("message", {}) if isinstance(d, dict) else {}
    record = (d or {}).get("timings") if isinstance(d, dict) else None
    record = record if isinstance(record, dict) else {}
    prompt = record.get("prompt") or {}
    return (s, msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "",
            prompt.get("raw"), prompt.get("evaluated"), time.time() - t0, d, record)


SCORE_LINES = ("100001", "100002", "100003", "100004")


def score(leader, mid, continuation):
    each, last = [], None
    for first in SCORE_LINES:
        s, d = call(leader, "/v1/chat/completions", body(mid, first, score_continuation=continuation), timeout=1800)
        sc = (d or {}).get("score") if isinstance(d, dict) else None
        if s != 200 or not sc: return s, None, d
        each.append(sc); last = d
    mean = sum(x["mean_nll"] for x in each) / len(each)
    print("  the four first lines: " + " ".join(f"{x['mean_nll']:.5f}" for x in each), flush=True)
    return 200, {**each[0], "mean_nll": mean, "each": [x["mean_nll"] for x in each]}, last


def tolerance(ref):
    return 0.25 * ref


def answered(failures, what, s, text, reasoning, d):
    if s != 200: failures.append(f"{what}: the long chat request answered HTTP {s}: {json.dumps(d)[:200]}"); return False
    if not (text.strip() or reasoning.strip()): failures.append(f"{what}: the long chat request answered nothing"); return False
    return True


FOLLOWUP = "Name one function the code above defines, in one line."
FOLLOWUP_DECODE_FLOOR_MAX = 15.0
FOLLOWUP_DECODE_FLOOR_MIN = 5.0
FOLLOWUP_STREAMED_DECODE_FLOOR_MIN = 1.0
FOLLOWUP_DECODE_FLOOR_SHARE = 0.5


def followup_decode_floor(base_rate, streamed=False):
    floor_min = FOLLOWUP_STREAMED_DECODE_FLOOR_MIN if streamed else FOLLOWUP_DECODE_FLOOR_MIN
    if base_rate is None or float(base_rate) <= 0.0:
        return floor_min if streamed else FOLLOWUP_DECODE_FLOOR_MAX
    return max(floor_min,
               min(FOLLOWUP_DECODE_FLOOR_MAX, FOLLOWUP_DECODE_FLOOR_SHARE * float(base_rate)))


def followup(ask, text, what, failures, streamed=False):
    nonce = "300001"
    a = [{"role": "user", "content": f"Conversation {nonce}-A.\n" + text + QUESTION}]
    s, reply, thought, record_a = ask(a, 256)
    if s != 200 or not (reply.strip() or thought.strip()):
        failures.append(f"{what}, the follow-up: conversation A answered HTTP {s} with {len(reply)} chars of content "
                        f"and {len(thought)} of reasoning"); return
    s, _, _, _ = ask([{"role": "user", "content": f"Conversation {nonce}-B.\n" + text[: len(text) // 2] + QUESTION}], 64)
    if s != 200:
        failures.append(f"{what}, the follow-up: conversation B answered HTTP {s}"); return
    t0 = time.time()
    turn = {"role": "assistant", "content": reply}
    if thought: turn["reasoning_content"] = thought
    s, reply2, thought2, record = ask(a + [turn, {"role": "user", "content": FOLLOWUP}], 64)
    dt = time.time() - t0
    prompt = record.get("prompt") or {}
    cached, evaluated = prompt.get("cached"), prompt.get("evaluated")
    rate = (record.get("decode") or {}).get("tps")
    base_rate = ((record_a or {}).get("decode") or {}).get("tps")
    floor = followup_decode_floor(base_rate, streamed=streamed)
    print(f"{what}, the follow-up after another conversation: HTTP {s} in {dt:.1f}s, "
          + (f"prefilled {evaluated} tokens from {cached}" if evaluated is not None else "no prompt record")
          + (f", decoded at {rate:.1f} t/s" if rate else ""), flush=True)
    if s != 200 or not (reply2.strip() or thought2.strip()):
        failures.append(f"{what}, the follow-up: HTTP {s} with {len(reply2)} chars of content and {len(thought2)} of reasoning")
    elif cached is None or evaluated is None:
        failures.append(f"{what}, the follow-up: the request carried no prompt record")
    elif int(cached) == 0 or int(evaluated) > 256:
        failures.append(f"{what}, the follow-up prefilled {evaluated} tokens from {cached}: the first "
                        f"conversation's checkpoint did not come back")
    elif rate is not None and rate < floor:
        base_note = f" from {float(base_rate):.1f} t/s baseline" if base_rate is not None and float(base_rate) > 0.0 else ""
        failures.append(f"{what}, the follow-up decoded at {rate:.1f} t/s (under {floor:.1f} t/s floor{base_note}): "
                        f"something rebuilt the context inside the decode (a rewind past a stop token took ~8 s once)")
    return float(rate) if gate_reach.is_positive_finite(rate) else None


def hosts_peak_bw_gbs(hosts):
    if not hosts or isinstance(hosts, (str, bytes)):
        return None
    total = 0.0
    seen = set()
    for h in hosts:
        if not isinstance(h, str) or not h:
            return None
        try:
            s, d = call(h, "/supervisor")
            if s != 200 or not isinstance(d, dict):
                return None
            node = d.get("node")
            if not isinstance(node, dict):
                return None
            nid = node.get("nodeId")
            key = nid if isinstance(nid, str) and nid else h
            if key in seen:
                continue
            bw = gate_reach.chip_peak_bw_gbs(node.get("chipId"))
            if not bw:
                return None
            seen.add(key)
            total += bw
        except Exception:
            return None
    return total if total > 0.0 else None


def model_active_bytes(host, mid):
    try:
        s, d = call(host, "/models")
        if s != 200 or not isinstance(d, dict):
            return None
        models = d.get("models")
        if not isinstance(models, list):
            return None
        entry = next((m for m in models if isinstance(m, dict) and m.get("id") == mid), None)
        return gate_reach.active_weight_bytes_from_gguf(entry.get("gguf") if isinstance(entry, dict) else None)
    except Exception:
        return None


def tp_vs_single_warning(mid, tp_rate, single_rate):
    if not (gate_reach.is_positive_finite(tp_rate) and gate_reach.is_positive_finite(single_rate)):
        return ""
    if float(tp_rate) >= float(single_rate):
        return ""
    return (
        f"{mid}: WARNING: TP decode ({float(tp_rate):.1f} t/s) is {float(tp_rate) / float(single_rate):.2f}x "
        f"of single-Mac co-prefill decode ({float(single_rate):.1f} t/s)"
    )

def pipeline_check(hosts, mid, ref, failures):
    before_failures = len(failures)
    what = f"{mid} as a pipeline, the speculative prefill off"
    got, why = pipeline_launch(mid)
    if not got:
        failures.append(f"{what}: {why}"); stop(hosts, mid); return
    lead, layers, streamed = got if len(got) == 3 else (got[0], got[1], False)
    before_lead = log_text(lead).splitlines()
    kind = "streamed pipeline" if streamed else "pipeline"
    what = f"{mid} as a {kind} ({layers}), the speculative prefill off"
    s, text, reasoning, raw, ev, dt, d, record = chat(lead, mid)
    if streamed:
        drafter_check(failures, what, arch_of(lead, mid), "pipeline", record, last_launch(lead), True)
    else:
        drafter_check(failures, what, arch_of(lead, mid), "pipeline", record, last_launch(lead))
    print(f"{what}: chat HTTP {s} in {dt:.1f}s, prompt raw={raw} evaluated={ev}, "
          f"{len(text)} chars of content, {len(reasoning)} of reasoning", flush=True)
    if answered(failures, what, s, text, reasoning, d):
        if raw is None: failures.append(f"{what}: the request carried no prompt record")
        elif ev < 0.95 * raw: failures.append(f"{what}: the target evaluated {ev} of the prompt's {raw} tokens")
    cont = ref.get("continuation")
    if ref.get("pairOnly") or not cont:
        print(f"{what}: no machine alone holds it, so no score is read", flush=True)
    else:
        s2, sc, d2 = score(lead, mid, cont)
        if s2 != 200 or not sc:
            failures.append(f"{what}: the score request answered HTTP {s2}: {json.dumps(d2)[:200]}")
        else:
            got_nll, alone = sc["mean_nll"], ref["nll_alone"]
            anchor = ref.get("nll_anchor", alone)
            print(f"{what}: score {got_nll:.5f} against {alone:.5f} alone (tolerance {tolerance(alone):.3f}), "
                  f"anchor {anchor:.5f} (fault line {tolerance(anchor):.3f})", flush=True)
            if abs(got_nll - alone) > tolerance(alone):
                failures.append(f"{what}: score {got_nll:.5f} against {alone:.5f} alone (tolerance {tolerance(alone):.3f})")
            if abs(got_nll - anchor) > tolerance(anchor):
                failures.append(f"{what}: score {got_nll:.5f} is more than 25% from its anchor, a broken long path: "
                                f"its anchor {anchor:.5f} ({tolerance(anchor):.3f})")
    def ask(messages, n):
        s, d = call(lead, "/v1/chat/completions", {"model": mid, "messages": messages, "thinking": False,
                    "max_tokens": n, "temperature": 0, "stream": False}, timeout=1800,
                    headers={"X-Jucee-Timings": "1"})
        msg = ((d or {}).get("choices") or [{}])[0].get("message", {}) if isinstance(d, dict) else {}
        record = (d or {}).get("timings") if isinstance(d, dict) else None
        return (s, msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "",
                record if isinstance(record, dict) else {})
    if streamed:
        followup(ask, open(PROMPT).read(), what, failures, True)
    else:
        followup(ask, open(PROMPT).read(), what, failures)
    after_lead = log_new(before_lead, log_text(lead).splitlines())
    rewind_rebuild_check(failures, what, lead, after_lead)
    annotate_pre_gpu_stalls(failures, before_failures, {lead: after_lead})
    stop(hosts, mid)


def coprefill_check(hosts, mid, ref, failures):
    before_failures = len(failures)
    arch = arch_of(hosts[0], mid)
    if ref.get("pairOnly") or arch not in COPREFILL_ARCHES:
        why = "pair-only" if ref.get("pairOnly") else (arch or "unknown arch")
        print(f"{mid} as co-prefill: {why}; does not apply", flush=True)
        return
    what = f"{mid} as co-prefill, the speculative prefill off"
    members = host_node_ids(hosts) if len(hosts) >= 2 else None
    got, why = coprefill_launch(mid, members=members) if members and len(members) >= 2 else coprefill_launch(mid)
    if not got:
        failures.append(f"{what}: {why}"); stop(hosts, mid); return
    lead, helper_layers, before_lead = got
    what = f"{mid} as co-prefill (helper {helper_layers}), the speculative prefill off"
    s, text, reasoning, raw, ev, dt, d, record = chat(lead, mid)
    new_lead = log_new(before_lead, log_text(lead).splitlines())
    drafter_check(failures, what, arch_of(lead, mid), "alone", record, last_launch(lead))
    print(f"{what}: chat HTTP {s} in {dt:.1f}s, prompt raw={raw} evaluated={ev}, "
          f"{len(text)} chars of content, {len(reasoning)} of reasoning", flush=True)
    if answered(failures, what, s, text, reasoning, d):
        if raw is None: failures.append(f"{what}: the request carried no prompt record")
        elif ev < 0.95 * raw: failures.append(f"{what}: the target evaluated {ev} of the prompt's {raw} tokens")
    dropped = coprefill_dropped(new_lead)
    chunks = [m for l in new_lead if (m := COPREFILL_CHUNKS.search(l)) and int(m.group(1)) > 0]
    if dropped:
        failures.append(f"{what}: {dropped[-1].strip()}")
    elif not chunks:
        failures.append(f"{what}: no co-prefill chunk line in the leader's log, so the helper did not run")
    else:
        m = chunks[-1]
        print(f"{what}: {m.group(1)} chunks, helper {m.group(5)} {m.group(4)} ms/chunk, "
              f"leader {m.group(7)} {m.group(6)} ms/chunk", flush=True)
    cont = ref.get("continuation")
    if not cont:
        failures.append(f"{mid}: no stored continuation (run `long-path-gate.py refs {mid}`)")
    else:
        s2, sc, d2 = score(lead, mid, cont)
        if s2 != 200 or not sc:
            failures.append(f"{what}: the score request answered HTTP {s2}: {json.dumps(d2)[:200]}")
        else:
            got_nll, alone = sc["mean_nll"], ref["nll_alone"]
            anchor = ref.get("nll_anchor", alone)
            print(f"{what}: score {got_nll:.5f} against {alone:.5f} alone (tolerance {tolerance(alone):.3f}), "
                  f"anchor {anchor:.5f} (fault line {tolerance(anchor):.3f})", flush=True)
            if abs(got_nll - alone) > tolerance(alone):
                failures.append(f"{what}: score {got_nll:.5f} against {alone:.5f} alone (tolerance {tolerance(alone):.3f})")
            if abs(got_nll - anchor) > tolerance(anchor):
                failures.append(f"{what}: score {got_nll:.5f} is more than 25% from its anchor, a broken long path: "
                                f"its anchor {anchor:.5f} ({tolerance(anchor):.3f})")
        after_score = log_new(before_lead, log_text(lead).splitlines())
        if not dropped:
            dropped = coprefill_dropped(after_score)
            if dropped:
                failures.append(f"{what}: {dropped[-1].strip()}")
    def ask(messages, n):
        s, d = call(lead, "/v1/chat/completions", {"model": mid, "messages": messages, "thinking": False,
                    "max_tokens": n, "temperature": 0, "stream": False}, timeout=1800,
                    headers={"X-Jucee-Timings": "1"})
        msg = ((d or {}).get("choices") or [{}])[0].get("message", {}) if isinstance(d, dict) else {}
        record = (d or {}).get("timings") if isinstance(d, dict) else None
        return (s, msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "",
                record if isinstance(record, dict) else {})
    coprefill_rate = followup(ask, open(PROMPT).read(), what, failures)
    after_followup = log_new(before_lead, log_text(lead).splitlines())
    rewind_rebuild_check(failures, what, lead, after_followup)
    if not dropped:
        dropped = coprefill_dropped(after_followup)
        if dropped:
            failures.append(f"{what}: {dropped[-1].strip()}")
    annotate_pre_gpu_stalls(failures, before_failures, {lead: after_followup})
    stop(hosts, mid)
    return coprefill_rate


def model(mode, leader, hosts, mid, refs, refs_path, failures):
    pair = mode == "check"
    where = "the pair" if pair else "the leading machine alone"
    what = f"{mid} on {where}, the speculative prefill off"
    ref = refs.get(mid, {})
    split = ref.get("pairSplit")
    settings(hosts, mid, False)
    before_failures = len(failures)
    before_logs = {h: log_text(h).splitlines() for h in (hosts if pair else [leader])}
    tp_rate = None
    with ExitStack() as stack:
        LAST_LAUNCH_RESULT.update({"status": 0, "answer": None, "worker_node": None})
        launched = launch(leader, mid, pair, split)
        if not launched and pair and ref.get("pairOnly") and tensor_memory_refusal(
            LAST_LAUNCH_RESULT["status"], LAST_LAUNCH_RESULT["answer"]
        ):
            worker_hosts = [h for h in hosts if h != leader]
            worker_nodes = {worker_hosts[0]: LAST_LAUNCH_RESULT["worker_node"]} if len(worker_hosts) == 1 and LAST_LAUNCH_RESULT.get("worker_node") else {}
            switched = stack.enter_context(
                temporary_memory_guard(worker_hosts, leader=leader, worker_nodes=worker_nodes, failures=failures, label=what)
            )
            if switched:
                print(
                    f"{what}: resident tensor refused on memory ceiling; retrying with worker memoryGuard=aggressive (will restore)",
                    flush=True,
                )
                LAST_LAUNCH_RESULT.update({"status": 0, "answer": None, "worker_node": None})
                launched = launch(leader, mid, pair, split)
            if not launched and tensor_memory_refusal(LAST_LAUNCH_RESULT["status"], LAST_LAUNCH_RESULT["answer"]):
                reg_ctx = model_ctx(leader, mid)
                if reg_ctx > PAIR_TENSOR_FALLBACK_CTX:
                    print(
                        f"{what}: resident tensor exceeds combined memory ceiling at ctx={reg_ctx}; "
                        f"retrying with launch ctx={PAIR_TENSOR_FALLBACK_CTX} (registered ctx={reg_ctx} unchanged)",
                        flush=True,
                    )
                    LAST_LAUNCH_RESULT.update({"status": 0, "answer": None, "worker_node": None})
                    launched = launch(leader, mid, pair, split, ctx=PAIR_TENSOR_FALLBACK_CTX)
        if not launched:
            failures.append(f"{what}: the launch did not serve"); stop(hosts, mid); return
        try:
            s, text, reasoning, raw, ev, dt, d, record = chat(leader, mid)
            drafter_check(failures, what, arch_of(leader, mid), "tensor" if pair else "alone", record, last_launch(leader))
            if pair: gate_waits_check(failures, what, hosts, record.get("prompt", {}).get("raw"))
            print(f"{what}: chat HTTP {s} in {dt:.1f}s, prompt raw={raw} evaluated={ev}, "
                  f"{len(text)} chars of content, {len(reasoning)} of reasoning", flush=True)
            if answered(failures, what, s, text, reasoning, d):
                if raw is None: failures.append(f"{what}: the request carried no prompt record")
                elif ev < 0.95 * raw: failures.append(f"{what}: the target evaluated {ev} of the prompt's {raw} tokens")
            cont = ref.get("continuation") or (None if pair else (text or reasoning))
            if pair and ref.get("pairOnly"):
                print(f"{what}: pair-only, no machine alone holds it, so no score is read; its gate waits, "
                      f"follow-up and decode are", flush=True)
            elif not cont:
                failures.append(f"{mid}: no stored continuation (run `long-path-gate.py refs {mid}`)")
            else:
                s2, sc, d2 = score(leader, mid, cont)
                if s2 != 200 or not sc:
                    failures.append(f"{what}: the score request answered HTTP {s2}: {json.dumps(d2)[:200]}")
                elif not pair:
                    got = sc["mean_nll"]
                    anchor = ref.get("nll_anchor", ref.get("nll_alone", got)) if ref.get("continuation") else got
                    print(f"{what}: score {got:.5f} nats a token over {sc['tokens']} tokens, "
                          f"anchor {anchor:.5f} (fault line {tolerance(anchor):.3f})", flush=True)
                    if abs(got - anchor) > tolerance(anchor):
                        failures.append(f"{what}: score {got:.5f} is more than 25% from its anchor, a broken long path: its anchor "
                                        f"{anchor:.5f} ({tolerance(anchor):.3f}); the previous score is kept")
                    else:
                        refs[mid] = {**ref, "continuation": cont, "nll_alone": got, "nll_anchor": anchor,
                                     "tokens": sc["tokens"], "spec_prefill": False,
                                     "made": ref.get("made") or time.strftime("%Y-%m-%d %H:%M"),
                                     "scored": time.strftime("%Y-%m-%d %H:%M"),
                                     "leader": machine_name(leader) or ref.get("leader")}
                        save_refs(refs_path, refs)
                elif ref.get("spec_prefill", True):
                    failures.append(f"{mid}: the stored score was made with the speculative prefill on (run refs again)")
                else:
                    got, alone = sc["mean_nll"], ref["nll_alone"]
                    anchor = ref.get("nll_anchor", alone)
                    print(f"{what}: score {got:.5f} against {alone:.5f} alone (tolerance {tolerance(alone):.3f}), "
                          f"anchor {anchor:.5f} (fault line {tolerance(anchor):.3f})", flush=True)
                    if abs(got - alone) > tolerance(alone):
                        failures.append(f"{what}: score {got:.5f} against {alone:.5f} alone (tolerance {tolerance(alone):.3f})")
                    if abs(got - anchor) > tolerance(anchor):
                        failures.append(f"{what}: score {got:.5f} is more than 25% from its anchor, a broken long path: its anchor "
                                        f"{anchor:.5f} ({tolerance(anchor):.3f})")
            if pair:
                def ask(messages, n):
                    s, d = call(leader, "/v1/chat/completions", {"model": mid, "messages": messages, "thinking": False,
                                "max_tokens": n, "temperature": 0, "stream": False}, timeout=1800,
                                headers={"X-Jucee-Timings": "1"})
                    msg = ((d or {}).get("choices") or [{}])[0].get("message", {}) if isinstance(d, dict) else {}
                    record = (d or {}).get("timings") if isinstance(d, dict) else None
                    return (s, msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "",
                            record if isinstance(record, dict) else {})
                tp_rate = followup(ask, open(PROMPT).read(), what, failures)
                if tp_rate:
                    label = "combined 1-tok BW" if len(hosts) > 1 else "1-tok BW"
                    roof = gate_reach.format_roofline_note(
                        tp_rate, model_active_bytes(leader, mid), hosts_peak_bw_gbs(hosts), label=label
                    )
                    if roof:
                        print(f"{what}{roof}", flush=True)
                new_logs = {h: log_new(before_logs.get(h, []), log_text(h).splitlines()) for h in hosts}
                pair_logs_check(failures, what, new_logs)
                annotate_pre_gpu_stalls(failures, before_failures, new_logs)
            else:
                new_logs = {leader: log_new(before_logs.get(leader, []), log_text(leader).splitlines())}
                annotate_pre_gpu_stalls(failures, before_failures, new_logs)
        finally:
            stop(hosts, mid)
    if not pair: return
    pipeline_check(hosts, mid, ref, failures)
    coprefill_rate = coprefill_check(hosts, mid, ref, failures)
    tp_warn = tp_vs_single_warning(mid, tp_rate, coprefill_rate)
    if tp_warn:
        print(tp_warn, flush=True)
    what = f"{mid} on {where}, the speculative prefill on"
    arch = arch_of(leader, mid)
    if arch not in SPEC_PREFILL_ARCHES:
        print(f"{what}: the scorer does not read this family's grammar ({arch or 'unknown'}), so the draft's launch does not apply", flush=True)
        return
    draft = spec_draft(leader)
    if not draft:
        failures.append(f"{what}: no readable qwen35 draft model on {leader}")
        return
    s, d = call(leader, "/models")
    e = next((m for m in (d or {}).get("models", []) if m.get("id") == mid), None) if isinstance(d, dict) else None
    ctx = int((e or {}).get("ctx") or 131072)
    settings(hosts, mid, True, spec_keys={
        "specPrefillModel": draft,
        "specPrefillDraftCtx": min(262144, ctx),
        "specPrefillMinBytes": 8192,
    })
    before_spec_failures = len(failures)
    before_spec_logs = {h: log_text(h).splitlines() for h in hosts}
    if not launch(leader, mid, pair, refs.get(mid, {}).get("pairSplit")):
        failures.append(f"{what}: the launch did not serve"); stop(hosts, mid); return
    s, text, reasoning, raw, ev, dt, d, record = chat(leader, mid)
    print(f"{what}: chat HTTP {s} in {dt:.1f}s, prompt raw={raw} evaluated={ev}, "
          f"{len(text)} chars of content, {len(reasoning)} of reasoning", flush=True)
    if answered(failures, what, s, text, reasoning, d):
        if raw is None: failures.append(f"{what}: the request carried no prompt record")
        elif ev > 0.6 * raw: failures.append(f"{what}: the draft did not compress the prompt (evaluated {ev} of {raw})")
    spec_new_logs = {h: log_new(before_spec_logs.get(h, []), log_text(h).splitlines()) for h in hosts}
    annotate_pre_gpu_stalls(failures, before_spec_failures, spec_new_logs)
    stop(hosts, mid)


def main(argv):
    opts = {"--leader": None, "--refs": "~/.jucee/long-path-gate.json", "--flag": "~/.jucee/LONG-GATE-FAILED",
            "--expect-build": ""}
    args, trace = [], []
    i = 0
    while i < len(argv):
        if argv[i] in opts and i + 1 < len(argv): opts[argv[i]] = argv[i + 1]; i += 2
        elif argv[i] == "--env" and i + 1 < len(argv) and ENV_WORD.fullmatch(argv[i + 1]): trace.append(argv[i + 1]); i += 2
        elif argv[i] == "--env": print("FAILED: --env takes one VAR=VALUE, no space in it; nothing launched"); return 2
        else: args.append(argv[i]); i += 1
    if not args or args[0] not in ("check", "refs", "pair-only"):
        print(__doc__); return 2
    mode, models = args[0], args[1:]
    if trace and mode != "check":
        print(f"FAILED: --env traces a check; {mode} writes references and a trace writes none; nothing launched")
        return 2
    TRACE[:] = trace
    if TRACE:
        print(f"long-path gate (check): a trace with {' '.join(TRACE)} in each launch's extraEnv, not a gate result: "
              f"it records no reference, no pass and no failure flag", flush=True)
    refs_path, flag = os.path.expanduser(opts["--refs"]), os.path.expanduser(opts["--flag"])
    try:
        refs = load_refs(refs_path)
    except (OSError, ValueError) as e:
        print(f"FAILED: {refs_path} cannot be read ({e}); nothing launched, and the file is left as it is"); return 1
    if mode == "pair-only":
        if not models: print("pair-only: name the models no machine holds alone"); return 2
        name = machine_name(opts["--leader"] or "127.0.0.1")
        if not name: print("pair-only: the leading machine did not say its name"); return 2
        for mid in models:
            refs[mid] = {**refs.get(mid, {}), "pairOnly": True, "leader": name,
                         "made": refs.get(mid, {}).get("made") or time.strftime("%Y-%m-%d %H:%M")}
            print(f"{mid}: pair-only, led from {name}", flush=True)
        save_refs(refs_path, refs)
        return 0
    if not models: models = sorted(refs) if mode == "check" else []
    if not models: print("no models: name them, or make their references first"); return 2
    if mode == "check" and len(models) > 1:
        change = gate_reach.change_of(gate_reach.REPO)
        if change:
            def safe_arch(mid):
                named = refs.get(mid, {}).get("leader")
                leader = opts["--leader"] or (host_named(named) if named else "127.0.0.1")
                return arch_of(leader, mid)
            models, moved = gate_reach.prioritize_models(models, safe_arch, change[0])
            if moved:
                print(f"long-path gate: running branch-touched model(s) first: {', '.join(moved)}", flush=True)
    failures, t_all, hosts = [], time.time(), []
    for mid in models:
        t0 = time.time()
        named = refs.get(mid, {}).get("leader")
        try:
            leader = opts["--leader"] or (host_named(named) if named else "127.0.0.1")
            hosts = [leader] + ([worker_of(leader)["route"]["addr"]] if mode == "check" else [])
        except SystemExit as e:
            failures.append(f"{mid}: {e}")
            break
        builds = gate_reach.builds_of(call, hosts)
        b_said = ", ".join(f"{k}={v}" for k, v in sorted((builds or {}).items()))
        print(f"{mid}: led from {leader}" + (f" ({named}, where its references were made)" if named and not opts["--leader"] else "")
              + (f" [{b_said}]" if b_said else ""),
              flush=True)
        if opts["--expect-build"]:
            bad = [f"{k}={v}" for k, v in sorted((builds or {}).items())
                   if not gate_reach.build_matches_expected(gate_reach.REPO, v, opts["--expect-build"])]
            if not builds or bad:
                failures.append(f"{mid}: build mismatch ({', '.join(bad) or 'unreadable'}), expected {opts['--expect-build']}")
                break
        clamped = [err for h in hosts for err in (gate_reach.gpu_clamped_error(call, h),) if err]
        if clamped:
            failures.append(f"{mid}: {'; '.join(clamped)}")
            break
        already = None if TRACE else gate_reach.passed_before(f"long-path {mode}", "long-path", mid, arch_of(leader, mid), builds)
        if already:
            print(f"{mid}: {already}; not run again", flush=True)
            continue
        busy = [f"{h} is {state(h)}" for h in hosts if state(h) not in ("off", "failed")]
        if busy:
            failures.append(f"{mid}: {'; '.join(busy)}; nothing launched and nothing stopped")
            break
        was, failed_before = entry_state(hosts, mid), len(failures)
        try:
            model(mode, leader, hosts, mid, refs, refs_path, failures)
        except (Exception, SystemExit) as e:
            failures.append(f"{mid}: {type(e).__name__}: {e}")
        finally:
            STOP_REQUEST["deferred"] = True
            stop(hosts, mid)
            for h in put_back(hosts, mid, was):
                failures.append(f"{mid}: {h}: its settings could not be put back")
            if mode == "check" and len(hosts) > 1:
                cleanup_worker_slices(leader, cluster_worker_hosts(leader, hosts), {mid})
            STOP_REQUEST["deferred"] = STOP_REQUEST["seen"]
            if STOP_REQUEST["seen"]: failures.append("stopped by SIGTERM")
        print(f"{mid}: {time.time() - t0:.0f}s", flush=True)
        if len(failures) == failed_before and not TRACE: record_pass(f"long-path {mode}", mid, builds)
        if failures:
            print(f"long-path gate: stopped at the first failure, {len(models) - models.index(mid) - 1} model(s) not run",
                  flush=True)
            break
    what = f"{mode}, a trace with {' '.join(TRACE)}" if TRACE else mode
    print(f"long-path gate ({what}): {time.time() - t_all:.0f}s, {len(failures)} failure(s)", flush=True)
    if failures:
        if TRACE:
            print("long-path gate: a trace, so no failure flag is written", flush=True)
        else:
            flag_failures(flag, time.strftime("%Y-%m-%d %H:%M ") + f"long-path gate ({mode}) failed:\n" +
                          "".join(f"  {x}\n" for x in failures))
        for x in failures: print("FAILED: " + x, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminated)
    sys.exit(main(sys.argv[1:]))

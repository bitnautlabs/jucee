#!/usr/bin/env python3
import argparse
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time

RESUME_RE = re.compile(
    r"resuming compressed live checkpoint on visible prefix share=(\d+) "
    r"stored=(\d+) live=(\d+)(?: kept=(\d+))? prompt=(\d+)")
DONE_RE = re.compile(r"chat ctx=(-?\d+)\.\.(-?\d+):(-?\d+).*? prompt done ([\d.]+)s")
COMPRESS_RE = re.compile(
    r"speculative prefill scope=(\S+) cached=(\d+) tokens=(\d+)->(\d+)")
FINISH_RE = re.compile(r" gen=(\d+) .*finish=(\w+)")
REWOUND_RE = re.compile(r"rewound live rows from (\d+) to (\d+), where they part")
NO_REWIND_RE = re.compile(r"could not rewind live rows from (\d+) to (\d+);")
KEPT_PAST_RE = re.compile(r"kept (\d+) live rows past the binding at (\d+)")
RESTORED_RE = re.compile(r"live rows part from the prompt at (\d+); "
                         r"restored the saved prefill frontier at (\d+)")
EVAL_RE = re.compile(r"prefill evaluated rows (\d+)\.\.(\d+)")
STALE_BINDING = "compressed checkpoint not resumed; the binding ends at row"
TIERS = (("visible-prefix", "resuming compressed live checkpoint on visible prefix"),
         ("reply-tail", "prefilled the re-rendered reply tail"),
         ("prompt-rewind", "rewound compressed checkpoint to its prompt boundary"),
         ("cache-hit", "kv cache hit"))
EXCEEDS = "speculative prefill cached prefix"
NOT_RESUMED = "compressed checkpoint not resumed"
LIVE_MISS = "live kv cache miss"

TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the repository and return its output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string",
                                       "description": "The command to run."}},
            "required": ["command"],
        },
    },
}]

SYSTEM = ("You are a coding agent working in a C repository. Investigate with "
          "the bash tool, one command per turn. Keep any prose to one short "
          "sentence.")

REPORT_LINE = ("static analysis report line {n}: the allocator reuses the arena "
               "only after the fence pointer is cleared; see the note about the "
               "deferred reclaim path in the scheduler, function reclaim_{n}. ")

TOOL_OUTPUTS = [
    "  4120 report.txt",
    "src/alloc.c:212:    if (arena->fence == NULL) reuse_arena(arena);\n"
    "src/alloc.c:340:    arena->fence = NULL; /* cleared before reclaim */",
    "src/sched.c:88:static void deferred_reclaim(struct arena *a) {\n"
    "src/sched.c:89:    if (a->fence) return;\n"
    "src/sched.c:90:    reclaim(a);",
    "commit 4be1c0a  sched: defer reclaim until the fence clears",
    "src/alloc.c: 612 lines\nsrc/sched.c: 301 lines",
]


class Engine:
    def __init__(self, args, log_path):
        self.args = args
        self.log_path = log_path
        self.proc = None

    def start(self):
        cmd = [self.args.server, "--model", os.path.expanduser(self.args.model),
               "--ctx", str(self.args.ctx), "--port", str(self.args.port),
               "--spec-prefill",
               "--spec-prefill-model", os.path.expanduser(self.args.draft),
               "--spec-prefill-draft-ctx", str(self.args.ctx),
               "--spec-prefill-min-bytes", "8192",
               "--kv-mem-cache", "4GB", "--kv-cache-reject-different-quant"]
        if self.args.mtp:
            cmd.append("--mtp")
        for extra in self.args.server_arg:
            cmd.extend(extra.split())
        self.log = open(self.log_path, "w", buffering=1)
        self.log.write("# " + " ".join(cmd) + "\n")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        deadline = time.time() + self.args.load_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"jucee-engine exited during load; see {self.log_path}")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=2)
                c.request("GET", "/v1/models")
                r = c.getresponse()
                body = r.read()
                if r.status == 200:
                    models = json.loads(body).get("data", [])
                    return models[0]["id"] if models else "default"
            except OSError:
                pass
            time.sleep(2)
        raise SystemExit("jucee-engine did not answer before the load timeout")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        if getattr(self, "log", None):
            self.log.close()

    def offset(self):
        return os.path.getsize(self.log_path)

    def segment(self, start):
        with open(self.log_path, "r", errors="replace") as f:
            f.seek(start)
            return f.read()


def post(port, body, timeout=900):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:400]!r}")
    return json.loads(data)


def post_and_hang_up(port, body, engine, start, timeout=300):
    payload = json.dumps(dict(body, stream=True)).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
              b"Content-Type: application/json\r\n"
              + f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
    deadline = time.time() + timeout
    while time.time() < deadline and "prefill chunk" not in engine.segment(start):
        time.sleep(0.2)
    s.close()
    size, quiet_since = engine.offset(), time.time()
    while time.time() < deadline and time.time() - quiet_since < 8.0:
        time.sleep(0.5)
        now = engine.offset()
        if now != size:
            size, quiet_since = now, time.time()


def parse(segment):
    out = {"resume": None, "exceeds": EXCEEDS in segment,
           "stale_binding": STALE_BINDING in segment,
           "eval_from": None, "eval_to": None,
           "past_binding": None,
           "not_resumed": NOT_RESUMED in segment, "live_miss": LIVE_MISS in segment,
           "compress": None, "prefill_s": None, "span": None,
           "gen": None, "finish": None}
    m = RESUME_RE.search(segment)
    if m:
        share, stored, live, kept, prompt = m.groups()
        out["resume"] = {"share": int(share), "stored": int(stored),
                         "live": int(live),
                         "kept": int(kept) if kept is not None else None,
                         "prompt_raw": int(prompt)}
    for kind, rx in (("rewound", REWOUND_RE), ("could not rewind", NO_REWIND_RE)):
        m = rx.search(segment)
        if m:
            out["past_binding"] = {"action": kind, "live": int(m.group(1)),
                                   "to": int(m.group(2))}
    m = KEPT_PAST_RE.search(segment)
    if m:
        out["past_binding"] = {"action": "kept", "rows": int(m.group(1)),
                               "binding": int(m.group(2))}
    m = RESTORED_RE.search(segment)
    if m:
        out["past_binding"] = {"action": "restored", "to": int(m.group(2))}
    out["tier"] = next((name for name, text in TIERS if text in segment), "none")
    evals = EVAL_RE.findall(segment)
    out["eval_from"] = int(evals[-1][0]) if evals else None
    out["eval_to"] = int(evals[-1][1]) if evals else None
    m = COMPRESS_RE.search(segment)
    if m:
        out["compress"] = {"scope": m.group(1), "cached": int(m.group(2)),
                           "raw": int(m.group(3)), "compressed": int(m.group(4))}
    dones = DONE_RE.findall(segment)
    if dones:
        a, b, n, secs = dones[-1]
        out["span"] = f"{a}..{b}:{n}"
        out["prefill_s"] = float(secs)
    fins = FINISH_RE.findall(segment)
    if fins:
        out["gen"], out["finish"] = int(fins[-1][0]), fins[-1][1]
    return out


class Run:
    def __init__(self, engine, model, port):
        self.engine, self.model, self.port = engine, model, port
        self.turns = []
        self.checks = []

    def turn(self, scenario, label, messages, tools=True, max_tokens=256):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": 0, "stream": False}
        if tools:
            body["tools"] = TOOLS
        start = self.engine.offset()
        t0 = time.time()
        resp = post(self.port, body)
        wall = time.time() - t0
        time.sleep(0.5)
        facts = parse(self.engine.segment(start))
        msg = resp["choices"][0]["message"]
        facts.update({"scenario": scenario, "label": label, "wall_s": round(wall, 3),
                      "finish_reason": resp["choices"][0].get("finish_reason")})
        self.turns.append(facts)
        print(f"[{scenario}] {label}: prefill={facts['prefill_s']}s span={facts['span']} "
              f"resume={facts['resume']} compress={facts['compress']} "
              f"finish={facts['finish_reason']}", flush=True)
        return msg, facts

    def check(self, name, ok, detail):
        self.checks.append({"check": name, "pass": bool(ok), "detail": detail})
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def assistant_echo(msg):
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("reasoning_content"):
        out["reasoning_content"] = msg["reasoning_content"]
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def continue_after(conv, msg, i):
    conv.append(assistant_echo(msg))
    calls = msg.get("tool_calls") or []
    if calls:
        for c in calls:
            conv.append({"role": "tool", "tool_call_id": c["id"],
                         "content": TOOL_OUTPUTS[i % len(TOOL_OUTPUTS)]})
    else:
        conv.append({"role": "user", "content": "Run the next command."})
    return bool(calls)


def span_start(facts):
    return int(facts["span"].split("..")[0]) if facts["span"] else None


def expected_start(facts):
    r, pb = facts["resume"], facts["past_binding"]
    if r is None:
        return span_start(facts)
    if r["kept"] is None:
        return None
    if pb is None:
        return r["kept"]
    if pb["action"] == "kept":
        return r["live"]
    if pb["action"] in ("rewound", "restored"):
        return pb["to"]
    return 0


def started_where_it_said(run, facts, name):
    want = expected_start(facts)
    run.check(f"{name}: the sync started where the engine said it would",
              want is not None and facts["eval_from"] == want,
              f"prefill evaluated rows {facts['eval_from']}..{facts['eval_to']}, "
              f"expected from {want}")


def resumed_fast(run, facts, base_s, name):
    r = facts["resume"]
    run.check(f"{name}: reused the live compressed rows",
              facts["tier"] in ("visible-prefix", "reply-tail", "prompt-rewind") and
              (facts["eval_from"] or 0) > 0,
              f"tier={facts['tier']} evaluated from {facts['eval_from']}")
    run.check(f"{name}: no 'cached prefix exceeds the prompt'", not facts["exceeds"],
              "the resume never hands spec prefill a prefix longer than the prompt")
    if r is not None:
        run.check(f"{name}: kept every live row (the reply stays)",
                  r["kept"] is not None and r["kept"] == r["live"],
                  f"kept={r['kept']} live={r['live']}")
    started_where_it_said(run, facts, name)
    limit = max(3.0, 0.2 * base_s)
    run.check(f"{name}: prefilled only the suffix",
              facts["prefill_s"] is not None and facts["prefill_s"] < limit,
              f"prompt done {facts['prefill_s']}s, limit {limit:.1f}s "
              f"(compressing turn {base_s:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="./jucee-engine")
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--server-arg", action="append", default=[],
                    help="extra jucee-engine flags, e.g. '--ssd-streaming'")
    ap.add_argument("--loop-turns", type=int, default=4)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "server.log")

    engine = Engine(args, log_path)
    model = engine.start()
    run = Run(engine, model, args.port)
    try:
        blob = "\n".join(REPORT_LINE.format(n=i) for i in range(260))
        conv = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content":
                 "Here is the static analysis report:\n" + blob +
                 "\n\nFind where the fence pointer is cleared. Start by running "
                 "`wc -l report.txt` with the bash tool."}]

        msg, first = run.turn("loop", "turn 1 (compresses)", conv)
        run.check("loop: the first turn was compressed",
                  first["compress"] is not None and
                  first["compress"]["compressed"] < first["compress"]["raw"],
                  f"compress={first['compress']}")
        base = first["prefill_s"] or 0.0
        called = continue_after(conv, msg, 0)
        run.check("loop: the model called a tool (the agent shape under test)",
                  called, f"finish_reason={first['finish_reason']}")
        for i in range(1, args.loop_turns + 1):
            msg, facts = run.turn("loop", f"turn {i + 1}", conv)
            resumed_fast(run, facts, base, f"loop turn {i + 1}")
            continue_after(conv, msg, i)

        side = conv + [{"role": "user", "content":
                        "Generate a five-word title for this conversation. "
                        "Reply with the title only."}]
        _, side_facts = run.turn("side", "title request", side, max_tokens=12)
        resumed_fast(run, side_facts, base, "side title request")
        msg, facts = run.turn("side", "next real turn", conv)
        r = facts["resume"]
        if r is not None:
            run.check("side next turn: resumed on the displaced frontier",
                      r["kept"] is not None and 0 < r["kept"] < r["live"],
                      f"resume line: {r}")
            pb = facts["past_binding"]
            run.check("side next turn: the engine says what it did with the title's rows",
                      pb is not None and
                      pb["action"] in ("rewound", "restored", "could not rewind"),
                      f"{pb}")
        run.check("side next turn: no 'cached prefix exceeds the prompt'",
                  not facts["exceeds"], "")
        started_where_it_said(run, facts, "side next turn")
        pb = facts["past_binding"]
        if pb and pb["action"] in ("rewound", "restored"):
            limit = max(3.0, 0.2 * base)
            run.check("side next turn: after the rewind, prefilled only the suffix",
                      facts["prefill_s"] is not None and facts["prefill_s"] < limit,
                      f"prompt done {facts['prefill_s']}s, limit {limit:.1f}s")
        continue_after(conv, msg, 7)

        big = "\n".join(REPORT_LINE.format(n=1000 + i) for i in range(400))
        conv_cancel = conv[:-1] + [dict(conv[-1], content=conv[-1]["content"] +
                                        "\n" + big)]
        body = {"model": model, "messages": conv_cancel, "max_tokens": 256,
                "temperature": 0, "tools": TOOLS}
        start = engine.offset()
        post_and_hang_up(args.port, body, engine, start)
        seg = engine.segment(start)
        cut = parse(seg)
        run.check("cancel: the client hung up before the prefill finished",
                  "prompt done" not in seg and "prefill chunk" in seg,
                  "a prefill chunk landed and no 'prompt done' followed")
        run.check("cancel: the cut-off turn itself resumed with every live row",
                  cut["resume"] is not None and
                  cut["resume"]["kept"] == cut["resume"]["live"],
                  f"resume line: {cut['resume']}")
        binding_end = cut["resume"]["kept"] if cut["resume"] else None
        msg, facts = run.turn("cancel", "retry", conv_cancel)
        r = facts["resume"]
        run.check("cancel retry: resumed on the binding, past which the cut-off rows sit",
                  r is not None and binding_end is not None and
                  r["kept"] == binding_end and r["live"] > binding_end,
                  f"kept={r and r['kept']} live={r and r['live']} binding={binding_end}")
        run.check("cancel retry: no 'cached prefix exceeds the prompt'",
                  not facts["exceeds"], "")
        pb = facts["past_binding"]
        run.check("cancel retry: the engine says what it did with the cut-off rows",
                  pb is not None, f"{pb}")
        started_where_it_said(run, facts, "cancel retry")
        if pb and pb["action"] in ("kept", "rewound"):
            run.check("cancel retry: did not rebuild the transcript from zero",
                      facts["span"] is not None and not facts["span"].startswith("0.."),
                      f"span={facts['span']} prefill={facts['prefill_s']}s")
    except Exception as exc:
        run.check("the run completed", False, f"{type(exc).__name__}: {exc}")
    finally:
        engine.stop()

    passed = all(c["pass"] for c in run.checks)
    report = {"model": args.model, "draft": args.draft, "server": args.server,
              "passed": passed, "turns": run.turns, "checks": run.checks}
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(f"# Compressed-checkpoint resume E2E: {'PASS' if passed else 'FAIL'}\n\n")
        f.write(f"- engine: `{args.server}`\n- model: `{args.model}`\n\n")
        f.write("| scenario | turn | tier | prefill s | span | live | kept | rows past binding | evaluated from | exceeds |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for t in run.turns:
            r = t["resume"] or {}
            pb = t["past_binding"]
            pbs = pb["action"] if pb else ""
            f.write(f"| {t['scenario']} | {t['label']} | {t['tier']} | {t['prefill_s']} | "
                    f"{t['span']} | {r.get('live', '')} | {r.get('kept', '')} | "
                    f"{pbs} | {'' if t['eval_from'] is None else t['eval_from']} | "
                    f"{'yes' if t['exceeds'] else ''} |\n")
        f.write("\n| check | result | detail |\n|---|---|---|\n")
        for c in run.checks:
            f.write(f"| {c['check']} | {'PASS' if c['pass'] else 'FAIL'} | "
                    f"{c['detail']} |\n")
    print(f"\n{'PASS' if passed else 'FAIL'}: report in {args.out}/report.md")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

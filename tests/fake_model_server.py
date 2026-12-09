#!/usr/bin/env python3
import hashlib
import itertools
import json
import os
import re
import signal
import socketserver
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class LocalThreadingHTTPServer(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def jd(obj):
    return json.dumps(obj, separators=(",", ":"))


class Handler(BaseHTTPRequestHandler):
    last_chat = None
    model = ""
    dashboard = None
    plain = False
    tokens = None
    token_delay = 0.0
    latency = 0.0
    decode_tps = 0.0
    chat_mode = "ok"
    request_ids = itertools.count(1)
    open_lock = threading.Lock()
    open_now = 0
    turns_said = False

    def log_message(self, fmt, *args):
        sys.stderr.write("fake-child: " + (fmt % args) + "\n")
        sys.stderr.flush()

    def _send(self, code, obj):
        if Handler.latency:
            time.sleep(Handler.latency)
        body = jd(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _static(self):
        rel = self.path.split("?", 1)[0].split("#", 1)[0]
        if rel in ("/", ""):
            rel = "/index.html"
        full = os.path.normpath(os.path.join(self.dashboard, rel.lstrip("/")))
        if not full.startswith(self.dashboard) or not os.path.isfile(full):
            return False
        types = {".html": "text/html", ".js": "text/javascript",
                 ".css": "text/css", ".json": "application/json",
                 ".svg": "image/svg+xml", ".ico": "image/x-icon"}
        with open(full, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", types.get(os.path.splitext(full)[1],
                                                   "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return True

    def do_GET(self):
        if self.dashboard and self._static():
            return
        if self.plain and self.path.startswith("/supervisor"):
            self._send(404, {"error": {"message": "no such route"}})
            return
        if self.path.startswith("/health"):
            self._send(200, {"status": "ok", "marker": "fake-child"})
        elif self.path.startswith("/state") and os.environ.get("FAKE_NO_STATE"):
            self._send(404, {"error": {"message": "no state here"}})
        elif self.path.startswith("/state"):
            self._send(200, {"seq": 1, "marker": "fake-child",
                             "lastChat": Handler.last_chat,
                             "engine": {"name": "ds4",
                                        "server": {"model": self.model}}})
        elif self.path.startswith("/events"):
            self._send(200, {"events": [], "marker": "fake-child"})
        elif self.path.startswith("/v1/models"):
            ids = [i for i in os.environ.get("FAKE_MODEL_IDS", "").split(",") if i]
            self._send(200, {"object": "list",
                             "data": [{"id": i, "object": "model"} for i in ids],
                             "marker": "fake-child"})
        elif self.path.startswith("/fake-use"):
            rid = "fake-use-%d" % next(Handler.request_ids)
            status_frame({"t": "request", "phase": "open", "record": {"id": rid, "kind": "chat"}})
            status_frame({"t": "request", "phase": "close",
                          "record": {"id": rid, "kind": "chat", "prompt": {"evaluated": 8},
                                     "decode": {"tokens": 1, "tps": 1.0, "seconds": 1.0}}})
            self._send(200, {"marker": "fake-child"})
        else:
            self._send(404, {"error": {"message": "no route"}})

    def do_HEAD(self):
        self.send_response(200 if self.path.startswith("/state") else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _chat_stream(self, request):
        tokens = Handler.tokens or ["fake", " child", " answered"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        for at, tok in enumerate(tokens, 1):
            frame = {"id": "chatcmpl-fake", "object": "chat.completion.chunk",
                     "model": self.model,
                     "choices": [{"index": 0, "delta": {"content": tok},
                                  "finish_reason": None}]}
            self.wfile.write(("data: " + jd(frame) + "\n\n").encode())
            self.wfile.flush()
            progress(decode_tokens=at)
            if Handler.token_delay:
                time.sleep(Handler.token_delay)
        last = {"id": "chatcmpl-fake", "object": "chat.completion.chunk",
                "model": self.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        self.wfile.write(("data: " + jd(last) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _score_engine(self, request):
        say = lambda line: (sys.stderr.write("ds4-server: " + line + "\n"), sys.stderr.flush())
        refuse = os.environ.get("FAKE_SCORE_REFUSE_FILE")
        if refuse and os.path.exists(refuse):
            self._send(500, {"error": {"message": "fake engine: logits unavailable at continuation token 0"}})
            return
        text = "".join(m.get("content") or "" for m in request.get("messages") or []
                       if isinstance(m, dict) and isinstance(m.get("content"), str))
        prompt = len(text) // 4 + 12
        piece_pattern = r"\S+\s*|\s+"
        pieces = re.findall(piece_pattern, request["score_continuation"])
        evidence = {}
        witness = os.environ.get("FAKE_SCORE_WITNESS_FILE")
        if witness and os.path.exists(witness):
            def token_hash(tokens):
                ids = (zlib.crc32(token.encode()) for token in tokens)
                return hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()

            prompt_pieces = re.findall(piece_pattern, text)
            prompt = len(prompt_pieces)
            evidence = {"prompt_ids_sha256": token_hash(prompt_pieces), "continuation_ids_sha256": token_hash(pieces)}
        lps = ["%.6f" % -(((len(t) * 37 + i * 11) % 97) / 40.0 + 0.003125) for i, t in enumerate(pieces)]
        nll = -sum(float(v) for v in lps)
        if os.environ.get("FAKE_PROMPTS_LOG"):
            trace = {"head": text.split("\n", 1)[0], "promptCache": request.get("prompt_cache"),
                     "score": True, "stream": request.get("stream"),
                     "temperature": request.get("temperature"),
                     "thinking": request.get("thinking", "absent"),
                     "scorePromptDate": request.get("score_prompt_date"),
                     "effort": request.get("reasoning_effort"), "prompt": text,
                     "continuation": request["score_continuation"], "lp": ",".join(lps)}
            if evidence:
                trace.update(request=request, evidence=evidence)
            with open(os.environ["FAKE_PROMPTS_LOG"], "a") as f:
                f.write(jd(trace) + "\n")
        say("score ctx=0..%d:%d continuation=%d tokens nll=%.4f mean=%.4f prefill=0.010s total=0.020s"
            % (prompt, prompt, len(lps), nll, nll / len(lps)))
        content = ",".join('{"token":%s,"logprob":%s}' % (jd(t), v) for t, v in zip(pieces, lps))
        date_field = ""
        if "score_prompt_date" in request:
            date_field = (r',"prompt_dat\u0065":"2026\u002d10-19","prompt_dat\u0065'
                          + r'\u0078' * 65 + '":{"nested":[1,true,null,"yes"]}')
            override = os.environ.get("FAKE_SCORE_DATE_FILE")
            if override and os.path.exists(override):
                with open(override) as f:
                    date_field = f.read()
        hashes = "".join(",%s:%s" % (jd(k), jd(v)) for k, v in evidence.items())
        body = ('{"id":"chatcmpl-fake","object":"chat.completion","created":0,"model":%s,'
                '"choices":[{"index":0,"message":{"role":"assistant","content":%s},'
                '"logprobs":{"content":[%s]},"finish_reason":"length"}],'
                '"usage":{"prompt_tokens":%d,"completion_tokens":%d},'
                '"score":{"tokens":%d,"nll":%.6f,"mean_nll":%.6f%s%s}}\n'
                % (jd(self.model), jd(request["score_continuation"]), content, prompt, len(lps),
                   len(lps), nll, nll / len(lps), date_field, hashes)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _prompt_tokens(request):
        text = "".join(m.get("content") or "" for m in request.get("messages") or []
                       if isinstance(m, dict) and isinstance(m.get("content"), str))
        if os.environ.get("FAKE_TOKENS_BY_WORDS"):
            return text, len(text.split()) + 12
        return text, len(text) // 4 + 12

    def _chat_engine(self, request):
        if request.get("score_continuation"):
            self._score_engine(request)
            return
        with Handler.open_lock:
            Handler.open_now += 1
            arrived = Handler.open_now
        try:
            answer = self._chat_engine_open(request, arrived)
        finally:
            with Handler.open_lock:
                Handler.open_now -= 1
        self._send(200, answer)

    def _decode_batches(self, gen, head):
        quiet = os.environ.get("FAKE_BATCH_QUIET_FILE")
        if quiet and os.path.exists(quiet):
            return
        session_log = os.environ.get("DS4_METAL_SESSION_BATCH_LOG")
        all_rows = os.environ.get("FAKE_BATCH_ROWS_HEAD")
        every = bool(all_rows) and all_rows in head
        for step in range(gen):
            count = Handler.open_now
            mixed_tail = not every and count >= 3 and step % 16 in (10, 14)
            rows = count - int(mixed_tail)
            ok = not mixed_tail or step % 16 != 14
            batch = bool(session_log) and rows >= 2 and (every or step % 4 != 1)
            native = batch and (every or step % 2 == 0)
            legacy = native and not every and step % 4 == 0
            staged = batch and rows >= 4 and (every or step % 8 == 7)
            groups = int(batch) + int(staged)
            native_rows = rows if native else ((rows + 1) // 2 if staged else 0)
            if batch:
                first_rows = (rows + 1) // 2 if staged else rows
                second_rows = rows - first_rows
                if not os.environ.get("DS4_STATUS_FD"):
                    sys.stderr.write("ds4: Metal session batch rows=%d prefill_rows=0 family=deepseek native_ds41=0 "
                                     "native_glm53=0 native_qwen4=0 native_v4_rows=%d native_muse_rows=0 "
                                     "groups=%d first_group_rows=%d second_group_rows=%d native_rows=%d\n"
                                     % (rows, native_rows > 0, groups, first_rows, second_rows, native_rows))
                event = {"v": 1, "t": "sessionBatch", "backend": "Metal", "rows": rows,
                         "prefillRows": 0, "family": "deepseek", "groups": groups,
                         "firstGroupRows": first_rows, "secondGroupRows": second_rows}
                if not legacy:
                    event["nativeRows"] = native_rows
                status_frame(event)
            elif session_log and count >= 2 and not Handler.turns_said:
                Handler.turns_said = True
                sys.stderr.write("ds4: session batch takes turns: the family has no native session batch\n")
                status_frame({"v": 1, "t": "sessionTurns", "why": "the family has no native session batch"})
            tokens = count if ok else 0
            if not os.environ.get("DS4_STATUS_FD"):
                sys.stderr.write("ds4-server: decode batch count=%d slots=%s rows=%d drafted=%d tokens=%d "
                                 "elapsed=1.000 ms status=%s native_rows=%d\n"
                                 % (count, ",".join(str(i) for i in range(count)), rows, count - rows,
                                    tokens, "ok" if ok else "error", native_rows))
            event = {"v": 1, "t": "decodeBatch", "count": count, "rows": rows, "tokens": tokens,
                     "elapsedMs": 10.0, "ok": int(ok)}
            if not legacy:
                event["nativeRows"] = native_rows
            status_frame(event)
            if os.environ.get("FAKE_BATCH_LOG"):
                with open(os.environ["FAKE_BATCH_LOG"], "a") as f:
                    f.write(jd({"count": count, "rows": rows, "ok": ok, "groups": groups,
                                "nativeRows": None if legacy else native_rows, "head": head}) + "\n")
        sys.stderr.flush()

    def _chat_engine_open(self, request, arrived):
        text, prompt = self._prompt_tokens(request)
        limit = int(request.get("max_tokens") or 16)
        gen = limit if request.get("ignore_eos") else min(limit, 5)
        prefill = 1000.0 + prompt / 10.0
        ttft = 0.050 + prompt * 0.00005
        rid = next(Handler.request_ids)
        ask_id = self.headers.get("X-Request-Id") or ""
        status_frame({"v": 1, "t": "request", "phase": "open", "record": {
            "v": 1, "kind": "chat", "id": ask_id,
            "prompt": {"raw": 0, "cached": 0, "evaluated": 0}, "ttftSeconds": 0.0,
            "prefill": {"tokens": 0, "seconds": 0.0, "tps": 0.0},
            "decode": {"tokens": 0, "seconds": 0.0, "tps": 0.0, "stepMs": 0.0},
            "drafts": {"kind": "none", "steps": 0, "proposed": 0, "accepted": 0, "cycles": 0},
            "batch": {"rows": 0, "count": 0, "path": "none"},
            "helper": {"layers": 0, "msPerChunk": 0, "leaderLayers": 0, "leaderMs": 0},
            "specPrefill": {"scope": "none", "tokens": 0, "seconds": 0, "tps": 0},
            "diskRowsWaitSeconds": 0, "finish": ""}})
        def human(line):
            if not os.environ.get("FAKE_REWORDED"):
                return line
            for word, other in (("chat", "converse"), ("ctx", "span"), ("prefill", "priming"),
                                ("gen", "produced"), ("finish", "done"), ("decoding chunk", "decode batch"),
                                ("TTFT(first generated token)", "first token after"),
                                ("t/s", "per second"), ("=", " "), ("avg", "mean")):
                line = line.replace(word, other)
            return "the engine says " + line
        say = lambda line: (sys.stderr.write("ds4-server: req=%d %s\n" % (rid, human(line))), sys.stderr.flush())
        if os.environ.get("FAKE_PROMPTS_LOG"):
            with open(os.environ["FAKE_PROMPTS_LOG"], "a") as f:
                f.write(jd({"head": text.split("\n", 1)[0], "promptCache": request.get("prompt_cache"), "chars": len(text),
                            "open": arrived, "sha": hashlib.sha1(text.encode()).hexdigest()[:16]}) + "\n")
        if request.get("prompt_cache") is False:
            say("chat prompt cache off for this request (prompt_cache=false): no prefix reused, no checkpoint stored")
        say("chat ctx=0..%d:%d prompt start" % (prompt, prompt))
        say("chat ctx=0..%d:%d prefill chunk %d/%d (100.0%%) chunk=0.00 t/s avg=%.2f t/s %.3fs"
            % (prompt, prompt, prompt, prompt, prefill, prompt / prefill))
        say("chat ctx=0..%d:%d TTFT(first generated token)=%.3fs | other=0.000s | prompt raw=%d evaluated=%d"
            " | disk rows waited=%.3fs" % (prompt, prompt, ttft, prompt, prompt, prompt * 0.00001))
        if os.environ.get("FAKE_HELPER"):
            hms, hlast, lms, lfirst, llast = os.environ["FAKE_HELPER"].split(",")
            sys.stderr.write("ds4: co-prefill: 4 chunks of up to 8192 rows in 5000.0 ms: the helper %s ms a chunk on "
                             "layers 0:%s, this machine %s ms a chunk on layers %s:%s; 900.0 ms waiting for the "
                             "helper, 10.0 ms taking its state; 250.0 MiB a chunk\n" % (hms, hlast, lms, lfirst, llast))
            sys.stderr.flush()
            status_frame({"v": 1, "t": "coprefill", "chunks": 4, "rows": 8192, "totalMs": 5000.0,
                          "helperMs": float(hms), "helperLayers": int(hlast) + 1,
                          "leaderMs": float(lms), "leaderLayers": int(llast) - int(lfirst) + 1})
        crowd = arrived
        if os.environ.get("DS4_SERVER_BATCH_LOG"):
            time.sleep(0.2)
            crowd = max(crowd, Handler.open_now)
            self._decode_batches(gen, text.split("\n", 1)[0])
        say("chat ctx=0..%d:%d gen=%d decoding chunk=42.50 t/s avg=42.50 t/s %.3fs"
            % (prompt, prompt, gen, gen / 42.5))
        if os.environ.get("FAKE_DRAFTS"):
            acc, prop, cyc = (int(x) for x in os.environ["FAKE_DRAFTS"].split(","))
            say("chat ctx=0..%d:%d drafts steps=%d accepted=%d cycles=%d proposed=%d"
                % (prompt, prompt, cyc, acc, cyc, prop))
        if Handler.decode_tps > 0:
            time.sleep(gen / Handler.decode_tps)
        say("chat ctx=0..%d:%d gen=%d finish=stop %.3fs" % (prompt, prompt, gen, ttft + gen / 42.5))
        time.sleep(float(os.environ.get("FAKE_CHAT_SECONDS", "0") or 0))
        crowd = max(crowd, Handler.open_now)
        hold = os.environ.get("FAKE_CROWD_HOLD_FILE")
        if hold and crowd > 1 and os.path.exists(hold):
            time.sleep(30)
        answer = os.environ.get("FAKE_ANSWER", "The answer is A.")
        differs = os.environ.get("FAKE_CROWD_DIFFERS")
        if differs and crowd > 1 and differs in text.split("\n", 1)[0]:
            answer = "The answer is B."
        drafts = (int(x) for x in (os.environ.get("FAKE_DRAFTS") or "0,0,0").split(","))
        acc, prop, cyc = drafts
        helper = (os.environ.get("FAKE_HELPER") or "0,0,0,0,0").split(",")
        hms, hlast, lms, lfirst, llast = helper
        record = {
            "v": 1, "kind": "chat", "id": ask_id,
            "prompt": {"raw": prompt, "cached": 0, "evaluated": prompt},
            "ttftSeconds": ttft,
            "prefill": {"tokens": prompt, "seconds": prompt / prefill, "tps": prefill},
            "decode": {"tokens": gen, "seconds": gen / 42.5, "tps": 42.5,
                       "stepMs": 1000.0 / 42.5},
            "drafts": {"kind": "none", "steps": cyc, "proposed": prop, "accepted": acc, "cycles": cyc},
            "batch": {"rows": 0, "count": 0, "path": "none"},
            "specPrefill": {"scope": "none", "tokens": 0, "seconds": 0, "tps": 0},
            "diskRowsWaitSeconds": prompt * 0.00001, "finish": "stop"}
        if not os.environ.get("FAKE_HELPER_SEPARATE"):
            record["helper"] = {
                "layers": int(hlast) + 1 if int(hlast) else 0, "msPerChunk": float(hms),
                "leaderLayers": int(llast) - int(lfirst) + 1 if int(llast) else 0,
                "leaderMs": float(lms)}
        status_frame({"v": 1, "t": "request", "phase": "close", "record": record})
        return {"id": "chatcmpl-fake", "object": "chat.completion", "model": self.model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": answer}}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": gen}}

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw or b"null")
        except ValueError:
            body = None
        Handler.last_chat = body
        if self.path.split("?")[0] == "/v1/tokenize" and Handler.chat_mode == "engine":
            self._send(200, {"n_prompt_tokens": self._prompt_tokens(body or {})[1]})
            return
        if self.path.split("?")[0] == "/v1/chat/completions":
            if Handler.chat_mode == "refuse":
                self._send(503, {"error": {"message": "fake-child refused"}})
                return
            if Handler.chat_mode == "plain":
                self._send(200, {"id": "chatcmpl-fake", "object": "chat.completion",
                                 "model": self.model,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant",
                                                          "content": "fake child answered"}}]})
                return
            if Handler.chat_mode == "engine":
                self._chat_engine(body or {})
                return
            if Handler.chat_mode == "empty":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            self._chat_stream(body)
            return
        self._send(200, {"marker": "fake-child", "echo": body,
                         "model": self.model})


STATUS_KIND = "single"
STATUS_WORK = 0


def status_frame(payload):
    fd = os.environ.get("DS4_STATUS_FD")
    if not fd:
        return
    msg = json.dumps(payload).encode()
    try:
        os.write(int(fd), len(msg).to_bytes(4, "big") + msg)
    except OSError:
        pass


def status(state):
    status_frame({"v": 1, "t": "state", "kind": STATUS_KIND, "state": state})


def progress(prefill_rows=0, decode_tokens=0):
    global STATUS_WORK
    STATUS_WORK += 1
    status_frame({"v": 1, "t": "progress", "work": STATUS_WORK,
                  "prefillRows": prefill_rows, "decodeTokens": decode_tokens})


def status_kind_of(argv):
    if "--tp-rank" in argv:
        return "tp-rank"
    if "--co-prefill-serve" in argv:
        return "helper"
    if "--role" in argv:
        return argv[argv.index("--role") + 1]
    return "single"


def main():
    global STATUS_KIND
    argv = sys.argv[1:]
    if "--port" not in argv:
        sys.stderr.write("fake-child: --port is required\n")
        return 2
    port = int(argv[argv.index("--port") + 1])
    STATUS_KIND = status_kind_of(argv)
    Handler.model = argv[argv.index("--model") + 1] if "--model" in argv else ""
    if "--fake-tokens" in argv:
        Handler.tokens = argv[argv.index("--fake-tokens") + 1].split("|")
    if "--fake-latency" in argv:
        Handler.latency = float(argv[argv.index("--fake-latency") + 1])
    if "--fake-delay" in argv:
        Handler.token_delay = float(argv[argv.index("--fake-delay") + 1])
    if "--fake-chat" in argv:
        Handler.chat_mode = argv[argv.index("--fake-chat") + 1]
    if "--fake-decode-tps" in argv:
        Handler.decode_tps = float(argv[argv.index("--fake-decode-tps") + 1])
    if "--dashboard-dir" in argv:
        Handler.dashboard = os.path.abspath(argv[argv.index("--dashboard-dir") + 1])
        Handler.plain = True
    sys.stderr.write("fake-child: starting on %d with %s\n" % (port, Handler.model))
    sys.stderr.flush()
    persist = float(os.environ.get("FAKE_TERM_PERSIST_SECONDS", "0") or 0)
    words = os.environ.get("FAKE_LOG_WORDS", "")
    persist_line = ("ds4-server: putting the cache away, slot=0, 9000 tokens\n"
                    if words == "other"
                    else "ds4-server: persisting resident KV cache before shutdown slot=0 tokens=9000\n")
    shutdown_line = ("fake-child: done\n" if words == "other"
                     else "fake-child: shutting down\n")
    def on_term(signum, frame):
        status("stopping")
        if persist > 0:
            sys.stderr.write(persist_line)
            sys.stderr.flush()
            time.sleep(persist)
        sys.stderr.write(shutdown_line)
        sys.stderr.flush()
        status("exited")
        sys.exit(0)
    argv_log = os.environ.get("FAKE_ARGV_LOG")
    if argv_log:
        with open(argv_log, "a") as out:
            out.write("\n".join(argv) + "\n.\n")
            out.flush()
    env_log = os.environ.get("FAKE_ENV_LOG")
    if env_log:
        with open(env_log, "a") as out:
            for key in sorted(os.environ):
                if key.startswith("DS4_"):
                    out.write("%s=%s\n" % (key, os.environ[key]))
            out.flush()
    server = LocalThreadingHTTPServer(("127.0.0.1", port), Handler, bind_and_activate=False)
    server.request_queue_size = 128
    server.server_bind()
    server.server_activate()
    if os.environ.get("FAKE_TERM_IGNORE"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGTERM, on_term)
    if STATUS_KIND == "helper":
        status("listening")
        status("seated")
    elif os.environ.get("FAKE_NO_ROUTE") == "1":
        status("connecting")
    else:
        status("serving")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())

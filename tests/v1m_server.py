#!/usr/bin/env python3
import json
import os
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


class LocalHTTPServer(HTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def argv_value(flag):
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
    return None


IDS = [x for x in (argv_value("--ids") or "").split(",") if x]
PORT = int(argv_value("--port") or "8123")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            self._send(200, {"status": "ok", "marker": "v1m-child"})
        elif path == "/v1/models":
            self._send(200, {"object": "list",
                             "data": [{"id": i, "object": "model",
                                       "name": "on " + i} for i in IDS]})
        else:
            self._send(404, {"error": {"message": "no route"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            asked = json.loads(self.rfile.read(length) or b"{}").get("model", "")
        except ValueError:
            asked = ""
        if self.path.split("?")[0] == "/v1/chat/completions":
            self._send(200, {"object": "chat.completion", "model": asked,
                             "served_by": ",".join(IDS)})
        else:
            self._send(404, {"error": {"message": "no route"}})

    def log_message(self, fmt, *args):
        pass


def status(state, kind):
    fd = os.environ.get("DS4_STATUS_FD")
    if not fd:
        return
    msg = json.dumps({"v": 1, "t": "state", "kind": kind, "state": state}).encode()
    try:
        os.write(int(fd), len(msg).to_bytes(4, "big") + msg)
    except OSError:
        pass


KIND = argv_value("--status-kind") or "single"


def status_then(spec):
    state, _, secs = spec.partition(":")
    try:
        time.sleep(float(secs or "1"))
    except ValueError:
        return
    status(state, KIND)


server = LocalHTTPServer(("127.0.0.1", PORT), Handler)
status(argv_value("--status-state") or "serving", KIND)
later = argv_value("--status-then")
if later:
    threading.Thread(target=status_then, args=(later,), daemon=True).start()
server.serve_forever()

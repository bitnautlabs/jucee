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

MODEL = {
    "id": "qwen3.8-flash-next",
    "object": "model",
    "created": 1767225600,
    "owned_by": "ds4.c",
    "name": "Qwen3.8 Flash Next",
    "context_length": 163840,
}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/") or "/"
        if path == "/v1/models":
            self._send(200, {"object": "list", "data": [MODEL]})
        elif path == "/health":
            self._send(404, {"error": {"message": "unknown endpoint",
                                       "type": "invalid_request_error"}})
        else:
            self._send(404, {"error": {"message": "unknown endpoint",
                                       "type": "invalid_request_error"}})

    def log_message(self, *args):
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


def argv_value(flag):
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
    return None


def status_when_file(path, state, kind):
    while not os.path.exists(path):
        time.sleep(0.1)
    status(state, kind)


def status_then(spec, kind):
    state, _, secs = spec.partition(":")
    try:
        time.sleep(float(secs or "1"))
    except ValueError:
        return
    status(state, kind)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--port" in argv:
        port = int(argv[argv.index("--port") + 1])
    elif argv and not argv[0].startswith("-"):
        port = int(argv[0])
    else:
        port = 8499
    server = LocalHTTPServer(("127.0.0.1", port), Handler)
    kind = argv_value("--status-kind") or argv_value("--role") or "single"
    when_file = argv_value("--status-when-file")
    if when_file:
        status("routing", kind)
        threading.Thread(target=status_when_file, args=(when_file, "serving", kind), daemon=True).start()
    else:
        status(argv_value("--status-state") or "serving", kind)
    later = argv_value("--status-then")
    if later:
        threading.Thread(target=status_then, args=(later, kind), daemon=True).start()
    server.serve_forever()

#!/usr/bin/env python3
import argparse
import os
import socket
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse


def serve_file(conn, directory, hold, rate):
    request = b""
    while b"\r\n\r\n" not in request:
        chunk = conn.recv(4096)
        if not chunk:
            conn.close()
            return
        request += chunk
    line = request.split(b"\r\n", 1)[0].decode("latin-1")
    parts = line.split(" ")
    query = parse_qs(urlparse(parts[1]).query) if len(parts) > 1 else {}
    name = os.path.basename((query.get("name") or [""])[0])
    full = os.path.join(directory, name)
    if not name.endswith(".gguf") or not os.path.isfile(full):
        body = b"no such model"
        conn.sendall(b"HTTP/1.0 404 Not Found\r\nContent-Length: %d\r\n"
                     b"Connection: close\r\n\r\n" % len(body) + body)
        conn.close()
        return
    size = os.path.getsize(full)
    start = 0
    for header in request.split(b"\r\n")[1:]:
        if header.lower().startswith(b"range: bytes="):
            start = int(header.split(b"=", 1)[1].split(b"-", 1)[0])
    time.sleep(hold)
    if start > 0:
        sys.stderr.write("resume %s from byte %d\n" % (name, start))
        sys.stderr.flush()
        conn.sendall(b"HTTP/1.0 206 Partial Content\r\nContent-Type: application/octet-stream\r\n"
                     b"Content-Range: bytes %d-%d/%d\r\n"
                     b"Content-Length: %d\r\nConnection: close\r\n\r\n"
                     % (start, size - 1, size, size - start))
    else:
        conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: application/octet-stream\r\n"
                     b"Content-Length: %d\r\nConnection: close\r\n\r\n" % size)
    with open(full, "rb") as f:
        f.seek(start)
        t0 = time.monotonic()
        sent = 0
        while True:
            piece = f.read(64 * 1024)
            if not piece:
                break
            conn.sendall(piece)
            sent += len(piece)
            if rate:
                wait = t0 + sent / rate - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
    conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--hold", type=float, default=1.5)
    ap.add_argument("--rate", type=float, default=0.0,
                    help="bytes per second; 0 sends as fast as the socket takes them")
    args = ap.parse_args()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(8)
    sys.stderr.write("slow file server on 127.0.0.1:%d from %s\n" % (args.port, args.dir))
    sys.stderr.flush()
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=serve_file, args=(conn, args.dir, args.hold, args.rate),
                         daemon=True).start()


if __name__ == "__main__":
    main()

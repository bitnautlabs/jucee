#!/usr/bin/env python3
"""Compare tokenizer tables between two GGUF files, header-only.

Answers what speculative prefill actually depends on: do token ids mean the same
thing in draft and target? Equal vocab_size is necessary but not sufficient -
the id-to-string table and the merge table must match too.

Prints hashes and counts only; token strings are never printed, so control
tokens cannot leak into output.
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-tools"))
from gguf_metadata_dump import ARRAY, SCALAR, STRING, read_string, u32, u64  # noqa: E402


def read_scalar(fh, vtype):
    if vtype == STRING:
        return read_string(fh)
    fmt, size = SCALAR.get(vtype, ("<Q", 8))
    return struct.unpack(fmt, fh.read(size))[0]


def tables(path):
    token = hashlib.sha256()
    merges = hashlib.sha256()
    out = {"path": path}
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        if u32(fh) < 3:
            raise ValueError(f"{path}: GGUF v3+ required")
        u64(fh)
        for _ in range(u64(fh)):
            key = read_string(fh)
            vtype = u32(fh)
            if vtype != ARRAY:
                out[key.rsplit(".", 1)[-1]] = read_scalar(fh, vtype)
                continue
            etype, count = u32(fh), u64(fh)
            if key == "tokenizer.ggml.tokens":
                for _ in range(count):
                    n = u64(fh)
                    token.update(fh.read(n) + b"\x00")
                out["tokens"] = count
                out["tokens_sha256"] = token.hexdigest()[:16]
            elif key == "tokenizer.ggml.merges":
                for _ in range(count):
                    n = u64(fh)
                    merges.update(fh.read(n) + b"\x00")
                out["merges"] = count
                out["merges_sha256"] = merges.hexdigest()[:16]
            elif etype == STRING:
                for _ in range(count):
                    fh.seek(u64(fh), 1)
            else:
                fh.seek(count * SCALAR.get(etype, ("<Q", 8))[1], 1)
    return out


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    reports = [tables(p) for p in argv]
    for r in reports:
        print(os.path.basename(r["path"]))
        for k in ("pre", "model", "tokens", "tokens_sha256", "merges",
                  "merges_sha256", "add_bos_token", "bos_token_id", "eos_token_id"):
            if k in r:
                print(f"    {k} = {r[k]}")
    a, b = reports[0], reports[1]
    print("\n== verdict ==")
    ok = True
    for label, x, y in (("token id->string table", a.get("tokens_sha256"), b.get("tokens_sha256")),
                        ("BPE merge table", a.get("merges_sha256"), b.get("merges_sha256")),
                        ("pre-tokenizer", a.get("pre"), b.get("pre"))):
        same = x is not None and x == y
        ok = ok and same
        print(f"  {'IDENTICAL' if same else 'DIFFERS  '}: {label}")
    print("\ntoken-space splicing is sound" if ok
          else "\ntoken-space splicing is NOT sound: ids are not interchangeable")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

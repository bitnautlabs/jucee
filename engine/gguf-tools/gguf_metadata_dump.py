#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
import sys

MAGIC = b"GGUF"

UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL = range(8)
STRING, ARRAY, UINT64, INT64, FLOAT64 = 8, 9, 10, 11, 12

SCALAR = {
    UINT8: ("<B", 1), INT8: ("<b", 1), UINT16: ("<H", 2), INT16: ("<h", 2),
    UINT32: ("<I", 4), INT32: ("<i", 4), FLOAT32: ("<f", 4), BOOL: ("<B", 1),
    UINT64: ("<Q", 8), INT64: ("<q", 8), FLOAT64: ("<d", 8),
}
TYPE_NAME = {
    UINT8: "u8", INT8: "i8", UINT16: "u16", INT16: "i16", UINT32: "u32",
    INT32: "i32", FLOAT32: "f32", BOOL: "bool", STRING: "str", ARRAY: "arr",
    UINT64: "u64", INT64: "i64", FLOAT64: "f64",
}
INTEREST = ("vocab", "pre", "token", "chat_template", "bos", "eos", "padding",
            "audio", "add_bos", "context_length", "rope", "yarn", "general.arch")


def u32(fh):
    return struct.unpack("<I", fh.read(4))[0]


def u64(fh):
    return struct.unpack("<Q", fh.read(8))[0]


def read_string(fh):
    n = u64(fh)
    if n > 1 << 26:
        raise ValueError(f"implausible string length {n}")
    return fh.read(n).decode("utf-8", "replace")


def skip_string_array(fh, count):
    for _ in range(count):
        fh.seek(u64(fh), 1)


def read_string_array(fh, count):
    return [read_string(fh) for _ in range(count)]


def skip_value(fh, vtype, count=1):
    if vtype == STRING:
        skip_string_array(fh, count)
        return
    if vtype == ARRAY:
        raise ValueError("nested arrays must be handled by the caller")
    _, size = SCALAR.get(vtype, ("<Q", 8))
    fh.seek(size * count, 1)


def esc(token):
    out = []
    for ch in token:
        if ch == "<":
            out.append("&lt;")
        elif ch == ">":
            out.append("&gt;")
        elif 0x20 <= ord(ch) < 0x7F:
            out.append(ch)
        else:
            out.append(f"[U+{ord(ch):04X}]")
    return "".join(out)


def scan(fh, want_tokens):
    if fh.read(4) != MAGIC:
        raise ValueError("not a GGUF file")
    version = u32(fh)
    if version < 3:
        raise ValueError(f"GGUF v{version} unsupported (v3+ only)")
    n_tensors = u64(fh)
    n_kv = u64(fh)

    meta = {}
    tokens = None
    token_types = None
    for _ in range(n_kv):
        key = read_string(fh)
        vtype = u32(fh)

        if vtype == ARRAY:
            etype = u32(fh)
            count = u64(fh)
            if key == "tokenizer.ggml.tokens" and want_tokens:
                tokens = read_string_array(fh, count)
                meta[key] = {"count": len(tokens)}
            elif key == "tokenizer.ggml.token_type" and want_tokens:
                fmt, size = SCALAR.get(etype, ("<I", 4))
                blob = fh.read(count * size)
                token_types = list(struct.unpack(f"<{count}{fmt[1]}", blob))
                meta[key] = {"count": len(token_types)}
            elif etype == STRING:
                skip_string_array(fh, count)
                meta[key] = {"array": "str", "count": count}
            else:
                _, size = SCALAR.get(etype, ("<Q", 8))
                fh.seek(size * count, 1)
                meta[key] = {"array": TYPE_NAME.get(etype, etype), "count": count}
            continue

        if vtype == STRING:
            value = read_string(fh)
            meta[key] = value if len(value) < 300 else value[:300] + "..."
            continue

        fmt, size = SCALAR.get(vtype, ("<Q", 8))
        value = struct.unpack(fmt, fh.read(size))[0]
        meta[key] = bool(value) if vtype == BOOL else value

    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv,
            "meta": meta, "tokens": tokens, "token_types": token_types}


def main(argv):
    ap = argparse.ArgumentParser(description="GGUF header metadata reader")
    ap.add_argument("path")
    ap.add_argument("--key", action="append", default=[],
                    help="substring filter on printed keys (repeatable)")
    ap.add_argument("--tokens", action="store_true",
                    help="decode the token table and report special tokens")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    with open(args.path, "rb") as fh:
        report = scan(fh, args.tokens)

    meta = report["meta"]
    if args.tokens and report["tokens"] is not None:
        types = report["token_types"] or []
        specials = [{"id": i, "text": esc(t), "type": types[i]}
                    for i, t in enumerate(report["tokens"])
                    if i < len(types) and types[i] == 3]
        meta["tokenizer.special"] = specials

    keep = [k for k in sorted(meta)
            if (any(s in k for s in args.key) if args.key else True)
            and (any(s in k for s in INTEREST) or "special" in k or not args.key)]
    shown = {k: meta[k] for k in keep}

    if args.json:
        print(json.dumps({"file": args.path, "version": report["version"],
                          "n_tensors": report["n_tensors"], "n_kv": report["n_kv"],
                          "meta": shown}, indent=2, ensure_ascii=False, default=str))
        return 0

    print(f"# {args.path}")
    print(f"gguf v{report['version']}  tensors={report['n_tensors']}  kv={report['n_kv']}")
    for key in sorted(shown):
        value = shown[key]
        if isinstance(value, dict) and value.get("count", 0) > 24:
            value = f"<{value['count']} entries>"
        elif isinstance(value, list) and len(value) > 24:
            value = f"<{len(value)} entries>"
        print(f"  {key} = {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

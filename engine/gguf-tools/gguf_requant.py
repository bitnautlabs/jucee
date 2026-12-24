#!/usr/bin/env python3

import argparse
import ctypes
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_header as g  # noqa: E402
import gguf_join_split as js  # noqa: E402
from gguf_imatrix import Imatrix  # noqa: E402

TYPES = {"q2_k": 10, "q4_k": 12, "q6_k": 14, "iq2_xxs": 16}
NAMES = {v: k for k, v in TYPES.items()}
WEIGHTED = {10, 12, 16}
NEEDS_IMATRIX = {16}
BOUND = {10: 0.6, 12: 0.2, 14: 0.06, 16: 0.75}
Q8_0, F16, BF16, F32 = 8, 1, 30, 0
READABLE = (Q8_0, F16, BF16, F32)
CHUNK = 64 << 20


def src_f32(mm, ofs, t, nrows, ncols):
    n = nrows * ncols
    if t == Q8_0:
        nb = n // 32
        b = np.frombuffer(mm, dtype=np.uint8, count=nb * 34, offset=ofs).reshape(nb, 34)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
        return np.ascontiguousarray((b[:, 2:].copy().view(np.int8).astype(np.float32) * d).reshape(nrows, ncols))
    if t == F16:
        return np.frombuffer(mm, dtype=np.float16, count=n, offset=ofs).astype(np.float32).reshape(nrows, ncols)
    if t == BF16:
        return (np.frombuffer(mm, dtype=np.uint16, count=n, offset=ofs).astype(np.uint32) << 16).view(np.float32).reshape(nrows, ncols)
    if t == F32:
        return np.frombuffer(mm, dtype=np.float32, count=n, offset=ofs).reshape(nrows, ncols).copy()
    sys.exit(f"source type {t} is not read")


def src_row_bytes(t, ncols):
    return ncols // 32 * 34 if t == Q8_0 else ncols * (2 if t in (F16, BF16) else 4)


def open_source(path):
    first = js.read_shard(path)
    if js.kv_int(first, "split.no") is None:
        shards = [first]
    else:
        paths = js.shard_paths(path)
        for p in paths:
            if not os.path.isfile(p):
                sys.exit(f"the split is missing {p}")
        shards = [js.read_shard(p) for p in paths]
        for i, s in enumerate(shards):
            if js.kv_int(s, "split.no") != i or js.kv_int(s, "split.count") != len(paths):
                sys.exit(f"{s['path']}: says it is shard {js.kv_int(s, 'split.no')} of "
                         f"{js.kv_int(s, 'split.count')}, expected {i} of {len(paths)}")
            if s["alignment"] != first["alignment"] or s["version"] != first["version"]:
                sys.exit(f"{s['path']}: alignment or version differs from the first shard's")
    kvs = [kv for kv in first["kvs"] if kv[0] not in js.SPLIT_KEYS]
    tensors = []
    for si, s in enumerate(shards):
        for t in s["tensors"]:
            tensors.append(dict(t, shard=si, abs=s["data_start"] + t["offset"]))
    names = [t["name"] for t in tensors]
    if len(set(names)) != len(names):
        sys.exit("a tensor name appears twice in the source")
    return {"version": first["version"], "alignment": first["alignment"], "kvs": kvs,
            "n_kv": len(kvs), "kv_bytes": b"".join(raw for _, _, _, raw in kvs),
            "tensors": tensors, "paths": [s["path"] for s in shards],
            "mms": [np.memmap(s["path"], dtype=np.uint8, mode="r") if s["size"] else None for s in shards]}


ap = argparse.ArgumentParser()
ap.add_argument("src", help="a GGUF, or the first shard of a split")
ap.add_argument("dst")
ap.add_argument("--to", choices=sorted(TYPES))
ap.add_argument("--match", action="append", default=[])
ap.add_argument("--rule", action="append", default=[],
                help="TYPE=REGEX, repeatable; the first rule a name matches decides")
ap.add_argument("--imatrix", help="llama.cpp's GGUF importance matrix for the source")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--stop-after", type=int, default=0, help=argparse.SUPPRESS)
a = ap.parse_args()
rule_text = [r for r in a.rule] + [f"{a.to}={m}" for m in a.match if a.to]
rules = [(TYPES[r.split("=", 1)[0]], re.compile(r.split("=", 1)[1])) for r in rule_text]
if not rules:
    sys.exit("give --rule TYPE=REGEX or --to TYPE --match REGEX")

lib = ctypes.CDLL(os.path.join(HERE, "libds4quants.dylib"))
lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
lib.ds4q_requires_imatrix.argtypes = [ctypes.c_int]
lib.ds4q_requires_imatrix.restype = ctypes.c_bool
lib.ds4q_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
lib.ds4q_row_size.restype = ctypes.c_size_t
lib.ds4q_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
lib.ds4q_quantize_chunk.restype = ctypes.c_size_t
lib.ds4q_dequantize_row.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
lib.ds4q_dequantize_row.restype = ctypes.c_bool

im = Imatrix(a.imatrix) if a.imatrix else None
for qt_, _ in rules:
    if lib.ds4q_requires_imatrix(qt_) and im is None:
        sys.exit(f"type {NAMES[qt_]} needs an importance matrix: give --imatrix")
    lib.ds4q_quantize_init(qt_)

src = open_source(a.src)
al = src["alignment"]
ds = js.align_up(len(js.header_bytes(src["version"], src["kvs"],
                                     [dict(t, offset=0) for t in src["tensors"]])), al)
used = [False] * len(rules)
plan = []
off = 0
unweighted = []
for t in src["tensors"]:
    hit = [i for i, (_, p) in enumerate(rules) if p.search(t["name"])]
    for i in hit[:1]:
        used[i] = True
    conv = bool(hit)
    qt = rules[hit[0]][0] if hit else None
    if conv and (t["type"] not in READABLE or t["dims"][0] % 256):
        sys.exit(f"{t['name']}: type {t['type']} rows of {t['dims'][0]}: not converted")
    if conv and qt in NEEDS_IMATRIX and not im.has(t["name"]):
        sys.exit(f"{t['name']}: {NAMES[qt]} needs an importance matrix entry and {a.imatrix} has none for it")
    if conv and qt in WEIGHTED and im is not None and not im.has(t["name"]):
        unweighted.append(t["name"])
    nt = qt if conv else t["type"]
    nbytes = g.tensor_bytes(nt, t["dims"], t["name"])
    off = (off + al - 1) // al * al
    keep = 1
    while keep < 65536 and t["abs"] % (keep * 2) == 0:
        keep *= 2
    if keep > al:
        off = ((ds + off + keep - 1) // keep * keep) - ds
    plan.append({"name": t["name"], "dims": t["dims"], "type": nt, "offset": off, "bytes": nbytes,
                 "convert": conv, "src": t})
    off += nbytes
for i, u in enumerate(used):
    if not u:
        sys.exit(f"rule {rules[i][1].pattern!r} matched nothing")
print(f"{sum(p['convert'] for p in plan)} tensors converted "
      f"({', '.join(sorted({NAMES[p['type']] for p in plan if p['convert']}))}), "
      f"{sum(p['src']['bytes'] - p['bytes'] for p in plan if p['convert']) / 2**30:.2f} GiB smaller"
      + (f"; {len(src['paths'])} shards read in place" if len(src["paths"]) > 1 else ""), flush=True)
if unweighted:
    print(f"  {len(unweighted)} converted tensors have no entry in the matrix and are written unweighted: "
          + ", ".join(unweighted[:4]) + (", ..." if len(unweighted) > 4 else ""), flush=True)

part = a.dst + ".partial"
record_path = part + ".json"
record = {"src": os.path.abspath(a.src), "rules": rule_text,
          "imatrix": os.path.abspath(a.imatrix) if a.imatrix else None,
          "tensors": [[p["name"], p["type"], p["offset"], p["bytes"]] for p in plan], "done": 0}


def save_record():
    with open(record_path + ".tmp", "w") as fp:
        json.dump(record, fp)
    os.replace(record_path + ".tmp", record_path)


start_at = 0
if os.path.exists(part) and os.path.exists(record_path):
    with open(record_path) as fp:
        old = json.load(fp)
    same = all(old.get(k) == record[k] for k in ("src", "rules", "imatrix", "tensors"))
    if not same:
        sys.exit(f"{part} is a different plan's (its record {record_path} names other rules, "
                 f"sources or offsets); remove both to start over")
    start_at = int(old.get("done", 0))
    record["done"] = start_at
    print(f"resuming {part} after {start_at} of {len(plan)} tensors", flush=True)
elif os.path.exists(part):
    sys.exit(f"{part} exists without its record; remove it to start over")


def quant_rows(mm, base, st, r0, n, ncols, qt, wptr):
    x = np.ascontiguousarray(src_f32(mm, base + r0 * src_row_bytes(st, ncols), st, n, ncols), dtype=np.float32)
    out = np.empty(n * lib.ds4q_row_size(qt, ncols), dtype=np.uint8)
    got = lib.ds4q_quantize_chunk(qt, x.ctypes.data, out.ctypes.data, 0, n, ncols, wptr)
    assert got == out.size, (got, out.size)
    return out


def convert_tensor(p, fout, pool):
    t = p["src"]
    ncols = t["dims"][0]
    qt = p["type"]
    st = t["type"]
    mm = src["mms"][t["shard"]]
    rows = p["bytes"] // lib.ds4q_row_size(qt, ncols)
    routed = len(t["dims"]) == 3
    per = t["dims"][1] if routed else rows
    n_exp = t["dims"][2] if routed else 1
    step = min(per, max(1, (16 << 20) // (ncols * 4)))
    weighted = qt in WEIGHTED and im is not None and im.has(t["name"])
    for e in range(n_exp):
        w = None
        if weighted:
            def energy(e=e):
                x = src_f32(mm, t["abs"] + e * per * src_row_bytes(st, ncols), st, per, ncols)
                return np.square(x, dtype=np.float32).sum(axis=0, dtype=np.float32)
            w = im.weights(t["name"], ncols, expert=e if routed else None, n_expert=n_exp, energy=energy)
        wptr = w.ctypes.data if w is not None else None
        jobs = [(e * per + r0, min(step, per - r0)) for r0 in range(0, per, step)]
        for out in pool.map(lambda j: quant_rows(mm, t["abs"], st, j[0], j[1], ncols, qt, wptr), jobs):
            fout.write(out.tobytes())


with open(part, "r+b" if start_at else "wb") as fout, ThreadPoolExecutor(a.threads) as pool:
    if start_at:
        fout.seek(ds + plan[start_at]["offset"] if start_at < len(plan) else ds + off)
        fout.truncate()
    else:
        fout.write(js.header_bytes(src["version"], src["kvs"], plan))
        g.pad_to(fout, al)
        assert fout.tell() == ds
        save_record()
    for k in range(start_at, len(plan)):
        p = plan[k]
        want = ds + p["offset"]
        if fout.tell() < want:
            fout.write(b"\0" * (want - fout.tell()))
        s = p["src"]
        t0 = time.monotonic()
        if p["convert"]:
            convert_tensor(p, fout, pool)
        else:
            mm = src["mms"][s["shard"]]
            left = s["bytes"]
            pos = s["abs"]
            while left:
                n = min(CHUNK, left)
                fout.write(mm[pos:pos + n].tobytes())
                pos += n
                left -= n
        fout.flush()
        record["done"] = k + 1
        save_record()
        if p["convert"] and p["bytes"] >= 256 << 20:
            print(f"  {p['name']}: {p['src']['bytes'] / 2**30:.2f} -> {p['bytes'] / 2**30:.2f} GiB "
                  f"{NAMES[p['type']]} in {time.monotonic() - t0:.0f}s ({k + 1}/{len(plan)})", flush=True)
        elif (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(plan)} tensors", flush=True)
        if a.stop_after and k + 1 >= a.stop_after:
            print(f"stopped after {k + 1} tensors as asked; {part} and its record stay", flush=True)
            sys.exit(3)
    g.pad_to(fout, al)

out = g.parse(part)
om = np.memmap(part, dtype=np.uint8, mode="r")
assert [(t["name"], t["dims"], t["type"], t["offset"]) for t in out["tensors"]] == \
    [(p["name"], p["dims"], p["type"], p["offset"]) for p in plan]
assert out["data_start"] == ds, (out["data_start"], ds)
errs = []
for p in plan:
    s = p["src"]
    mm = src["mms"][s["shard"]]
    so = s["abs"]
    oo = out["data_start"] + p["offset"]
    assert oo % al == 0
    if not p["convert"]:
        for at in (0, s["bytes"] // 2, max(0, s["bytes"] - 64)):
            n = min(64, s["bytes"] - at)
            assert bytes(mm[so + at:so + at + n]) == bytes(om[oo + at:oo + at + n]), p["name"]
        continue
    qt = p["type"]
    ncols = p["dims"][0]
    rb = lib.ds4q_row_size(qt, ncols)
    rows = p["bytes"] // rb
    for r0 in (0, rows // 2, max(0, rows - 8)):
        n = min(8, rows - r0)
        x = src_f32(mm, so + r0 * src_row_bytes(s["type"], ncols), s["type"], n, ncols)
        y = np.empty((n, ncols), dtype=np.float32)
        q = np.ascontiguousarray(om[oo + r0 * rb:oo + (r0 + n) * rb])
        for r in range(n):
            assert lib.ds4q_dequantize_row(qt, q.ctypes.data + r * rb, y.ctypes.data + r * ncols * 4, ncols)
        e = float(np.sqrt(np.mean((x - y) ** 2)) / max(np.sqrt(np.mean(x ** 2)), 1e-30))
        assert np.isfinite(e) and e < BOUND[qt], (p["name"], NAMES[qt], e)
        errs.append((qt, e))
del om
os.replace(part, a.dst)
os.unlink(record_path)
summ = "; ".join(f"{NAMES[t]}: relative RMS error mean {np.mean([e for q, e in errs if q == t]):.4f}, "
                 f"worst {max(e for q, e in errs if q == t):.4f}" for t in sorted({q for q, _ in errs}))
print(f"wrote {a.dst}" + (f"; {summ}" if errs else ""))

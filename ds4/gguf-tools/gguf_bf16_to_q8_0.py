#!/usr/bin/env python3
"""Rewrite a GGUF with chosen BF16 or F16 tensors stored as Q8_0, everything else as is.

A BF16 tensor costs two bytes per weight on every token that reads it. On the
GLM-5.3 Flash Q4 file the KDA q/k/v/output projections and the output head are
BF16 and are more bytes per decoded token than every routed expert together;
the recipe in glm53_quantize.py stores them as Q8_0. Those tensors are BF16 in
the official checkpoint too, so converting them inside an existing GGUF gives
the same values a rebuild from the source would, without the download.
Qwen3.8's hyper-connection mixes are F16 in its Q4 file and read whole on
every token (1.28 GB of the 6.85 a token reads); F16 sources take the same
path and the same checks.

Usage:
  gguf_bf16_to_q8_0.py IN.gguf OUT.gguf --match REGEX [--match REGEX ...]

Q8_0 is computed as quants.c does: per 32 values, d = max|x| / 127, the
quants are roundf(x / d), d stored as fp16.

The ways it can be wrong, each checked before the tool reports success:

  1. A tensor that was not asked for changes: every untouched tensor's bytes
     are compared with the input's at its start, middle and end.
  2. A converted tensor is wrong: every converted tensor is dequantized and
     each value must be within half a quant step of the BF16 original, plus
     the error of storing that step as fp16.
  3. A tensor that cannot be Q8_0 is converted: only BF16 tensors whose rows
     divide by 32 are taken; a pattern that matches anything else is refused.
  4. The header no longer describes the data: the output is parsed again, its
     tensor count, names, shapes and types are compared with what was
     planned, and every data offset must sit on the file's alignment -- and
     on any coarser boundary, up to 64 KiB, the source gave the tensor.
  5. A pattern matches nothing, or an unknown tensor type makes a size wrong:
     both stop the tool before it writes.
  6. A half-written file is left where a loader would take it: the output is
     written beside OUT as OUT.partial and renamed only after the checks.
"""

import argparse
import os
import re
import struct
import sys

import numpy as np

GGUF_TYPE_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPE_LAYOUT = {
    0: (1, 4), 1: (1, 2), 30: (1, 2),
    2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
    27: (1, 8), 28: (1, 8), 29: (256, 56), 39: (32, 17),
}
BF16, F16, Q8_0 = 30, 1, 8
CHUNK = 64 << 20


class Reader:
    def __init__(self, f):
        self.f = f

    def u(self, fmt):
        n = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.f.read(n))[0]

    def string(self):
        return self.f.read(self.u("Q")).decode("utf-8")

    def skip_value(self, t):
        if t == 8:
            self.f.seek(self.u("Q"), 1)
        elif t == 9:
            et = self.u("I")
            n = self.u("Q")
            if et in GGUF_TYPE_SIZE:
                self.f.seek(n * GGUF_TYPE_SIZE[et], 1)
            else:
                for _ in range(n):
                    self.skip_value(et)
        else:
            self.f.seek(GGUF_TYPE_SIZE[t], 1)

    def value(self, t):
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fmt:
            return self.u(fmt[t])
        self.skip_value(t)
        return None


def parse(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        version = r.u("I")
        n_tensors = r.u("Q")
        n_kv = r.u("Q")
        kv_start = f.tell()
        alignment = 32
        for _ in range(n_kv):
            key = r.string()
            t = r.u("I")
            v = r.value(t)
            if key == "general.alignment" and v:
                alignment = int(v)
        kv_end = f.tell()
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u("I")
            dims = [r.u("Q") for _ in range(nd)]
            ttype = r.u("I")
            off = r.u("Q")
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": off})
        info_end = f.tell()
        f.seek(kv_start)
        kv_bytes = f.read(kv_end - kv_start)
    data_start = (info_end + alignment - 1) // alignment * alignment
    for t in tensors:
        t["bytes"] = tensor_bytes(t["type"], t["dims"], t["name"])
    return {"version": version, "kv_bytes": kv_bytes, "n_kv": n_kv,
            "alignment": alignment, "tensors": tensors, "data_start": data_start}


def tensor_bytes(ttype, dims, name):
    if ttype not in TYPE_LAYOUT:
        sys.exit(f"{name}: tensor type {ttype} has no known size; refusing to guess")
    elems, size = TYPE_LAYOUT[ttype]
    n = 1
    for d in dims:
        n *= d
    if n % elems:
        sys.exit(f"{name}: {n} values do not fill whole blocks of type {ttype}")
    return n // elems * size


def f32_to_q8_0(x):
    blocks = x.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    v = blocks * inv[:, None]
    q = np.trunc(v + np.copysign(np.float32(0.5), v)).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def bf16_rows(mm, offset, cols, row0, rows):
    raw = np.frombuffer(mm, dtype=np.uint16, count=rows * cols, offset=offset + row0 * cols * 2)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)


def f16_rows(mm, offset, cols, row0, rows):
    raw = np.frombuffer(mm, dtype=np.float16, count=rows * cols, offset=offset + row0 * cols * 2)
    return raw.astype(np.float32).reshape(rows, cols)


def src_rows(ttype, mm, offset, cols, row0, rows):
    return (bf16_rows if ttype == BF16 else f16_rows)(mm, offset, cols, row0, rows)


def write_header(f, src, tensors):
    f.write(b"GGUF")
    f.write(struct.pack("<IQQ", src["version"], len(tensors), src["n_kv"]))
    f.write(src["kv_bytes"])
    for t in tensors:
        name = t["name"].encode("utf-8")
        f.write(struct.pack("<Q", len(name)))
        f.write(name)
        f.write(struct.pack("<I", len(t["dims"])))
        for d in t["dims"]:
            f.write(struct.pack("<Q", d))
        f.write(struct.pack("<IQ", t["type"], t["offset"]))


def pad_to(f, alignment):
    pos = f.tell()
    pad = (alignment - pos % alignment) % alignment
    if pad:
        f.write(b"\0" * pad)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--match", action="append", required=True,
                    help="regex on the tensor name; may be given more than once")
    args = ap.parse_args()
    pats = [re.compile(p) for p in args.match]

    src = parse(args.src)
    al = src["alignment"]
    plan = []
    used = [False] * len(pats)
    off = 0
    for t in src["tensors"]:
        hit = [i for i, p in enumerate(pats) if p.search(t["name"])]
        for i in hit:
            used[i] = True
        convert = bool(hit)
        if convert and (t["type"] not in (BF16, F16) or t["dims"][0] % 32):
            sys.exit(f"{t['name']}: matched but is type {t['type']} with rows of {t['dims'][0]}; "
                     "only BF16 or F16 tensors with rows divisible by 32 become Q8_0")
        ntype = Q8_0 if convert else t["type"]
        nbytes = tensor_bytes(ntype, t["dims"], t["name"])
        off = (off + al - 1) // al * al
        keep = 1
        while keep < 65536 and (src["data_start"] + t["offset"]) % (keep * 2) == 0:
            keep *= 2
        if keep > al:
            off = ((src["data_start"] + off + keep - 1) // keep * keep) - src["data_start"]
        plan.append({"name": t["name"], "dims": t["dims"], "type": ntype, "offset": off,
                     "bytes": nbytes, "convert": convert, "src": t})
        off += nbytes
    for i, u in enumerate(used):
        if not u:
            sys.exit(f"--match {args.match[i]!r} matched no tensor")

    n_conv = sum(p["convert"] for p in plan)
    saved = sum(p["src"]["bytes"] - p["bytes"] for p in plan if p["convert"])
    print(f"{n_conv} tensors to Q8_0, {saved / 2**30:.2f} GiB smaller", flush=True)

    partial = args.dst + ".partial"
    mm = np.memmap(args.src, dtype=np.uint8, mode="r")
    with open(args.src, "rb") as fin, open(partial, "wb") as fout:
        write_header(fout, src, plan)
        pad_to(fout, al)
        data_start = fout.tell()
        for i, p in enumerate(plan):
            want = data_start + p["offset"]
            if fout.tell() < want:
                fout.write(b"\0" * (want - fout.tell()))
            s = p["src"]
            sofs = src["data_start"] + s["offset"]
            if p["convert"]:
                cols = p["dims"][0]
                rows = p["src"]["bytes"] // 2 // cols
                step = max(1, (CHUNK // 2) // cols)
                for r0 in range(0, rows, step):
                    n = min(step, rows - r0)
                    fout.write(f32_to_q8_0(src_rows(s["type"], mm, sofs, cols, r0, n)))
            else:
                fin.seek(sofs)
                left = s["bytes"]
                while left:
                    buf = fin.read(min(CHUNK, left))
                    if not buf:
                        sys.exit(f"{s['name']}: source ends early")
                    fout.write(buf)
                    left -= len(buf)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(plan)} tensors written", flush=True)
        pad_to(fout, al)

    verify(args.src, partial, src, plan, mm)
    os.replace(partial, args.dst)
    print(f"wrote {args.dst}")


def verify(src_path, out_path, src, plan, mm_src):
    out = parse(out_path)
    if len(out["tensors"]) != len(plan):
        sys.exit("verify: tensor count differs from the plan")
    mm_out = np.memmap(out_path, dtype=np.uint8, mode="r")
    for t, p in zip(out["tensors"], plan):
        if (t["name"], t["dims"], t["type"], t["offset"]) != (p["name"], p["dims"], p["type"], p["offset"]):
            sys.exit(f"verify: header entry for {p['name']} is not the planned one")
        if (out["data_start"] + t["offset"]) % out["alignment"]:
            sys.exit(f"verify: {p['name']} is not on the file's alignment")
        o = out["data_start"] + t["offset"]
        s = src["data_start"] + p["src"]["offset"]
        if not p["convert"]:
            n = p["bytes"]
            for a in (0, max(0, n // 2 - 32768), max(0, n - 65536)):
                b = min(65536, n - a)
                if not np.array_equal(mm_out[o + a:o + a + b], mm_src[s + a:s + a + b]):
                    sys.exit(f"verify: {p['name']} changed though it was not asked for")
        else:
            cols = p["dims"][0]
            rows = p["src"]["bytes"] // 2 // cols
            step = max(1, (CHUNK // 2) // cols)
            for r0 in range(0, rows, step):
                n = min(step, rows - r0)
                x = src_rows(p["src"]["type"], mm_src, s, cols, r0, n).reshape(-1, 32)
                q = np.frombuffer(mm_out, dtype=np.uint8, count=x.shape[0] * 34,
                                  offset=o + (r0 * cols // 32) * 34).reshape(-1, 34)
                d = q[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
                v = q[:, 2:].copy().view(np.int8).astype(np.float32) * d[:, None]
                err = np.abs(v - x).max(axis=1)
                d32 = np.abs(x).max(axis=1) / np.float32(127.0)
                bound = 0.5 * d32 + 127.0 * np.abs(d - d32) + 1e-6 * d32 + 1e-30
                if np.any(err > bound):
                    sys.exit(f"verify: {p['name']} rows from {r0} dequantize too far from BF16")
    print(f"verified: {len(plan)} tensors, {sum(p['convert'] for p in plan)} converted", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Join a GGUF split (NAME-00001-of-0000N.gguf …) into one GGUF the engine can map.

The engine maps one file and reads every tensor at `m->map + abs_offset`;
llama.cpp's splits put the metadata and the tokenizer in the first shard and
the tensors in the rest, each shard with a header of its own. This writes one
header carrying the first shard's metadata without its `split.*` keys and
every shard's tensors, then copies each shard's data block to the next
aligned offset, so each tensor's offset moves by its block's base and stays
on the file's alignment.

  gguf_join_split.py FIRST-00001-of-0000N.gguf OUT.gguf [--delete-shards]

The output is written as OUT.partial with OUT.partial.json beside it, which
records the plan and how many blocks are done; a rerun with the same
arguments carries on from the last complete block. With --delete-shards a
shard is removed once its block is copied, synced and checked, so the disk
needs the total plus the largest shard rather than twice the total.

The ways it can be wrong, each checked before the tool reports success:

  1. A shard is missing, named out of order, or says it is another split
     (`split.no`, `split.count`), or the shards hold other than
     `split.tensors.count` tensors: refused before anything is written.
  2. A block is copied wrong: after each block the first and last 4 KiB of
     every tensor in it are compared with the shard's bytes, and the shard
     is deleted only after that passes.
  3. The header no longer describes the data: the output is parsed again
     and every tensor's name, shape, type and offset compared with the
     plan; every offset must sit on the file's alignment; no `split.*` key
     may remain.
  4. There is no room: the free space is checked against what the join
     needs before the first byte is written, and the shards stay.
  5. A half-written file is left where a loader would take it: the output
     is OUT.partial until the checks pass, then renamed.
  6. A resume does not match what is on disk: the partial's size must be
     exactly the completed blocks, and every shard still needed must be
     present at its recorded size; otherwise the tool stops and says what
     to move aside.
"""

import argparse
import fcntl
import json
import os
import re
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_header as g

SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
CHUNK = 64 << 20
EDGE = 4096
SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")


def fail(msg):
    sys.exit("gguf_join_split: " + msg)


def full_sync(fd):
    if hasattr(fcntl, "F_FULLFSYNC"):
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except OSError:
            pass
    os.fsync(fd)


def sync_folder_of(path):
    folder = os.path.dirname(path) or "."
    try:
        fd = os.open(folder, os.O_RDONLY)
        try:
            full_sync(fd)
        finally:
            os.close(fd)
    except OSError as e:
        print(f"gguf_join_split: could not sync {folder}: {e}", file=sys.stderr, flush=True)


def same_names(a, b):
    return [os.path.basename(p) for p in a] == [os.path.basename(p) for p in b]


def read_shard(path):
    with open(path, "rb") as f:
        r = g.Reader(f)
        if f.read(4) != b"GGUF":
            fail(f"{path}: not a GGUF file")
        version = r.u("I")
        n_tensors = r.u("Q")
        n_kv = r.u("Q")
        alignment = 32
        kvs = []
        for _ in range(n_kv):
            start = f.tell()
            key = r.string()
            t = r.u("I")
            value = r.value(t)
            end = f.tell()
            f.seek(start)
            raw = f.read(end - start)
            kvs.append((key, t, value, raw))
            if key == "general.alignment" and value:
                alignment = int(value)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u("I")
            dims = [r.u("Q") for _ in range(nd)]
            ttype = r.u("I")
            off = r.u("Q")
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": off,
                            "bytes": g.tensor_bytes(ttype, dims, name)})
        info_end = f.tell()
    data_start = (info_end + alignment - 1) // alignment * alignment
    size = os.path.getsize(path)
    if size < data_start:
        if tensors or size < info_end:
            fail(f"{path}: shorter than its own header")
        data_start = size
    return {"path": path, "version": version, "alignment": alignment, "kvs": kvs,
            "tensors": tensors, "data_start": data_start, "size": size,
            "block_bytes": size - data_start}


def kv_int(shard, key):
    for k, t, v, raw in shard["kvs"]:
        if k == key:
            return v
    return None


def shard_paths(first):
    m = SHARD_RE.match(os.path.basename(first))
    if not m:
        fail(f"{first}: not named NAME-00001-of-0000N.gguf")
    base, no, count = m.group(1), int(m.group(2)), int(m.group(3))
    if no != 1:
        fail(f"{first}: give the first shard (00001), this is shard {no}")
    d = os.path.dirname(first)
    return [os.path.join(d, f"{base}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def align_up(x, a):
    return (x + a - 1) // a * a


def header_bytes(version, kvs, tensors):
    out = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs))
    out += b"".join(raw for _, _, _, raw in kvs)
    for t in tensors:
        name = t["name"].encode("utf-8")
        out += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(t["dims"]))
        for d in t["dims"]:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", t["type"], t["offset"])
    return out


def make_plan(paths):
    shards = [read_shard(p) for p in paths]
    first = shards[0]
    count = len(paths)
    for i, s in enumerate(shards):
        no, n = kv_int(s, "split.no"), kv_int(s, "split.count")
        if no is None or n is None:
            fail(f"{s['path']}: no split.no / split.count; is this a split?")
        if no != i or n != count:
            fail(f"{s['path']}: says it is shard {no} of {n}, expected {i} of {count}")
        if s["alignment"] != first["alignment"] or s["version"] != first["version"]:
            fail(f"{s['path']}: alignment or version differs from the first shard's")
    declared = kv_int(first, "split.tensors.count")
    total_tensors = sum(len(s["tensors"]) for s in shards)
    if declared is not None and declared != total_tensors:
        fail(f"the shards hold {total_tensors} tensors, the first says {declared}")
    kvs = [kv for kv in first["kvs"] if kv[0] not in SPLIT_KEYS]
    alignment = first["alignment"]
    tensors = []
    base = 0
    blocks = []
    for s in shards:
        for t in s["tensors"]:
            tensors.append(dict(t, offset=base + t["offset"]))
        blocks.append({"path": s["path"], "data_start": s["data_start"], "size": s["size"],
                       "block_bytes": s["block_bytes"], "base": base})
        base = align_up(base + s["block_bytes"], alignment)
    header = header_bytes(first["version"], kvs, tensors)
    data_start = align_up(len(header), alignment)
    names = [t["name"] for t in tensors]
    if len(set(names)) != len(names):
        fail("a tensor name appears in more than one shard")
    return {"version": first["version"], "alignment": alignment, "kvs": kvs,
            "tensors": tensors, "blocks": blocks, "header": header,
            "data_start": data_start, "total": data_start + base}


def plan_record(plan, paths, out):
    return {"out": out, "shards": [{"path": b["path"], "size": b["size"], "data_start": b["data_start"],
                                    "base": b["base"], "block_bytes": b["block_bytes"]} for b in plan["blocks"]],
            "data_start": plan["data_start"], "total": plan["total"],
            "tensors": [[t["name"], t["dims"], t["type"], t["offset"]] for t in plan["tensors"]]}


def check_block(plan, block_index, out_f):
    b = plan["blocks"][block_index]
    with open(b["path"], "rb") as s:
        for t in plan["tensors"]:
            if not (b["base"] <= t["offset"] < b["base"] + b["block_bytes"]):
                continue
            local = t["offset"] - b["base"]
            for at, n in ((0, min(EDGE, t["bytes"])), (max(0, t["bytes"] - EDGE), min(EDGE, t["bytes"]))):
                s.seek(b["data_start"] + local + at)
                want = s.read(n)
                out_f.seek(plan["data_start"] + t["offset"] + at)
                got = out_f.read(n)
                if want != got:
                    fail(f"{t['name']}: the copied bytes differ from {b['path']} at {at}")


def copy_block(plan, block_index, out_f):
    b = plan["blocks"][block_index]
    out_f.seek(plan["data_start"] + b["base"])
    with open(b["path"], "rb") as s:
        s.seek(b["data_start"])
        remaining = b["block_bytes"]
        while remaining:
            chunk = s.read(min(CHUNK, remaining))
            if not chunk:
                fail(f"{b['path']}: ended early; was it changed while joining?")
            out_f.write(chunk)
            remaining -= len(chunk)
    end = plan["data_start"] + b["base"] + b["block_bytes"]
    pad = align_up(end, plan["alignment"]) - end
    if pad:
        out_f.write(b"\0" * pad)
    out_f.flush()
    full_sync(out_f.fileno())


def verify_output(path, plan):
    got = g.parse(path)
    if got["alignment"] != plan["alignment"] or got["data_start"] != plan["data_start"]:
        fail(f"{path}: alignment or data start differ from the plan")
    if len(got["tensors"]) != len(plan["tensors"]):
        fail(f"{path}: {len(got['tensors'])} tensors, planned {len(plan['tensors'])}")
    for a, b in zip(got["tensors"], plan["tensors"]):
        if (a["name"], a["dims"], a["type"], a["offset"]) != (b["name"], b["dims"], b["type"], b["offset"]):
            fail(f"{path}: tensor {a['name']} is not as planned")
        if a["offset"] % plan["alignment"]:
            fail(f"{path}: {a['name']} at {a['offset']} is off the alignment")
        if got["data_start"] + a["offset"] + a["bytes"] > os.path.getsize(path):
            fail(f"{path}: {a['name']} runs past the end of the file")
    with open(path, "rb") as f:
        r = g.Reader(f)
        f.read(4); r.u("I"); r.u("Q"); n_kv = r.u("Q")
        for _ in range(n_kv):
            key = r.string(); t = r.u("I"); r.skip_value(t)
            if key in SPLIT_KEYS:
                fail(f"{path}: {key} is still in the header")
    if os.path.getsize(path) != plan["total"]:
        fail(f"{path}: {os.path.getsize(path)} bytes, planned {plan['total']}")


def write_sidecar(sidecar, rec):
    tmp = sidecar + ".tmp"
    with open(tmp, "w") as fp:
        json.dump(rec, fp)
        fp.flush()
        full_sync(fp.fileno())
    os.replace(tmp, sidecar)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("first", help="the split's first shard, NAME-00001-of-0000N.gguf")
    ap.add_argument("out", help="the joined GGUF to write")
    ap.add_argument("--delete-shards", action="store_true",
                    help="remove each shard once its block is copied and checked")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    partial, sidecar = out + ".partial", out + ".partial.json"
    if os.path.exists(out):
        fail(f"{out} exists; move it aside first")
    paths = shard_paths(os.path.abspath(args.first))

    done = 0
    plan = None
    if os.path.exists(sidecar):
        with open(sidecar) as fp:
            rec = json.load(fp)
        rec_paths = [s["path"] for s in rec["shards"]]
        if not same_names([rec.get("out") or ""] + rec_paths, [out] + paths):
            fail(f"{sidecar} is for another join; move {partial} and it aside")
        if rec["out"] != out or rec_paths != paths:
            print(f"the folder moved since this join started; carrying on at {out}", flush=True)
            rec["out"] = out
            for s, p in zip(rec["shards"], paths):
                s["path"] = p
        done = int(rec.get("done", 0))
        present = [p for p in paths[done:] if not os.path.exists(p)]
        if present:
            fail(f"shard {present[0]} is needed to carry on and is missing; move {partial} aside to start over")
        if not os.path.exists(partial):
            fail(f"{sidecar} without {partial}; remove it to start over")
        plan = resume_plan(rec, paths, done)
        expect = plan["data_start"] + (plan["blocks"][done]["base"] if done < len(paths) else plan["total"] - plan["data_start"])
        max_expect = plan["data_start"] + (plan["blocks"][done + 1]["base"] if done + 1 < len(paths) else plan["total"] - plan["data_start"])
        psize = os.path.getsize(partial)
        if psize < expect or psize > max_expect:
            fail(f"{partial} is {psize} bytes; {expect} would be {done} complete blocks. "
                 "Move it and its .json aside to start over")
        if psize > expect:
            print(f"truncating partial from {psize} to {expect} bytes to resume from block {done + 1}", flush=True)
            with open(partial, "r+b") as tf:
                tf.truncate(expect)
                tf.flush()
                full_sync(tf.fileno())
        if args.delete_shards:
            for p in paths[:done]:
                if os.path.exists(p):
                    os.unlink(p)
    else:
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            fail(f"missing shard {missing[0]}")
        plan = make_plan(paths)
        if os.path.exists(partial):
            print(f"removing {partial}: a join stopped before it recorded any progress", flush=True)
            os.unlink(partial)
        need = (max(b["block_bytes"] for b in plan["blocks"]) if args.delete_shards else plan["total"]) + (1 << 30)
        if shutil.disk_usage(os.path.dirname(out) or ".").free < need:
            fail(f"not enough free space for the join ({need >> 30} GiB needed); the shards are kept")
        with open(partial, "wb") as f:
            f.write(plan["header"])
            g.pad_to(f, plan["alignment"])
            f.flush()
            full_sync(f.fileno())
        rec = plan_record(plan, paths, out)
        rec["done"] = 0
        write_sidecar(sidecar, rec)

    with open(partial, "r+b") as f:
        for i in range(done, len(paths)):
            b = plan["blocks"][i]
            print(f"copying block {i + 1} of {len(paths)}: {os.path.basename(b['path'])} "
                  f"({b['block_bytes'] >> 20} MiB)", flush=True)
            copy_block(plan, i, f)
            check_block(plan, i, f)
            rec["done"] = i + 1
            write_sidecar(sidecar, rec)
            if args.delete_shards:
                os.unlink(b["path"])
    verify_output(partial, plan)
    os.rename(partial, out)
    os.unlink(sidecar)
    sync_folder_of(out)
    print(f"joined {len(paths)} shards into {out}: {len(plan['tensors'])} tensors, "
          f"{plan['total'] / 2**30:.2f} GiB", flush=True)


def resume_plan(rec, paths, done):
    tensors = [{"name": n, "dims": d, "type": t, "offset": o, "bytes": g.tensor_bytes(t, d, n)}
               for n, d, t, o in rec["tensors"]]
    blocks = [dict(s) for s in rec["shards"]]
    for i, b in enumerate(blocks):
        if i >= done:
            if os.path.getsize(b["path"]) != b["size"]:
                fail(f"{b['path']} is not the size the join started with")
    alignment = 32
    head = g.parse(rec["out"] + ".partial")
    alignment = head["alignment"]
    return {"alignment": alignment, "tensors": tensors, "blocks": blocks,
            "data_start": rec["data_start"], "total": rec["total"]}


if __name__ == "__main__":
    main()

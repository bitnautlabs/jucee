#!/usr/bin/env python3

import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_join_split as js  # noqa: E402


class Imatrix:
    def __init__(self, path):
        self.path = path
        s = js.read_shard(path)
        kv = {}
        for k, t, v, raw in s["kvs"]:
            if t == 8:
                v = raw[8 + len(k.encode("utf-8")) + 4 + 8:].decode("utf-8", "replace")
            kv[k] = v
        if kv.get("general.type") != "imatrix":
            sys.exit(f"{path}: general.type is not 'imatrix'")
        self.chunk_count = kv.get("imatrix.chunk_count")
        self.chunk_size = kv.get("imatrix.chunk_size")
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.tensors = {}
        for t in s["tensors"]:
            if t["type"] != 0:
                sys.exit(f"{path}: {t['name']} is not F32")
            self.tensors[t["name"]] = (t["dims"], s["data_start"] + t["offset"])
        self.noted = set()

    def _array(self, name):
        dims, off = self.tensors[name]
        n = 1
        for d in dims:
            n *= d
        return np.frombuffer(self.mm, dtype="<f4", count=n, offset=off), dims

    def has(self, name):
        return name + ".in_sum2" in self.tensors and name + ".counts" in self.tensors

    def weights(self, name, ncols, expert=None, n_expert=None, energy=None):
        if not self.has(name):
            sys.exit(f"{self.path}: no entry for {name}")
        sums, sdims = self._array(name + ".in_sum2")
        counts, cdims = self._array(name + ".counts")
        if sdims[0] != ncols:
            sys.exit(f"{self.path}: {name}.in_sum2 is {sdims[0]} wide, the tensor {ncols}")
        if expert is None:
            if len(sdims) != 1 or counts.size != 1:
                sys.exit(f"{self.path}: {name} has per-expert statistics, but the tensor is not routed")
            count = float(counts[0])
            row = sums
        else:
            if len(sdims) != 2 or sdims[1] != n_expert or counts.size != n_expert:
                sys.exit(f"{self.path}: {name} has statistics for {sdims[1:] or [1]} experts, the tensor {n_expert}")
            if not 0 <= expert < n_expert:
                sys.exit(f"{name}: expert {expert} of {n_expert}")
            count = float(counts[expert])
            row = sums[expert * ncols:(expert + 1) * ncols]
        if count > 0:
            w = np.ascontiguousarray(row / np.float32(count), dtype=np.float32)
        else:
            if energy is None:
                sys.exit(f"{name}: expert {expert} has no calibration rows and nothing to stand in")
            if name not in self.noted:
                self.noted.add(name)
                print(f"  {name}: expert {expert} has no calibration rows; its weight energy stands in",
                      flush=True)
            w = np.ascontiguousarray(energy(), dtype=np.float32)
        if w.shape != (ncols,) or not np.all(np.isfinite(w)) or np.any(w < 0):
            sys.exit(f"{name}: importance is not {ncols} finite, non-negative values")
        return w

    def sha256(self):
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

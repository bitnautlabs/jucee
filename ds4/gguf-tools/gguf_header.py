import struct
import sys

GGUF_TYPE_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPE_LAYOUT = {
    0: (1, 4), 1: (1, 2), 30: (1, 2),
    2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
    27: (1, 8), 28: (1, 8), 29: (256, 56), 39: (32, 17), 43: (1, 1),
}


class Reader:
    def __init__(self, f):
        self.f = f

    def u(self, fmt):
        n = struct.calcsize("<" + fmt)
        b = self.f.read(n)
        if len(b) != n:
            sys.exit(f"{getattr(self.f, 'name', 'file')}: the header ends early")
        return struct.unpack("<" + fmt, b)[0]

    def string(self):
        return self.f.read(self.u("Q")).decode("utf-8", "replace")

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

    def full_value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u("I")
            n = self.u("Q")
            return [self.full_value(et) for _ in range(n)]
        return self.value(t)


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


def align_up(x, a):
    return (x + a - 1) // a * a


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
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": off,
                            "bytes": tensor_bytes(ttype, dims, name)})
        info_end = f.tell()
        f.seek(kv_start)
        kv_bytes = f.read(kv_end - kv_start)
    return {"version": version, "kv_bytes": kv_bytes, "n_kv": n_kv, "alignment": alignment,
            "tensors": tensors, "data_start": align_up(info_end, alignment)}


def pad_to(f, alignment):
    pos = f.tell()
    pad = (alignment - pos % alignment) % alignment
    if pad:
        f.write(b"\0" * pad)

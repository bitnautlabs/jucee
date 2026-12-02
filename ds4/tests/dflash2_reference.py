#!/usr/bin/env python3

import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover
    mx = None


class TargetTensor:
    def __init__(self, path, info, data_start):
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.cols, self.rows = info["dims"][0], info["dims"][1]
        self.type = info["type"]
        self.base = data_start + info["offset"]
        if self.type not in (8, 30):
            sys.exit(f"dflash2_reference: target tensor type {self.type} is not Q8_0 or BF16")

    def rows_f32(self, r0, n):
        if self.type == 30:
            raw = np.frombuffer(self.mm, dtype=np.uint16, count=n * self.cols,
                                offset=self.base + r0 * self.cols * 2)
            return (raw.astype(np.uint32) << 16).view(np.float32).reshape(n, self.cols)
        nb = self.cols // 32
        raw = np.frombuffer(self.mm, dtype=np.uint8, count=n * nb * 34,
                            offset=self.base + r0 * nb * 34).reshape(n * nb, 34)
        d = raw[:, :2].copy().view(np.float16).astype(np.float32)
        q = raw[:, 2:].copy().view(np.int8).astype(np.float32)
        return (q * d).reshape(n, self.cols)


def load_target(path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-tools"))
    from gguf_bf16_to_q8_0 import parse
    p = parse(path)
    t = {x["name"]: x for x in p["tensors"]}
    return (TargetTensor(path, t["token_embd.weight"], p["data_start"]),
            TargetTensor(path, t["output.weight"], p["data_start"]))


def rms(x, w, eps):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, positions, theta):
    d = x.shape[-1]
    half = d // 2
    inv = mx.power(theta, -mx.arange(0, half, dtype=mx.float32) * 2.0 / d)
    ang = positions.astype(mx.float32)[:, None] * inv[None, :]
    cos, sin = mx.cos(ang)[:, None, :], mx.sin(ang)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def grouped_dynamic_convolve(hidden, dynamic, base, group_size):
    length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(length, groups, group_size)
    dynamic = dynamic.reshape(length, base.shape[0], groups, 1)
    output = mx.zeros_like(blocks)
    for offset in range(base.shape[0]):
        values = blocks if offset == 0 else mx.concatenate(
            (mx.zeros_like(blocks[:offset]), blocks[:-offset]), axis=0)
        kernel = base[offset].reshape(1, groups, group_size)
        output = output + kernel * values
        output = output + dynamic[:, offset] * values
    return output.reshape(hidden.shape)


class Drafter:
    def __init__(self, src):
        self.cfg = json.load(open(os.path.join(src, "config.json")))
        self.dcfg = self.cfg["dflash_config"]
        w = mx.load(os.path.join(src, "model.safetensors"))
        self.w = {k: v.astype(mx.float32) for k, v in w.items()}
        c = self.cfg
        self.eps = c["rms_norm_eps"]
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        rp = c.get("rope_parameters") or c.get("rope_scaling") or {}
        self.theta = float(c.get("rope_theta", rp.get("rope_theta", 10000.0)))
        self.window = c["sliding_window"] if "sliding_attention" in (c.get("layer_types") or []) else None
        self.gs = self.dcfg["conv_group_size"]
        self.k = self.dcfg["conv_kernel_size"]

    def conv_prepare(self, pre, x):
        groups = x.shape[-1] // self.gs
        dyn = (x @ self.w[pre + "kernel_projection.weight"].T).reshape(x.shape[0], 2, self.k, groups)
        base = self.w[pre + "base_kernel"]
        return grouped_dynamic_convolve(x, dyn[:, 0], base[0], self.gs), dyn[:, 1]

    def conv_finish(self, pre, x, dyn):
        return grouped_dynamic_convolve(x, dyn, self.w[pre + "base_kernel"][1], self.gs)

    def attention(self, i, x, h_ctx, ctx_pos, blk_pos):
        p = f"layers.{i}.self_attn."
        W = self.w
        L, S = x.shape[0], h_ctx.shape[0]
        q = (x @ W[p + "q_proj.weight"].T).reshape(L, self.nh, self.hd)
        kc = (h_ctx @ W[p + "k_proj.weight"].T).reshape(S, self.nkv, self.hd)
        vc = (h_ctx @ W[p + "v_proj.weight"].T).reshape(S, self.nkv, self.hd)
        kb = (x @ W[p + "k_proj.weight"].T).reshape(L, self.nkv, self.hd)
        vb = (x @ W[p + "v_proj.weight"].T).reshape(L, self.nkv, self.hd)
        q = rope(rms(q, W[p + "q_norm.weight"], self.eps), blk_pos, self.theta)
        kc = rope(rms(kc, W[p + "k_norm.weight"], self.eps), ctx_pos, self.theta)
        kb = rope(rms(kb, W[p + "k_norm.weight"], self.eps), blk_pos, self.theta)
        keys = mx.concatenate([kc, kb], axis=0)
        vals = mx.concatenate([vc, vb], axis=0)
        rep = self.nh // self.nkv
        keys = mx.repeat(keys, rep, axis=1).transpose(1, 0, 2)
        vals = mx.repeat(vals, rep, axis=1).transpose(1, 0, 2)
        qh = q.transpose(1, 0, 2)
        scores = (qh @ keys.transpose(0, 2, 1)) * (self.hd ** -0.5)
        kpos = mx.concatenate([ctx_pos, blk_pos])
        is_ctx = mx.arange(S + L) < S
        visible = mx.logical_not(is_ctx)[None, :]
        if self.window:
            visible = visible | (is_ctx[None, :] & ((blk_pos[:, None] - kpos[None, :]) < self.window))
        else:
            visible = visible | is_ctx[None, :]
        scores = mx.where(visible[None], scores, -mx.inf)
        out = mx.softmax(scores, axis=-1) @ vals
        out = out.transpose(1, 0, 2).reshape(L, self.nh * self.hd)
        return out @ W[p + "o_proj.weight"].T

    def hidden(self, block_x, features, ctx_pos, blk_pos):
        W = self.w
        h_ctx = rms(features @ W["fc.weight"].T, W["hidden_norm.weight"], self.eps)
        x = block_x
        for i in range(self.cfg["num_hidden_layers"]):
            p = f"layers.{i}."
            residual = x
            y, kern = self.conv_prepare(p + "attention_conv.", rms(x, W[p + "input_layernorm.weight"], self.eps))
            x = residual + self.conv_finish(p + "attention_conv.",
                                            self.attention(i, y, h_ctx, ctx_pos, blk_pos), kern)
            residual = x
            y, kern = self.conv_prepare(p + "mlp_conv.", rms(x, W[p + "post_attention_layernorm.weight"], self.eps))
            m = (mx.sigmoid(y @ W[p + "mlp.gate_proj.weight"].T) * (y @ W[p + "mlp.gate_proj.weight"].T)) * \
                (y @ W[p + "mlp.up_proj.weight"].T)
            x = residual + self.conv_finish(p + "mlp_conv.", m @ W[p + "mlp.down_proj.weight"].T, kern)
        return rms(x[1:], W["norm.weight"], self.eps)

    def select(self, hidden_proj, cand, unary, anchor):
        pred = self.w["candidate_selector.predecessor_codebook"]
        succ = self.w["candidate_selector.successor_codebook"]
        out, prev = [], anchor
        for t in range(hidden_proj.shape[0]):
            edges = mx.sum(pred[prev][None, :] * hidden_proj[t][None, :] *
                           succ[mx.array(cand[t])], axis=-1)
            scores = np.array(mx.array(unary[t]) + edges)
            prev = int(cand[t][int(np.argmax(scores))])
            out.append(prev)
        return out


def read_commits(path):
    records = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                break
            pos, rows, width = struct.unpack("<3I", hdr)
            data = np.frombuffer(f.read(rows * width * 4), dtype=np.float32).reshape(rows, width)
            records.append((pos, data))
    return records


def read_draft(path):
    with open(path, "rb") as f:
        pos, n, ctx_lo, first, E, K, R, commits = struct.unpack("<8I", f.read(32))
        m = n - 1
        hidden = np.frombuffer(f.read(m * E * 4), dtype=np.float32).reshape(m, E)
        topv = np.frombuffer(f.read(m * K * 4), dtype=np.float32).reshape(m, K)
        topi = np.frombuffer(f.read(m * K * 4), dtype=np.int32).reshape(m, K)
        sel = np.frombuffer(f.read(m * R * 4), dtype=np.float32).reshape(m, R)
    return dict(pos=pos, n=n, ctx_lo=ctx_lo, first=first, commits=commits,
                hidden=hidden, topv=topv, topi=topi, sel=sel)


def read_picks(path):
    picks = {}
    if not os.path.exists(path):
        return picks
    with open(path, "rb") as f:
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            pos, m = struct.unpack("<2i", hdr)
            picks.setdefault(pos, np.frombuffer(f.read(4 * m), dtype=np.int32).tolist())
    return picks


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def commit_rows(path):
    rows = {}
    for pos, data in read_commits(path):
        for r in range(data.shape[0]):
            rows[pos + r] = data[r]
    return rows


def commits_equal(dir_a, dir_b, tol):
    a = commit_rows(os.path.join(dir_a, "commit.bin"))
    b = commit_rows(os.path.join(dir_b, "commit.bin"))
    both = sorted(set(a) & set(b))
    fail = False
    lone = []
    if a and b:
        lo, hi = max(min(a), min(b)), min(max(a), max(b))
        lone = [p for p in range(lo, hi + 1) if (p in a) != (p in b)]
    equal = differ = 0
    max_abs = max_rel = 0.0
    for p in both:
        x, y = a[p], b[p]
        if x.shape != y.shape:
            differ += 1
            fail = True
            print(f"position {p}: rows of {x.shape[0]} and {y.shape[0]} floats")
            continue
        if x.tobytes() == y.tobytes():
            equal += 1
            continue
        differ += 1
        diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
        scale = np.maximum(np.abs(x), np.abs(y)).astype(np.float64)
        row_abs = float(np.nanmax(diff)) if diff.size else 0.0
        row_rel = float(np.nanmax(np.where(scale > 0, diff / np.where(scale > 0, scale, 1.0), 0.0)))
        max_abs, max_rel = max(max_abs, row_abs), max(max_rel, row_rel)
        if tol == 0.0 or not row_abs <= tol:
            fail = True
    print(f"positions in A {len(a)}, in B {len(b)}, in both {len(both)}, "
          f"in only one inside the common range {len(lone)}")
    if lone:
        print(f"first position in only one inside the common range: {lone[0]} ({'A' if lone[0] in a else 'B'})")
    print(f"rows bit-equal {equal}, rows not equal {differ}, max abs diff {max_abs:.6g}, max relative diff {max_rel:.6g}")
    if lone or not both:
        fail = True
    print("result FAIL" if fail else "result ok")
    sys.exit(1 if fail else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commits-equal", nargs=2, metavar=("DIR_A", "DIR_B"))
    ap.add_argument("--draft")
    ap.add_argument("--target")
    ap.add_argument("--dump")
    ap.add_argument("--tol", type=float)
    args = ap.parse_args()
    if args.commits_equal:
        commits_equal(args.commits_equal[0], args.commits_equal[1], args.tol if args.tol is not None else 0.0)
    if not (args.draft and args.target and args.dump):
        ap.error("--draft, --target and --dump are required unless --commits-equal is given")
    if mx is None:
        sys.exit("dflash2_reference: needs mlx (pip install mlx)")
    if args.tol is None:
        args.tol = 0.02

    drafter = Drafter(args.draft)
    embd, output = load_target(args.target)
    commits = read_commits(os.path.join(args.dump, "commit.bin"))
    picks = read_picks(os.path.join(args.dump, "picks.bin"))
    drafts = sorted(glob.glob(os.path.join(args.dump, "draft_*.bin")),
                    key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    mask = drafter.dcfg["mask_token_id"]
    K = drafter.dcfg["selector_top_k"]
    fail = 0
    if not drafts:
        print("FAIL: the dump holds no draft passes")
        fail = 1
    for path in drafts:
        d = read_draft(path)
        name = os.path.basename(path)
        if d["n"] < 2:
            print(f"FAIL: {name}: no drafted rows")
            fail = 1
            continue
        rows = {}
        for pos, data in commits[:d["commits"]]:
            for r in range(data.shape[0]):
                rows[pos + r] = data[r]
        need = range(d["ctx_lo"], d["pos"])
        missing = [p for p in need if p not in rows]
        if missing:
            print(f"FAIL: {name}: context position {missing[0]} was never committed")
            fail = 1
            continue
        feats = mx.array(np.stack([rows[p] for p in need])) if len(need) else \
            mx.zeros((0, commits[0][1].shape[1]))
        ctx_pos = mx.array(np.arange(d["ctx_lo"], d["pos"], dtype=np.int32))
        blk_pos = mx.array(np.arange(d["pos"], d["pos"] + d["n"], dtype=np.int32))
        tok = [d["first"]] + [mask] * (d["n"] - 1)
        block_x = mx.array(np.stack([embd.rows_f32(t, 1)[0] for t in tok]))
        h = drafter.hidden(block_x, feats, ctx_pos, blk_pos)
        mx.eval(h)
        h_np = np.array(h)
        err_h = rel(d["hidden"], h_np)
        logits = np.empty((h_np.shape[0], output.rows), dtype=np.float32)
        for r0 in range(0, output.rows, 16384):
            n = min(16384, output.rows - r0)
            logits[:, r0:r0 + n] = np.array(h @ mx.array(output.rows_f32(r0, n)).T)
        ref_topi = np.argsort(-logits, axis=1)[:, :K]
        overlap = min(len(set(ref_topi[t]) & set(d["topi"][t])) for t in range(h_np.shape[0]))
        sel_ref = np.array(h @ drafter.w["candidate_selector.hidden_projection.weight"].T)
        err_sel = rel(d["sel"], sel_ref)
        ref_from_engine = drafter.select(mx.array(d["sel"]), d["topi"], d["topv"], d["first"])
        ref_own = drafter.select(mx.array(sel_ref),
                                 ref_topi, np.take_along_axis(logits, ref_topi, axis=1), d["first"])
        engine_picks = picks.get(d["pos"])
        ok = err_h <= args.tol and err_sel <= args.tol and overlap >= min(14, K) and \
            engine_picks is not None and engine_picks == ref_from_engine
        agree_own = sum(int(a == b) for a, b in zip(ref_own, engine_picks or []))
        print(f"{name} pos={d['pos']} rows={d['n']} ctx={len(need)} hidden_rel={err_h:.2e} "
              f"sel_rel={err_sel:.2e} top{K}_overlap_min={overlap} "
              f"selector_same={engine_picks == ref_from_engine} "
              f"picks_vs_reference_end_to_end={agree_own}/{d['n'] - 1} {'ok' if ok else 'FAIL'}")
        if not ok:
            fail = 1
    print("result ok" if not fail else "result FAIL")
    sys.exit(fail)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import struct
import sys

import numpy as np

GGUF_TYPES = {0: "F32", 1: "F16", 30: "BF16"}


def read_exact(fp, n, label):
    b = fp.read(n)
    if len(b) != n:
        raise ValueError(f"truncated read of {label}")
    return b


def read_u32(fp, label):
    return struct.unpack("<I", read_exact(fp, 4, label))[0]


def read_u64(fp, label):
    return struct.unpack("<Q", read_exact(fp, 8, label))[0]


def read_gguf_string(fp, label):
    n = read_u64(fp, f"{label} length")
    if n > 1 << 30:
        raise ValueError(f"unreasonable {label} length {n}")
    return read_exact(fp, n, label).decode("utf-8")


def skip_gguf_value(fp, vtype):
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype == 8:
        fp.seek(read_u64(fp, "strlen"), 1)
        return
    if vtype == 9:
        et = read_u32(fp, "etype")
        count = read_u64(fp, "acount")
        if et == 8:
            for _ in range(count):
                fp.seek(read_u64(fp, "strlen"), 1)
            return
        sz = scalar.get(et)
        if sz is None:
            raise ValueError(f"unsupported array element type {et}")
        fp.seek(count * sz, 1)
        return
    sz = scalar.get(vtype)
    if sz is None:
        raise ValueError(f"unsupported value type {vtype}")
    fp.seek(sz, 1)


def load_tensors(path):
    out = {}
    with open(path, "rb") as fp:
        if read_exact(fp, 4, "magic") != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        read_u32(fp, "version")
        n_tensors = read_u64(fp, "n_tensors")
        n_kv = read_u64(fp, "n_kv")
        for _ in range(n_kv):
            read_gguf_string(fp, "key")
            vtype = read_u32(fp, "mtype")
            skip_gguf_value(fp, vtype)
        headers = []
        for _ in range(n_tensors):
            name = read_gguf_string(fp, "tname")
            nd = read_u32(fp, "ndims")
            dims = [read_u64(fp, "dim") for _ in range(nd)]
            ttype = read_u32(fp, "ttype")
            offset = read_u64(fp, "offset")
            headers.append((name, dims, ttype, offset))
        data_base = fp.tell()
        data_base = (data_base + 31) // 32 * 32
        for (name, dims, ttype, offset) in headers:
            nbytes = 2 if ttype in (1, 30) else 4
            n_elem = int(np.prod(dims))
            fp.seek(data_base + offset)
            raw = np.frombuffer(fp.read(nbytes * n_elem), dtype=np.uint8)
            if ttype == 30:
                lo = raw[0::2].astype(np.uint16)
                hi = raw[1::2].astype(np.uint16)
                v = (hi.astype(np.uint32) << 8) | lo.astype(np.uint32)
                f32 = v << 16
                arr = f32.view(np.float32).reshape(dims).astype(np.float32)
            elif ttype == 1:
                arr = raw.view(np.float16).reshape(dims).astype(np.float32)
            else:
                arr = raw.view(np.float32).reshape(dims).astype(np.float32)
            out[name] = (dims, arr, GGUF_TYPES.get(ttype, str(ttype)))
    return out


def load_config(path):
    with open(path) as f:
        c = json.load(f)
    tc = c.get("text_config", c)
    return tc


def cfg(c, *keys):
    for k in keys:
        if k in c:
            return c[k]
    raise KeyError(keys)


def rms_norm_1p(x, w, eps=1e-6):
    var = np.mean(np.square(x), axis=-1, keepdims=True)
    x = x * np.reciprocal(np.sqrt(var + eps))
    return x * (1.0 + w)


def rms_norm_plain(x, w, eps=1e-6):
    var = np.mean(np.square(x), axis=-1, keepdims=True)
    x = x * np.reciprocal(np.sqrt(var + eps))
    return x * w


def l2norm(x, eps=1e-6):
    inv = np.reciprocal(np.sqrt(np.sum(np.square(x), axis=-1, keepdims=True) + eps))
    return x * inv


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def silu(x):
    return x * sigmoid(x)


def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def matmul(x, w):
    return np.matmul(x, w)


def rsqrt(x):
    return np.reciprocal(np.sqrt(x))


def run_forward(tensors, tc, ids):
    B = 1
    T = len(ids)
    H = cfg(tc, "hidden_size")
    n_layers = cfg(tc, "num_hidden_layers")
    n_attn_heads = cfg(tc, "num_attention_heads")
    n_kv_heads = cfg(tc, "num_key_value_heads")
    head_dim = cfg(tc, "head_dim")
    inter = cfg(tc, "intermediate_size")
    eps = cfg(tc, "rms_norm_eps")
    rope = cfg(tc, "rope_parameters")
    partial = rope["partial_rotary_factor"]
    rotary_dim = int(head_dim * partial)
    layer_types = cfg(tc, "layer_types")

    token_embd = tensors["token_embd.weight"][1]
    output_norm = tensors["output_norm.weight"][1]

    x = token_embd[:, ids].T.reshape(B, T, H)

    theta = rope["rope_theta"]
    inv_freq = 1.0 / (theta ** (np.arange(0, rotary_dim, 2).astype(np.float64) / rotary_dim))
    inv_freq = inv_freq.astype(np.float32)
    pos = np.arange(T, dtype=np.float32).reshape(1, 1, 1, T)
    inv_exp = inv_freq.reshape(1, 1, rotary_dim // 2, 1).astype(np.float32)
    freqs = inv_exp * pos
    freqs = np.transpose(freqs, (0, 1, 3, 2))
    freqs_t = freqs[0, 0]
    emb = np.concatenate([freqs_t, freqs_t], axis=-1)
    cos = np.cos(emb)
    sin = np.sin(emb)

    causal = np.tril(np.ones((T, T), dtype=np.float32))
    causal = np.where(causal > 0, 0.0, -np.inf).astype(np.float32)

    layer_scores = []
    gdn_states = []

    for li in range(n_layers):
        base = f"blk.{li}."
        lt = layer_types[li]

        residual = x
        x = rms_norm_1p(x, tensors[base + "attn_norm.weight"][1], eps)

        if lt == "full_attention":
            q_w = tensors[base + "attn_q.weight"][1]
            k_w = tensors[base + "attn_k.weight"][1]
            v_w = tensors[base + "attn_v.weight"][1]
            o_w = tensors[base + "attn_output.weight"][1]
            qn = tensors[base + "attn_q_norm.weight"][1]
            kn = tensors[base + "attn_k_norm.weight"][1]
            qg = matmul(x, q_w).reshape(B, T, n_attn_heads, head_dim * 2)
            q = qg[..., :head_dim]
            gate = qg[..., head_dim:]
            k = matmul(x, k_w).reshape(B, T, n_kv_heads, head_dim)
            v = matmul(x, v_w).reshape(B, T, n_kv_heads, head_dim)

            q = rms_norm_1p(q, qn, eps)
            k = rms_norm_1p(k, kn, eps)

            def rot(h):
                x1 = h[..., :rotary_dim // 2]
                x2 = h[..., rotary_dim // 2:rotary_dim]
                return np.concatenate([-x2, x1], axis=-1)
            q_rot = rot(q[..., :rotary_dim])
            k_rot = rot(k[..., :rotary_dim])
            c = cos[None, :, None, :]
            s = sin[None, :, None, :]
            q_rot = np.concatenate([q[..., :rotary_dim] * c + q_rot * s, q[..., rotary_dim:]], axis=-1)
            k_rot = np.concatenate([k[..., :rotary_dim] * c + k_rot * s, k[..., rotary_dim:]], axis=-1)
            q, k = q_rot, k_rot

            n_rep = n_attn_heads // n_kv_heads
            k = np.repeat(k, n_rep, axis=2)
            v = np.repeat(v, n_rep, axis=2)

            scale = head_dim ** -0.5
            scores = np.einsum("bqhd,bkhd->bhqk", q, k) * scale
            scores = scores + causal.reshape(1, 1, T, T)
            attn_w = softmax(scores, axis=-1)
            v = v.transpose(0, 2, 1, 3)
            ctx = np.matmul(attn_w, v)
            ctx = np.transpose(ctx, (0, 2, 1, 3)).reshape(B, T, 2048)
            ctx = ctx * sigmoid(gate.reshape(B, T, n_attn_heads * head_dim))
            ctx = matmul(ctx, o_w)
            x = ctx + residual
            layer_scores.append(np.max(attn_w[0, :, T - 1, :T], axis=0).reshape(-1))
        else:
            in_qkv = tensors[base + "gdn_in_proj_qkv.weight"][1]
            in_z = tensors[base + "gdn_in_proj_z.weight"][1]
            in_a = tensors[base + "gdn_in_proj_a.weight"][1]
            in_b = tensors[base + "gdn_in_proj_b.weight"][1]
            conv_w = tensors[base + "gdn_conv1d.weight"][1]
            a_log_w = tensors[base + "gdn_a_log.weight"][1]
            dt_bias_w = tensors[base + "gdn_dt_bias.weight"][1]
            gdn_norm = tensors[base + "gdn_norm.weight"][1]
            o_w = tensors[base + "gdn_output.weight"][1]

            n_v_heads = in_a.shape[1]
            key_dim = 128
            v_dim = 128
            conv_dim = 6144
            k_hd = key_dim

            mixed = matmul(x, in_qkv)
            mixed_c = np.zeros((B, T, conv_dim), dtype=np.float32)
            for t in range(T):
                for o in range(conv_dim):
                    acc = 0.0
                    for kk in range(4):
                        if t - kk >= 0:
                            acc += conv_w[3 - kk, o] * mixed[0, t - kk, o]
                    mixed_c[0, t, o] = acc

            q = mixed_c[..., :n_v_heads * key_dim].reshape(B, T, n_v_heads, key_dim)
            k = mixed_c[..., n_v_heads * key_dim:2 * n_v_heads * key_dim].reshape(B, T, n_v_heads, key_dim)
            v = mixed_c[..., 2 * n_v_heads * key_dim:].reshape(B, T, n_v_heads, v_dim)
            z = matmul(x, in_z).reshape(B, T, n_v_heads, v_dim)
            a = matmul(x, in_a)
            b = matmul(x, in_b)

            a_log = a_log_w.reshape(1, 1, 16)
            a_b = a + dt_bias_w.reshape(1, 1, 16)
            g = -np.exp(a_log) * np.log1p(np.exp(a_b))
            beta = sigmoid(b)

            q = l2norm(q, 1e-6)
            k = l2norm(k, 1e-6)
            scale = 1.0 / (key_dim ** 0.5)
            q = q * scale

            state = np.zeros((B, n_v_heads, k_hd, v_dim), dtype=np.float32)
            out = np.zeros((B, T, n_v_heads, v_dim), dtype=np.float32)
            for t in range(T):
                qt = q[:, t]
                kt = k[:, t]
                vt = v[:, t]
                gt = np.exp(g[:, t]).reshape(B, n_v_heads, 1, 1)
                bt = beta[:, t].reshape(B, n_v_heads, 1)
                state = state * gt
                kv_mem = np.sum(state * kt.reshape(B, n_v_heads, 128, 1), axis=2)
                delta = (vt - kv_mem) * bt
                state = state + kt.reshape(B, n_v_heads, 128, 1) * delta.reshape(B, n_v_heads, 1, 128)
                out[:, t] = np.sum(state * qt.reshape(B, n_v_heads, 128, 1), axis=2)

            core = out.reshape(B, T, n_v_heads, v_dim)
            core = rms_norm_plain(core, gdn_norm, eps)
            core = core * silu(z.reshape(B, T, n_v_heads, v_dim))
            core = core.reshape(B, T, n_v_heads * v_dim)
            x = matmul(core, o_w) + residual
            gdn_states.append(np.asarray(state, dtype=np.float32).reshape(-1))

        mlp_res = x
        x = rms_norm_1p(x, tensors[base + "ffn_norm.weight"][1], eps)
        gate_w = tensors[base + "ffn_gate.weight"][1]
        up_w = tensors[base + "ffn_up.weight"][1]
        down_w = tensors[base + "ffn_down.weight"][1]
        prod = silu(matmul(x, gate_w)) * matmul(x, up_w)
        dout = matmul(silu(matmul(x, gate_w)) * matmul(x, up_w), down_w)
        x = dout + mlp_res

    x = rms_norm_1p(x, output_norm, eps)
    logits = matmul(x, token_embd)
    per_token = []
    for t in range(T):
        row = logits[0, t]
        k = min(64, row.shape[0])
        idx = np.argsort(-row)[:k]
        per_token.append({"indices": idx.tolist(), "values": row[idx].tolist()})

    return {
        "top_logits": per_token,
        "gdn_states": [s.tolist() for s in gdn_states],
        "layer_scores": [s.tolist() for s in layer_scores],
        "final_hidden": x.reshape(-1).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("tokens", help="JSON file with {\"ids\":[...]}")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default="gguf-tools/data/qwen35-08b/config.json")
    args = ap.parse_args()

    tc = load_config(args.config)
    ids = json.load(open(args.tokens))["ids"]
    tensors = load_tensors(args.gguf)
    res = run_forward(tensors, tc, ids)

    H = cfg(tc, "hidden_size")
    assert tensors["token_embd.weight"][1].shape[0] == H

    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f)
    else:
        print(json.dumps(res))


if __name__ == "__main__":
    main()

# Qwen3.5-0.8B numerical-gate reference (Phase 2)

Authoritative forward-pass equations extracted from the official HF model source
(`/Applications/oMLX.app/.../transformers/models/qwen3_5/modeling_qwen3_5.py`,
transformers 4.57.0.dev0) and the pinned checkpoint `config.json`
(`gguf-tools/data/qwen35-08b/`). The Python numerical reference and the C port
must both implement exactly this math, reading the unquantized reference GGUF
`gguf/Qwen3.5-0.8B-BF16-ref.gguf`.

## Configuration (text model)

```
num_hidden_layers        = 24
hidden_size              = 1024
intermediate_size        = 3584
num_attention_heads      = 8
num_key_value_heads      = 2
head_dim                 = 256
attention_bias           = False
attention_dropout        = 0.0
attn_output_gate         = True
linear_num_key_heads     = 16
linear_num_value_heads   = 16
linear_key_head_dim      = 128
linear_value_head_dim    = 128
linear_conv_kernel_dim   = 4
rms_norm_eps             = 1e-6
hidden_act               = silu
vocab_size               = 248320
tie_word_embeddings      = True
full_attention_interval  = 4
max_position_embeddings  = 262144
rope.theta               = 1e7
rope.partial_rotary_factor = 0.25
rope.mrope_section       = [11, 11, 10]
rope.mrope_interleaved   = True
```

Layer types: `linear_attention` at layers 0,1,2; `full_attention` at layers
3,7,11,15,19,23 (every 4th layer, 6 total). All other layers GDN.

## Embedding and final head

`token_embd.weight [1024, 248320]` (BF16). Inputs `x = embed_tokens(ids)`.
Since `tie_word_embeddings`, the LM head reuses the embedding matrix:
`logits = x_last @ token_embd.weight^T`.
Final norm: `y = norm(hidden)` where `norm` is RMSNorm with `1 + weight`.

## RMSNorm

For input `x` (float32):
```
variance = mean(x^2, -1)
y = x * rsqrt(variance + eps)          # eps = 1e-6
y = y * (1 + weight)                    # weight is a learned per-channel vector
```
Note the `(1 + weight)` scaling — Qwen3.5 differs from Llama's plain weight.

## RMSNormGated (GDN output norm)

```
variance = mean(x^2, -1)
x_n = x * rsqrt(variance + eps)
x_n = weight * x_n                       # plain weight multiply (no 1+)
y = x_n * silu(gate)                     # gate is the z vector (see below)
```

## Rotary embedding (mrope, interleaved)

`head_dim = 256`, `dim = head_dim * partial_rotary_factor = 64`.
```
inv_freq = 1.0 / (theta ** (arange(0, 64, 2).float() / 64))   # 32 values, theta=1e7
position_ids (text): arange(seq_len) + past_seen (view(1,1,-1).expand(4,B,seq))
  -> for text-only, rows T,H,W are identical
inv_freq_expanded = inv_freq[None,None,:,None].expand(3, B, 32, 1)
position_ids_expanded = position_ids[:,:,None,:].float()      # (3, B, 1, seq)
freqs = (inv_freq_expanded @ position_ids_expanded).transpose(2,3)
       # (3, B, seq, 32)
freqs = apply_interleaved_mrope(freqs, mrope_section=[11,11,10])
emb = cat((freqs, freqs), dim=-1)        # (B, seq, 64)
cos = emb.cos(); sin = emb.sin()         # attention_scaling = 1.0
```
`apply_interleaved_mrope`: start with `freqs_t = freqs[0]`; for dim in {1,2},
`idx = slice(offset, length=section[dim]*3, step=3)` with offset 1 then 2;
`freqs_t[..., idx] = freqs[dim, ..., idx]`. For text-only (T=H=W) this is a
permutation with no value change.

`rotate_half(x) = cat([-x2, x1])` where x1 = first half, x2 = second half.
`apply_rotary_pos_emb` (unsqueeze_dim=1): only the first `rotary_dim = 64`
columns are rotated; the rest pass through:
```
q_rot = q[..., :64]; q_pass = q[..., 64:]
q_embed = (q_rot*cos) + (rotate_half(q_rot)*sin)   # cos/sin shaped (B, seq, 64)
q_embed = cat([q_embed, q_pass], -1)
```

## Full-attention layer (layers 3,7,11,15,19,23)

Shapes (from GGUF `blk.N.attn_*`):
- `attn_q.weight [1024, 4096]` → q_proj: 8 heads × 256 × 2 (query+gate)
- `attn_k.weight [1024, 512]`  → k_proj: 2 KV heads × 256
- `attn_v.weight [1024, 512]`  → v_proj: 2 KV heads × 256
- `attn_o.weight [2048, 1024]` → o_proj
- `attn_q_norm.weight [256]`, `attn_k_norm.weight [256]` (QK-norm, RMSNorm 1+weight)

Forward (no cache, prefill):
```
q, gate = chunk(q_proj(x).view(B,T,8,512), 2, dim=-1)  # q:(B,T,8,256) gate:(B,T,8,256)
q = q_norm(q.view(B,T,8,256)).transpose(1,2)  # (B,8,T,256)
k = k_norm(k_proj(x).view(B,T,2,256)).transpose(1,2)   # (B,2,T,256)
v = v_proj(x).view(B,T,2,256).transpose(1,2)           # (B,2,T,256)
q,k = apply_rotary_pos_emb(q,k,cos,sin)                # cos/sin (B,T,64)
key_states = repeat_kv(k, groups=4)  # 8 heads
value_states = repeat_kv(v, groups=4)
attn_weights = (q @ key_states^T) * (head_dim^-0.5)     # scaling = 1/sqrt(256)
attn_weights = attn_weights + causal_mask              # 0 / -inf lower triangle
attn_weights = softmax(attn_weights, -1, float32)
attn_output = attn_weights @ value_states              # (B,8,T,256)
attn_output = attn_output.transpose(1,2).contiguous().view(B,T,8*256)
attn_output = attn_output * sigmoid(gate)
attn_output = o_proj(attn_output)                      # (B,T,1024)
```
Causal mask (full prefill, no padding, no cache): `mask[i][j] = 0 if j<=i else -inf`.

## GDN layer (all other layers)

Shapes (from GGUF `blk.N.gdn_*`):
- `gdn_in_proj_qkv.weight [1024, 6144]`  → in_proj_qkv: key_dim*2+value_dim
  where key_dim = 16*128 = 2048, value_dim = 16*128 = 2048 → conv_dim = 6144
- `gdn_in_proj_z.weight [1024, 2048]`    → in_proj_z: value_dim
- `gdn_in_proj_a.weight [1024, 16]`      → in_proj_a: num_v_heads
- `gdn_in_proj_b.weight [1024, 16]`      → in_proj_b: num_v_heads
- `gdn_conv1d.weight [6144, 1, 4]`, `gdn_conv1d.bias [6144]`
- `gdn_out.weight [2048, 1024]`          → out_proj
- `gdn_a_log [16]`, `gdn_dt_bias [16]` (per-head scalars; from GGUF, these are
  stored as 1-D tensors; verify exact GGUF tensor names)

Forward (prefill, no cache, no padding — `apply_mask_to_padding_states` is a
no-op when attention_mask is None):
```
mixed_qkv = in_proj_qkv(x)                    # (B,T,6144)
mixed_qkv = mixed_qkv.transpose(1,2)           # (B,6144,T)
z = in_proj_z(x)                               # (B,T,2048)
z = z.reshape(B,T,16,128)                      # (B,T,16,128)
b = in_proj_b(x)                               # (B,T,16)
a = in_proj_a(x)                               # (B,T,16)

# causal conv1d (groups=conv_dim, kernel 4, padding 3):
# weight [6144,1,4], bias [6144]
mixed_qkv = silu(conv1d(mixed_qkv)[..., :T])   # causal: only first T of padded out
# Conv1d is cross-correlation: weight tap 3 sees the current token, while
# taps 2, 1, 0 see the preceding three tokens respectively.
mixed_qkv = mixed_qkv.transpose(1,2)           # (B,T,6144)

query, key, value = split(mixed_qkv, [key_dim, key_dim, value_dim], -1)
query = query.reshape(B,T,16,128)
key   = key.reshape(B,T,16,128)
value = value.reshape(B,T,16,128)

beta = sigmoid(b)                              # (B,T,16)
g = -exp(A_log) * softplus(a + dt_bias)        # A_log, dt_bias are (16,) params
# num_v_heads == num_k_heads (16==16) so no repeat_interleave

# recurrent gated delta rule (reference torch implementation, float32):
query = l2norm(query, -1, eps=1e-6)   # q = q * rsqrt(sum(q^2,-1)+1e-6)
key   = l2norm(key,   -1, eps=1e-6)
# transpose to (B,16,T,128); scale = 1/sqrt(128); query = query*scale
core_attn_out = zeros(B,16,T,128)
state = zeros(B,16,128,128)
for i in range(T):
    q_t = query[:,:,i]          # (B,16,128)
    k_t = key[:,:,i]            # (B,16,128)
    v_t = value[:,:,i]          # (B,16,128)
    g_t = g[:,:,i].exp()[:, :, None, None]      # (B,16,1,1)
    beta_t = beta[:,:,i][:, :, None]            # (B,16,1)
    state = state * g_t
    kv_mem = (state * k_t.unsqueeze(-1)).sum(-2)   # (B,16,128)
    delta = (v_t - kv_mem) * beta_t                # (B,16,128)
    state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    core_attn_out[:,:,i] = (state * q_t.unsqueeze(-1)).sum(-2)

core_attn_out = core_attn_out.reshape(-1, 128)
z = z.reshape(-1, 128)
core_attn_out = RMSNormGated(core_attn_out, z)   # * silu(z)
core_attn_out = core_attn_out.reshape(B,T,2048)
out = out_proj(core_attn_out)                     # (B,T,1024)
```

The chunked FLA kernel and the torch recurrent loop are numerically equivalent
for a no-cache prefill; the C port uses the recurrent loop (the reference).

## Decoder layer

```
residual = x
h = input_layernorm(x)          # RMSNorm
h = attn(h) if full_attention else gdn(h)
h = residual + h
residual = h
h = post_attention_layernorm(h)  # RMSNorm
h = mlp(h)
h = residual + h
```
MLP: `silu(gate_proj(x)) * up_proj(x)`, then `down_proj`.

## Scorer score-capture contract

The scorer wraps attention so that, on each single-token lookahead step (the
lookahead token is decoded one at a time, so query has one row), it computes:
```
q = queries[:, :, -1:, :]        # last row of the lookahead query
s = (q @ keys^T) * scale          # scale from the attention module
s = softmax(s, -1, precise)
prompt_s = s[0, :, 0, :S]         # S = total draft prompt tokens
layer_scores.append(max(prompt_s, axis=0))   # max over heads
```
The `max` is over heads, giving one score per prompt token. Per lookahead step,
the scorer then takes `max` over layers; across steps, `mean` over steps. The
resulting `imp` vector (length S) is pooled (avg-pool kernel width 13) and
chunked (chunk 32) inside each eligible semantic message, then chunks are ranked
globally by smoothed mean score and the top `keep=0.25` are selected (plus
forced structural chunks). The selected ranges are merged with protected ranges
and joined with a delimiter to form the compressed prompt.

The numerical gate must verify the C port reproduces:
- intermediate GDN state and full-attention `attn_weights` (score capture)
- the final `imp` importance vector and the selected chunk set

against the Python reference on small deterministic fixtures.

## Fixture strategy (small, deterministic)

- A short token sequence (e.g. a real 32-token prefix) run through the full
  24-layer forward in both implementations.
- Compare GDN per-layer recurrent output, full-attention softmax scores, and
  final logits within a tight tolerance (BF16 weights are identical in both,
  so the comparison is float32-vs-float32 arithmetic; expect ~1e-5).
- The 12-token parity gate is green: scoring outputs (`final_hidden`,
  `layer_scores`, `top_logits`) match to ~1e-4, and the internal recurrent
  `gdn_states` (a diagnostic that amplifies float32 accumulation through
  12-token × 24-layer recurrences) match to ~5e-3. Top-k index swaps at the
  selection boundary (logit gaps ~1e-6) are float noise.
- Then run the scorer's selection math on the captured importance to confirm
  the same chunks are selected.

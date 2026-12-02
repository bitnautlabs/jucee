# Native Qwen draft support for speculative prefill

This document is the requirements and decision record for running the Qwen
draft scorer of speculative prefill inside the DS4 process, which is now the
only scorer: the Python/MLX worker and its flags were removed on 2026-09-15,
the runtime reads the draft's architecture from its GGUF, and Qwen3.5-0.8B is
the production draft (2B validated). `gguf-tools/qwen35_manifest.py` enforces
its conformance table. [Speculative prefill](SPECULATIVE_PREFILL.md) remains
the authoritative behavior spec for the feature itself. The dated notes below
and the phases after them are the record as it was written.

Status note, 2026-10-10: this tree removed the CUDA and ROCm backends. The
CUDA/ROCm items in this document are closed rather than pending, and any
Linux exercise named for those builds no longer applies. The record of what
was done and measured is kept as written.

**Status update (2026-09-15).** Phases 1–4 are complete and were accepted
on target by human probe (`edeb5fb`, 16/16). Phase 5 is code-complete: the
runtime is metadata-driven (architecture read from GGUF, `ee1eb42`), the
0.8B path is bit-identical through the refactor, and Qwen3.5-2B converts,
validates, and runs natively with zero code changes (`5efc0b4`) as the
generalization proof. The native draft is the production path; the MLX
launch remains only as the parity oracle until Phase 6 removes it. The
route map at the end of this document reflects all of this; the older
status sentences above are kept as written for the record and are
superseded by this note and by the Phase 5 records in both documents.

**Acceptance complete (2026-09-15, later same day).** The production
front-end gap closed: human-run `probes/agent_native_accept.sh` drove
the real target through shipped `ds4-agent` with the native draft and
passed all six criteria — arch line, `32,397 -> 9,679` compression in
3.49 s draft time, 16/16 ledger, `cached=1839` system-prefix reuse with
493.65 t/s suffix prefill, clean exit. Full record: SPECULATIVE_PREFILL.md,
"Native port: production front-end acceptance". The native port itself is
done; only Phase 6 (CUDA/ROCm + MLX launch removal) remains open. (2026-10-10:
its CUDA/ROCm half closed when this tree removed those backends.)

**Phase 6 split — MLX launch path removed (2026-09-15, same day).** The
dependency-removal half of Phase 6 landed: the C-side MLX worker (fork,
pipes, one-shot child, persistent worker) and its entire CLI/env surface
are gone from `ds4_spec_prefill.c`; `--spec-prefill-mlx`,
`--spec-prefill-native`, `--spec-prefill-scorer`, `--spec-prefill-python`
and `DS4_SPEC_PREFILL_NATIVE/SCORER/PYTHON/PYTHONPATH` no longer exist.
The native lifecycle is now the only backend; binaries without it (CPU,
CUDA until their draft kernels land) fail open with the unchanged prompt.
`probes/sp_scorer.py` stays as the development parity harness and the
C-review gate drives it directly — the parity floor (jaccard 0.9380) and
the lifecycle hash anchors stayed exact through the surgery, and the
agent-level policy tests now inject a fake backend through the same
link-time ops seam the real one uses. The kernels half of Phase 6 remains
open; that split was an explicit trust decision (the oracle had earned
its removal by passing every paired gate) and is recorded in
SPECULATIVE_PREFILL.md's decision log.

The implementation is deliberately staged. Qwen3.5-0.8B on Metal is the first
production target. CPU is a small-fixture correctness reference, not a
production fallback. CUDA and ROCm require their own Qwen kernels and land only
after the Metal path is correct and measured. The ordinary target-model paths
must remain unaffected on backends where native draft support is unavailable.

## Binding implementation decisions

- Implement **Qwen3.5-0.8B text-only first**. Do not generalize the first port
  for Qwen3, Qwen3.5-2B/4B, vision, or MoE at the expense of the release path.
- Build a private draft runtime and draft cache. Do not put Qwen tensor details
  into `ds4_server.c` or `ds4_agent.c`, and do not reuse or mutate the target
  model's session/KV state.
- Use UTF-8 byte offsets as the native parser/tokenizer/selection coordinate
  system. Python/HF character offsets are converted explicitly in the parity
  harness.
- Convert from the official HF Qwen checkpoint. Do not convert the installed
  MLX-community quantized checkpoint into GGUF.
- Fail open to the unchanged target prompt when the native scorer or required
  GPU kernels are unavailable. Never silently run a long production scoring
  request through the CPU reference path.
- Preserve the current external feature behavior and logs. Exact numerical
  parity is established with equivalent unquantized weights; production-quant
  quality is evaluated separately because MLX 4-bit and GGUF K-quants are not
  numerically identical.

Source-of-truth order is: `probes/sp_scorer.py` for selection, parsing, cache,
and fail-open behavior; the official Qwen HF configuration and weights for the
model architecture; and the current MLX run as a numerical/behavioral parity
oracle. The installed oMLX source path may be inspected to explain current
behavior but must not become a build-time or runtime dependency.

## Why this document exists

Today, speculative prefill is the only DS4 feature that needs a third-party
inference engine. The draft scorer is a Python script (`probes/sp_scorer.py`)
executed by a separate interpreter, by default the Python bundled inside the
oMLX app, using MLX and mlx-lm to run a small Qwen model. Everything else in
DS4 — DeepSeek V4, GLM 5.3, vision encoders, DSpark/MTP drafts, KV caches,
server and agent surfaces — is already native C.

Removing MLX removes:

- the oMLX application dependency (`/Applications/oMLX.app/...` interpreter
  and its `framework-mlx-base` Python packages);
- the `mlx` / `mlx_lm` Python packages and their model modules
  (`mlx_lm.models.qwen3`, `mlx_lm.models.qwen3_5`,
  `mlx_lm.models.qwen3_next`);
- the fork/exec child process, socketpair protocol, temp-file I/O, and the
  Python startup cost on every cold path;
- the MLX allocator as a second memory manager running next to the resident
  target model.

It does not change the feature's behavior contract. Compressed output, fail-open
rules, cancellation, and the logging contract must survive unchanged.

## What the MLX scorer provides today

Every capability below must be reproduced natively, because the scorer is the
only user of each one. From `probes/sp_scorer.py`:

| MLX capability | How it is used |
| --- | --- |
| `mlx_lm.load` | Load Qwen3.5-0.8B-MLX-4bit from `~/.omlx/models/...` (env `DS4_SPEC_PREFILL_MODEL`) |
| `make_prompt_cache` | Draft KV cache, reused across turns with prefix matching |
| `model.model(x, cache=...)` | Streaming chunked prefill, chunked at `--prefill-chunk` (2048) to bound the attention workspace |
| last-position logits projection (`lm_head` / `embed_tokens.as_linear` on the final hidden state only) | Greedy lookahead token selection without materializing full-prompt logits |
| patched `scaled_dot_product_attention` in `qwen3` / `qwen3_next` | Attention score capture: softmax row of the lookahead query over all prompt keys, per full-attention layer and head |
| `tokenizer.apply_chat_template` (Jinja) | Renders semantic turns through Qwen's own template, including the serialized-transcript form used for multi-turn prompts |
| HF fast tokenizer with `offset_mapping` | Returns offsets in the Python-text coordinate system; the scorer maps those character spans back to target text, while the native port must emit equivalent UTF-8 byte spans |
| `tokenizer.decode`, `eos_token_id(s)` | Lookahead text logging and EOS-stop for greedy lookahead |
| `mx.eval`, `mx.clear_cache` | Lazy evaluation plus allocator-slack release after each chunk |
| `numpy` | Pooling convolution, chunk ranking, and score serialization |

The scorer also owns the non-MLX logic that must be ported: the DeepSeek/GLM
transcript parsers, structural-span pinning, chunk selection and reconstruction
(delimiter join, merged keep-ranges), the committed-prefix rewrite, and the
persistent worker protocol (`input\out\protect\system\n` over fd 9).

## Measured baseline to match or beat

These MLX numbers are the acceptance targets for the native scorer (Mac,
DeepSeek-Flash target, Qwen3.5-0.8B-MLX-4bit):

- 31k-token draft prompt: prefill about 2.4 s at 12,945 tok/s.
- 128k prompt: draft wrapper 26.81 s (scorer totals 26.45–29.93 s across runs).
- 256k prompt: 99.17–130.85 s; MLX allocator peak 15.83 GiB, cleared to ~0 GiB
  after the persistent-KV commit.
- Lookahead: 8 greedy tokens, about 1.1 s per pass (7–8 tok/s).

The native implementation must reach comparable draft-prefill throughput on the
same hardware, and must not regress end-to-end speedup (3.2–4.1x on the DeepSeek
matrix, 2.9–3.9x on the GLM matrix). The MLX peak-memory number is a ceiling to
beat, not a fixed resident-memory budget. At about 31k tokens, the native draft
should stay below 2 GiB. At the full 262,144-token default, fp16 full-attention
KV alone is about 3 GiB; the realistic initial target is at most 4.5 GiB steady
state and 5 GiB peak after accounting for weights, recurrent state, score
buffers, and transient workspace. Measure both current-length and full-context
cases rather than claiming one budget for every context length.

## Qwen architectures in scope

The default draft is Qwen3.5-0.8B. Its official HF configuration describes the
hybrid layout that the native loader must support:

- 24 layers arranged 6 × (3 × Gated DeltaNet → FFN → 1 × gated attention → FFN),
  i.e. 18 GDN (linear-attention) layers and 6 full-attention layers;
- GDN layers: 16 heads for both V and QK, head dimension 128;
- gated-attention layers: 8 query heads, 2 KV heads (GQA), head dimension 256,
  partial RoPE covering 64 dims;
- dense FFN with intermediate dimension 3584 (the small Qwen3.5 models are not
  MoE; larger A-xB variants are);
- vocabulary 248320 (padded), output tied to the token embedding (no separate
  output-head tensor);
- native context limit 262,144 positions; MTP was used in training but is not
  needed by the scorer;
- a vision encoder exists in the upstream checkpoint. The draft is text-only;
  conversion must drop or skip vision tensors.

The official 0.8B text configuration is the initial conformance target:

| Field | Required value |
| --- | --- |
| hidden size / layers / FFN | 1024 / 24 / 3584 |
| layer layout | 18 linear-attention layers and 6 full-attention layers; every fourth layer is full attention |
| GDN heads and dimensions | 16 key heads × 128; 16 value heads × 128 |
| GDN convolution / state dtype | depthwise width 4 / fp32 recurrent state |
| full-attention heads | 8 query heads; 2 KV heads; head dimension 256 |
| full-attention gating | doubled Q projection split into query and output gate |
| RoPE | 64 rotary dimensions (`partial_rotary_factor=0.25`), theta 10,000,000; interleaved M-RoPE (`mrope_interleaved=true`, sections `[11, 11, 10]`); a text-only draft applies identical positions to every section, so it degenerates to plain interleaved rotary, but the runtime must not silently switch layouts |
| normalization | RMSNorm epsilon 1e-6 |
| vocabulary / output | 248,320 tokens; tied token embedding/output |
| context / EOS | 262,144 positions; config EOS token 248044 (`&lt;|endoftext|&gt;`); tokenizer-config EOS string `&lt;|im_end|&gt;` is id 248046; the full EOS set comes from tokenizer metadata |

The loader reads these from validated GGUF metadata and rejects mismatches; the
runtime must not silently hard-code them. Tests may assert them for the one
supported initial model.

Deferred compatibility targets after the default 0.8B path is released:

- **Qwen3.5-2B / Qwen3.5-4B** — validated alternates on the 31k/128k matrix;
  these are also dense hybrid models, not MoE, but their dimensions are not all
  interchangeable with 0.8B. In particular, the 4B model changes the layer,
  GDN value-head, query-head, and KV-head counts. Support must be driven by GGUF
  metadata and tested per shape rather than assumed from the 0.8B constants.
- **Qwen3 dense** (`model_type == "qwen3"` in the scorer) — dense GQA
  transformer. It may reuse tokenizer and selection infrastructure, but it is a
  separate model-family implementation and is not a shortcut for validating
  Qwen3.5 Gated DeltaNet.

**Addendum (2026-09-15), on the two bullets above.** This bullet list was
right and should have been the cited answer when the variant work started.
Since then: the metadata-driven runtime (Phase 5) makes the 2B bullet
moot for dimensions — 2B converts and runs with zero code changes, so its
entry here is fully retired. The 4B bullet's specific warning ("the 4B
model changes the layer, GDN value-head, query-head, and KV-head counts.
Support must be driven by GGUF metadata and tested per shape rather than
assumed from the 0.8B constants") has now been **empirically confirmed**
against the official snapshot: the GDN is asymmetric (16 key / 32 value
heads; qkv = q16+k16+v32 rows of 128), which the per-shape gate rejected
at the manifest before any tensor was converted. This bullet therefore
stays in this list as an open, correctly-diagnosed item — it is not
scheduled work, because the decision log (Q9/L2) already measured 4B as
slower at every length and less accurate through the target. The Qwen3
dense bullet stands unchanged.

Out of scope: serving Qwen as a target model, multimodal (image/video) drafts,
large Qwen3.5 A-xB MoE variants as drafts (memory cost exceeds the point of an
0.8B draft), and quantized-draft-KV experiments beyond what is listed in
[SPECULATIVE_PREFILL.md](SPECULATIVE_PREFILL.md#work-still-requiring-validation-or-correction).

## Required engine work

### 1. Model loading

- New GGUF architecture identifiers, following the existing per-family key
  convention (`deepseek4.*`, `glm-dsa.*`), for example `qwen35.*` and `qwen3.*`:
  block count, per-layer-type index (GDN vs gated attention), head counts and
  dims, GDN head dims, partial-RoPE dim, FFN intermediate size, tied-embedding
  flag, context length, and EOS id set.
- Keep draft weight ownership mmap-backed on the Metal default path, consistent
  with the target loader. Validate all required metadata, tensor names, shapes,
  and types before creating backend state; a malformed or incompatible support
  GGUF fails open without disturbing the loaded target model.
- Weight loading for the hybrid layout: embeddings; GDN fused Q/K/V input
  projection, separate Z and per-value-head A/B projections, depthwise conv1d,
  Q/K RMSNorm, `A_log`/`dt_bias`, gated RMSNorm, and output projection;
  full-attention K/V/O projections plus the doubled Q projection that splits
  into the query and attention-output gate, Q/K RMSNorm, and partial RoPE;
  per-layer RMSNorms, FFN gate/up/down, and output norm. Reuse the existing
  tensor-mapping machinery; the DSpark support-GGUF path is the precedent for
  owning a second support model, not a reusable Qwen execution graph.
- Quantization: first make an F16/BF16-derived GGUF pass the numerical parity
  gate, then qualify a production Q4_K_M recipe or Q8_0 file. `Q4_K_M` is a
  model-level quantization recipe, not one tensor type; the converter manifest
  must list every emitted tensor type (for example Q4_K, Q6_K, and F16) and the
  loader must reject unsupported types before inference. IQ2/Q2K are out of the
  first port. MLX 4-bit weights are not loadable or a safe conversion source;
  conversion happens once from official HF weights at packaging time (see
  "Weight supply").
- Config fallback: `--spec-prefill-draft-ctx` continues to override, but the
  default should come from the GGUF metadata (262,144) instead of being
  hard-coded in `ds4_spec_prefill.c`.
- Note: `ds4_spec_prefill.c` currently stats the draft path as a directory
  (MLX layout). The native path is a GGUF file; the existence check and the
  help text must switch to file semantics.

### 2. Tokenizer

**Status: implemented and parity-tested (Phase 1).** The Qwen pre-tokenizer,
per-token UTF-8 byte offsets, decode path, special tokens, and the
offset-contiguity guard live in `ds4.c`; `tests/test_qwen_tokenizer*` pass
byte-identical IDs and byte-equivalent offsets against the HF fast tokenizer
(20/20, `make test-qwen-tokenizer`).

- Qwen byte-level BPE: token/merge tables from GGUF (`tokenizer.ggml.*`), the
  Qwen pre-tokenizer regex family, special-token handling
  (`&lt;|im_start|&gt;`, `&lt;|im_end|&gt;`, `&lt;|endoftext|&gt;`, plus the model's declared EOS
  set), and byte-level fallback. The engine already carries hand-ported
  pre-tokenizers per family (`glm4`, `joyai-llm`); Qwen follows the same
  pattern. Dispatch is keyed on `tokenizer.ggml.pre` (read into owned
  `vocab->pre`), falling back to the compile-time family for GLM/DS4.
- **Known limitation (deferred):** the native tokenizer does not apply the NFC
  normalizer. The parity harness pre-normalizes fixtures so both sides see
  identical text; full NFC in C is a follow-up if byte-identical mapping on
  non-NFC input is required.
- **Offset mapping is mandatory and does not exist yet in DS4.** The current
  scorer's `target_start`, `draft_start`, and HF `offset_mapping` values are
  Python-string character indices; only `protect_prefix_bytes` begins in byte
  coordinates and is decoded at a UTF-8 boundary before selection. Native code
  must use one unambiguous coordinate system: optional per-token `[start, end)`
  UTF-8 byte offsets from the BPE path, UTF-8 byte offsets in parsed messages
  and selected ranges, and explicit conversion of Python/HF character offsets
  to UTF-8 bytes in the parity harness. Reject offsets that split a UTF-8
  sequence, and retain the scorer's "message token mapping is not contiguous"
  guard.
- A decode path (ids → text) for the lookahead log line, matching the scorer's
  `lookahead_text` output.
- Validation gate: byte-identical token IDs and byte-equivalent offsets against
  the HF fast tokenizer after the harness converts HF character offsets to
  UTF-8 byte offsets. Cover CJK, combining characters, emoji/ZWJ sequences,
  invalid or truncated UTF-8 rejection, whitespace runs, special tokens, and
  the serialized-transcript form. Tokenizer drift silently corrupts selection,
  so this gate is release-blocking.

### 3. Chat-template rendering

**Status: implemented and verified (Phase 1).** Fixed C builders
`ds4_render_qwen_one_shot` / `ds4_render_qwen_serialized` in `ds4.c` match
`transformers.apply_chat_template(..., add_generation_prompt=True)` exactly for
both shapes; `tests/test_qwen_template*` compare against pinned golden
fixtures and pin the template identity (`make test-qwen-template`, 5/5).

Do not port Jinja. The scorer uses exactly two renderings of the Qwen template:

1. one-shot: `[system?] + [user content] + assistant generation prompt`;
2. serialized multi-turn: the whole rendered target transcript fed as a single
   user document, plus the generation prompt (used for every multi-turn call
   and forced for committed prefixes).

Implement both as fixed C string builders verified against the model's resolved
`chat_template.jinja`; the installed `tokenizer_config.json` has a null
`chat_template` field. The scorer does not pass tools or images to the draft, so
the C builder only needs the two call shapes above, but golden fixtures must be
generated by the actual tokenizer template. Record its whitespace/`trim`
behavior; the scorer compensates with an rstrip-based unique-locate step that
native code must reproduce. Pin the supported template identity/version and
fail open if packaged tokenizer metadata does not match it.

### 4. Draft runtime (the scorer, in C)

Port `probes/sp_scorer.py` into the engine, preserving its algorithm exactly:

- Transcript parsing: DeepSeek (BOS/user/assistant/EOS, repeated-EOS framing,
  inter-turn system reminders, adjacent escaped tool-result wrappers) and GLM
  (prefix, role markers, adjacent tool-response wrappers, historical
  `&lt;tool_call&gt;...&lt;/tool_call&gt;` pinning), plain/auto syntax, `TargetPromptStructureError`
  → fail-open unchanged-prompt output.
- Selection inputs: `protect_prefix_bytes` (with its UTF-8 boundary check),
  `last_message_only`, `exclude_system_from_draft`, delimiter, keep, chunk,
  pool, lookahead, draft batch/context limit.
- Streaming prefill: chunked at `draft_batch` (2048), with the same boundary
  rules including the `stable_tokens` boundary inserted between the cached
  prefix and the final assistant marker.
- Lookahead loop: greedy argmax on the last-position logits, EOS-set stop,
  per-step capture of `max over heads → per-position vector`, then
  element-wise max over layers inside the step, and mean across steps.
- Selection: average-pool smoothing (width 13), per-message chunking
  (chunk 32 default / 128 code policy), structural-span forcing, global ranking
  of candidate chunks, keep-fraction budget, merged keep-ranges, delimiter
  join, and the committed-prefix re-parse/re-render/re-prefill pass with
  `force_serialized` semantics.
- KV prefix reuse: keep one resident draft cache keyed by the committed token
  prefix (the MLX `persistent_prompt` equivalent), reuse the longest exact
  prefix, invalidate on option/model/prefix mismatch, and release everything at
  `ds4_spec_prefill_shutdown()`. Deepseek/GLM target KV behavior is untouched
  and remains separate.
- Cancellation: the front-end cancel probe must be checked per prefill chunk
  and per lookahead step; there is no longer a child process group to signal.
  On cancellation, discard any partially mutated request/cache state and keep
  immutable model weights resident for the next request. Only
  `ds4_spec_prefill_shutdown()` releases the model and committed draft cache.

### 5. Attention score capture (new kernel requirement)

The scorer needs, for each full-attention layer and each lookahead step, the
softmax row of the single new query against **all** prompt keys — the exact
same math the real forward pass computed, so lookahead logits stay valid.
Requirements per backend:

- Capture is enabled only for the Q=1 lookahead forward passes, never for bulk
  draft prefill or ordinary target inference. For each of the eight query heads,
  use its corresponding GQA KV head, compute the same scaled causal softmax used
  for the attention output, and max-reduce the resulting probability rows over
  **query heads**. The captured importance probabilities are before the
  sigmoid output gate; the actual attention output still passes through that
  gate before O projection and logits.
- Metal: add a Q=1 score-capture variant alongside the existing attention paths
  (`flash_attn.metal`, `softmax.metal`) that returns both the real attention
  output and one fp32/fp16 vector of length `prompt_tokens`. Do not globally
  replace or patch the target model's attention path. Max-reduce over heads
  inside the kernel or immediately after.
- CUDA/ROCm: same; reuse the existing batched-attention kernels where shapes
  allow.
- CPU reference path: plain loops for small parity fixtures only. Production
  requests fail open if their GPU backend lacks native draft support; they do
  not silently fall back to CPU.
- GDN layers contribute no softmax attention rows; the scorer's
  "no full-attention layers were captured" error becomes a model-config
  validation at load time instead of a mid-run failure.
- Memory bound to preserve: never materialize `layers × heads × S × S`, and do
  not retain `lookahead × layers × S`. Max-reduce heads in or directly after
  each full-attention layer, fold that vector into the current step's running
  layer maximum, then accumulate the step into one `S`-length sum. Persistent
  scoring storage is therefore O(S): about 1 MiB fp32 at S = 262k, plus one or
  two temporary S-length vectors. Retaining all eight reduced lookahead vectors
  would be about 8 MiB but is unnecessary.

### 6. GDN (gated delta net) execution

This is the largest new compute path. DS4 already runs a recurrent,
delta-rule-family attention layer for GLM 5.3 (`glm53_kda.metal` and its CPU
reference), which is the closest precedent and the reason this is tractable:

- chunked recurrent scan over the prompt with per-head decay/gating,
- one fused Q/K/V input projection plus separate Z and per-value-head A/B
  projections, followed by depthwise conv1d on Q/K/V,
- Q/K RMSNorm, sigmoid beta, exponential/softplus decay from A/`A_log` and
  `dt_bias`, the recurrent delta update in float32, gated RMSNorm with Z, and
  the output projection,
- state carried across chunks (the draft KV cache must therefore keep both the
  full-attention KV blocks and the GDN recurrent states — see the memory
  model below).

Pin the recurrent reference equation in the CPU implementation and tests. For
each token and value head, with key heads repeated to match value heads:

```text
beta  = sigmoid(b)
decay = exp(-exp(float(A_log)) * softplus(a + dt_bias))
state = state * decay
prior = state @ k
delta = (v - prior) * beta
state = state + outer(delta, k)
y     = state @ q
```

The state shape is `[batch, value_heads, value_dim, key_dim]` and its update is
fp32 even when projected activations and weights are lower precision. Before
the recurrence, with `s = key_dim^-0.5`, the reference applies
`q = s^2 * rms_norm(q, 1e-6)` and `k = s * rms_norm(k, 1e-6)`. After it, gated
normalization is `silu(float(z)) * float(rms_norm(y, weight, 1e-6))`, cast back
to the activation dtype before the output projection. Those operations, SiLU
after the depthwise convolution, masking, and cache advancement must match the
reference ordering; changing the order changes both logits and importance
scores.

Parity risk: MLX's GDN and DS4's must agree closely on the unquantized reference
path because importance scores decide which chunks survive. Compare per-layer
states/outputs, last-token logits, captured score vectors, and selected spans.
Production-quant testing then compares selection stability and task quality;
do not dismiss unexplained drift as generic "quantization noise."

### 7. Process and memory model

- In-process scoring (no fork/exec). Keep one resident Qwen model and one
  mutable committed draft cache per process. Serialize compression calls with
  the existing speculative-prefill mutex because concurrent requests cannot
  mutate that cache safely. A dedicated worker thread may execute the call, but
  the public operation remains synchronous and cache commits happen only after
  successful scoring and reconstruction. Do not hold a target-engine/session
  lock while waiting for the draft mutex.
- Resident footprint model at the default draft (0.8B, Q4_K recipe, 262k
  limit):
  - weights ≈ 0.6–0.8 GiB;
  - full-attention KV: 6 layers × 262,144 × 2 KV heads × 256 dim × 2 (K,V) ×
    fp16 ≈ 3.0 GiB worst case — consider fp8/quantized draft KV later (already
    an open item in the implementation record);
  - GDN recurrent state: order 20–40 MiB;
  - score buffers: ≤ 16 MiB.
  Persistent allocations are therefore about 3.7–3.9 GiB at the full context
  before allocator overhead and transient workspace. Acceptance targets are
  below 2 GiB around 31k tokens, no more than 4.5 GiB steady at 262k, and no
  more than 5 GiB observed peak at 262k, versus the 15.83 GiB observed MLX
  allocator peak. Record actual mapped-weight, KV, recurrent-state, score, and
  workspace components independently.
- The allocator-slack clearing (`mx.clear_cache`) has no direct equivalent;
  DS4's existing allocator policy applies. Record this difference in the
  implementation record once implemented.

### 8. Interfaces that change

- Keep the public compression result and cancellation contract. Preserve the
  existing call site while Phase 2/3 run both implementations, but expect the
  private options/runtime representation to change: the native model handle,
  allocator, committed draft cache, and synchronization remain encapsulated in
  `ds4_spec_prefill.c`. The `scorer`, `python`, and `pythonpath` fields remain
  only while the MLX parity oracle is selectable in development; remove them at
  final cutover rather than leaving permanent no-op flags.
- `--spec-prefill-model` becomes a GGUF file path; the default moves from
  `~/.omlx/models/mlx-community/Qwen3.5-0.8B-MLX-4bit` to
  `gguf/Qwen3.5-0.8B-*.gguf` (see download targets below).
- During the transition, `DS4_SPEC_PREFILL_SCORER`,
  `DS4_SPEC_PREFILL_PYTHON`, and `DS4_SPEC_PREFILL_PYTHONPATH` apply only to an
  explicitly selected MLX parity mode. Native mode rejects them instead of
  silently ignoring them. Phase 6 removes them; `DS4_SPEC_PREFILL_MODEL`
  remains and names the native GGUF.
- Help text (`ds4_help.c`) drops the "Python executable containing mlx"
  wording; `--help spec-prefill` keeps every other flag unchanged.
- The `[sp]` logging contract (draft prefill chunk lines, KV hit/miss and
  reuse percentages, lookahead step lines, selection timings, memory text)
  is preserved line-for-line, with the MLX memory fields replaced by DS4's
  allocator stats or removed consistently.
- Demand-loaded runner families (`deepseek-vision-spec`, `glm-spec`) keep
  their names and behavior; their launch commands no longer reference oMLX.
- Server/agent call sites (`ds4_server.c`, `ds4_agent.c`) keep the same scoring
  result, fail-open, logging, and cancellation behavior, but integration is not
  literally unchanged: native draft initialization, cache lifetime,
  synchronization, allocator accounting, and shutdown replace the
  socketpair/temp-file worker protocol. Those details must stay behind the
  narrow `ds4_spec_prefill` API.

### 9. Code reuse and isolation

- Reuse the existing GGUF reader, mmap-backed tensor ownership, quantized
  matrix multiplication dispatch, RMSNorm/SiLU/SwiGLU primitives, RoPE,
  logging/timing, cancellation probe, and allocator accounting. Add a primitive
  only when Qwen's required shape or semantics cannot use the existing one.
- Extend the existing byte-BPE implementation with optional offsets and a Qwen
  pre-tokenizer mode. Do not create a second standalone tokenizer.
- Keep the Qwen3.5 graph, tensor map, draft KV/recurrent state, and backend
  dispatch in a small draft-runtime module owned by `ds4_spec_prefill`; do not
  add Qwen conditionals throughout the DeepSeek/GLM target forward paths.
- Reuse GLM KDA only as a tested design/reference for recurrent state and
  chunking. Qwen GDN has different projections and equations, so do not copy or
  alias the GLM kernel under a Qwen name.
- Keep transcript parsing, structural pinning, pooling/ranking, reconstruction,
  and the server/agent result contract model-independent. Port them once and
  call them from both the MLX parity adapter and native runtime during the
  transition where practical.

## Weight supply

- `download_model.sh` gains one initial draft target, e.g.
  `qwen35-08b-draft`, fetching or building
  `gguf/Qwen3.5-0.8B-Q4_K_M.gguf` (name per repo convention). Add 2B/4B/Qwen3
  targets only after the 0.8B release path passes its gates.
- `gguf-tools/` gains a converter (Python, offline) from HF safetensors to the
  DS4 GGUF layout: text-only tensors (vision tower stripped), tied-output
  embedding, tokenizer metadata (tokens, merges, pre-tokenizer name,
  special-token ids, full EOS set), and the per-layer-type layout markers.
  Follow the `glm53_*` converter patterns. Convert from the official HF
  checkpoint, never from MLX-community weights: MLX model sanitization and its
  quantization are not the canonical source semantics. Treat upstream
  llama.cpp Qwen3.5 mappings as a reference, not proof that every checkpoint
  or emitted GGUF is compatible. The converter must produce a manifest of
  source tensor name/shape/dtype, destination name/shape/type, metadata, and
  stripped tensors; a validator must reject missing, duplicate, or unexpected
  text tensors and noncanonical layer layouts.
- The default draft no longer depends on any app-managed directory; `~/.omlx`
  is never consulted.
- Document in `README.md`, `docs/MODELS.md`, and this implementation record
  that the draft is a support model (like DSpark), not a target. Do not
  introduce dangling documentation references; the documentation index lives
  in README.md.

## Test and parity plan

Reuse the existing fixtures and add native equivalents:

1. **Parser port gate** — port `tests/test_sp_scorer_parser.py` cases
   (single-turn, multi-turn, adjacent tool results, literal role text inside
   escaped wrappers, inter-turn system reminders, malformed fail-open) to a C
   test binary; keep the Python version running until Phase 4 as a
   cross-check.
2. **Tokenizer/template gate** — byte-exact token IDs and byte-equivalent
   offsets against the HF fast tokenizer on every fixture after converting its
   character offsets, plus a generated adversarial corpus (CJK, combining
   characters, emoji/ZWJ, long whitespace runs, special-token text, and the
   serialized transcript). Require byte-identical rendered templates for the
   two supported draft call shapes.
3. **Unquantized numerical gate** — convert canonical official weights to an
   F16/BF16-derived reference GGUF and compare the CPU/native path with the
   Python reference on small deterministic fixtures: intermediate GDN state and
   outputs, full-attention output including its sigmoid output gate,
   last-position logits, captured importance vectors, selected spans, and final
   compressed bytes. Use documented numeric tolerances for floats; require
   byte-identical spans/output on margin-stable fixtures.

   **Landed sub-gates.** The unquantized forward gate is green
   (QWEN_NUMERICAL_GATE.md; `make test-qwen-numerical` → PARITY PASS), the
   selection/compression gate is green (`make test-qwen-scorer-select` → PASS
   (2/2); see SPECULATIVE_PREFILL.md "Phase 2 selection gate"), and the
   end-to-end gate is green (`make test-qwen-scorer-e2e` → PASS (1/1); see
   "Phase 2 end-to-end gate"): the native C pipeline runs the real 24-layer
   forward to produce the importance vector, then selects/compresses — the
   greedy lookahead token matches exactly and compressed bytes are
   byte-identical to the Python oracle. Selected spans and final compressed
   bytes are byte-identical between the C port and the Python reference on the
   margin-stable fixtures; floats use the documented tolerances.
4. **Production-quant selection/quality gate** — run the existing MLX 4-bit
   scorer and native production GGUF on
   `spec_prefill_multiturn_prompt.txt`, `spec_prefill_tool_marker_prompt.txt`,
   `long_context_story_prompt.txt`, `long_context_security_prompt.txt`, the C
   review fixture, and fresh repository-scale inputs. Do not require universal
   byte identity across different quantization schemes. Record score margins,
   selected-span overlap, retrieval/task answers, tool-call validity, and
   compressed size. Every material selection or answer regression is inspected
   and fixed or explicitly rejected before cutover; near-tie boundary movement
   alone is not treated as an implementation failure.
5. **KV mechanics** — port the P1/GLM5 persistent-prefix cases: first-turn
   miss and commit, second-turn hit with identical cached/cold outputs,
   invalidation on option mismatch, shutdown release.
6. **Cancellation/failure matrix** — rebase X1/X2/X4/X6/X9 on the in-process
   scorer: cancellation returns `CANCELLED` within the same latency budget,
   leaves no resident state, and keeps the server responsive; scorer-absent
   and malformed-transcript paths keep their exact exit semantics.
7. **Timing/memory** — reproduce the native-target, MLX-speculative, and
   native-speculative tables for both target families at 32k, 64k, 128k, and
   256k on the same machine and thermal state. Record draft prefill, lookahead,
   commit, compressed target prefill, TTFT, KV reuse, steady memory, and peak
   memory. The Metal release gate is no loss of end-to-end speculative speedup
   and no material TTFT regression versus the MLX implementation, with the
   memory limits above satisfied. Record CUDA/ROCm only after their native
   kernels exist.
8. **Full-suite integration** — `make test`, ASan/UBSan on the new paths,
   plus a check that no Python interpreter is spawned when
   `--spec-prefill-python` is unset (final state must not fork Python at all).

## Risks and open questions

- **GDN parity**: the delta-rule scan is the one place where a numeric
  disagreement can change selection. Mitigate with the span-level parity gate
  and a CPU fp32 reference scorer for adjudication.
- **Tokenizer drift**: the serialized-transcript mapping depends on exact
  offsets; a one-byte drift can shift every span. The parity gate covers this,
  but conversion must also pin `tokenizer.ggml.pre` to a value the engine
  actually implements.
- **Template trim behavior**: Qwen templates may trim trailing whitespace
  inside user content; the scorer compensates by rstrip-locating. Native
  rendering can sidestep this, but the committed-prefix mapping must still be
  byte-stable across turns — test explicitly.
- **Quantized draft KV**: deferred (existing open item); do not bundle into
  this migration.
- **393k extension**: remains a separate opt-in experiment; the native path
  must preserve the current 262,144 default and the byte-identical over-limit
  skip.
- **Linux coverage**: shutdown/cancellation paths were macOS-tested; the
  native scorer must pass the same Linux exercise (existing open item).
- **CPU fallback**: if a GPU backend lacks the score-capture or GDN kernels,
  speculative prefill fails open to the unchanged prompt and logs the missing
  native capability once. CPU execution remains explicit test/debug behavior.

## Migration phases

1. **Phase 1 — 0.8B supply chain and text contract**: official-HF-to-GGUF
   conversion and validation, one download target, Qwen3.5-0.8B metadata,
   tokenizer byte offsets, and fixed-template golden tests. No behavior change.
   **Complete.** The record and decisions are in
   [SPECULATIVE_PREFILL.md](SPECULATIVE_PREFILL.md) under the Phase-1 section.
2. **Phase 2 — small CPU reference scorer**: port the Qwen3.5-0.8B math and
   scorer algorithm behind the existing `ds4_spec_prefill` result contract.
   Run only small fixtures; do not run large CPU inference on macOS. Pass the
   parser, tokenizer/template, and unquantized numerical gates. MLX remains the
   production default. **Complete.** The independent BF16 decode and Conv1d
   orientation corrections are part of the recorded green numerical gate.
 3. **Phase 3 — Metal 0.8B execution**: add the GDN path, gated full-attention
    path, score capture/reduction, draft KV, cancellation, and allocator
    accounting. Pass the production-quant, KV, failure, full-suite, timing, and
    memory gates on DeepSeek and GLM targets. **All Phase 3 gates CLOSED:
    timing round 37 (b1dd986), quality coverage round 39.** Native
    kernels, score capture/reduction, the shared-loader adapter, dynamic
    selection, a production quality runner, persistent draft KV (350x warm
    reuse, byte-identical), and server wiring are all implemented and gated.
    Timing history, corrected: the earlier "1.73x slower" and "73% slower"
    statements (and the even older "12.6%" one) all compared oracle-cool
    windows against native-hot windows and must not be quoted. This machine
    oscillates between a ~2.7s and a ~4.25s GPU regime within seconds, so
    only interleaved same-window pairs count. Round-37 paired measurements
    at HEAD (31k story fixture, 8-warp MPP GEMM tiles): cool pair oracle
    3.10s vs native 2.89/2.76s (0.89-0.93x, native wins); hot pair oracle
    4.95s vs native 3.59s (0.73x); best-vs-best 2.40-2.58s oracle vs
    2.716s native (~1.05-1.13x). The MLX side of the former gap is proven:
    MLX 0.31.1 dispatches D=256 prefill to a composite graph (QK matmul,
    causal mask build, where, precise softmax, PV matmul) because
    `use_fallback` admits only 64/80/128 fused head dims; stage-splitting
    that schedule attributes ~96% of the oracle wall to PV 35% / QK 26% /
    mask-where 19% / softmax 19% (evidence:
    `/tmp/mlx_v0311_dispatch_evidence.json`). The native fused-attention
    kernel plus 8-warp tensor-core GEMMs (28.9 -> 43.1 TF/s microbench,
    bit-identical) now absorb that structure. Full terminal evidence and the
    dead-lever registry were in QWEN_PHASE3_CEILING.md (deleted 2026-10-14;
    in git history).
    Remaining Phase 3 release blockers closed (round 39):
    (a) the C-review case is now repo-resident - deterministic generator
    (`tests/generate_long_context_c_review_prompt.py`, seed 42, 73,581 B,
    byte-identical regeneration asserted by the gate) plus
    `make test-qwen-c-review`, which scores the fixture with both the
    native Q4_K_M Metal scorer and the MLX oracle under the historical C2
    (chunk 32, `[...]`) and C3 (chunk 128, `// omitted`) policies, enforces
    a selected-byte jaccard floor of 0.5 (measured 0.85 / 0.94), and
    requires all eight diagnosis sentinels to survive compression on both
    paths; (b) the former story-answer blocker CLOSED in round 38 as a
    gate-protocol artifact, not a selection regression. With the target's
    reasoning stream enabled and the gate's 512-640 token output budget,
    the model spends the entire budget on its derivation preamble and
    never reaches the ledger; every fact emitted before truncation was
    correct, and the "claims no assignments present" responses were
    truncation, not misreading. Re-run via probes/story_answer_probe.sh
    with reasoning off and 4096 output tokens: compressed-native seed
    4242 16/16 correct, compressed-native seed 7 16/16, uncompressed
    control 16/16, all clean stops, 135-byte direct ledgers with zero
    tool calls. The earlier 10/16 nested-control-marker incident is a
    distinct robustness case and stays open. Gate guidance going forward:
    the story-answer task class needs reasoning disabled or a budget that
    covers the preamble. The 37k case should still get one post-fix
    interleaved native/MLX measurement for the record.
4. **Phase 4 — Metal cutover: COMPLETE (round 40).** Native Qwen3.5-0.8B is
   now the default speculative-prefill backend in every Metal binary
   (`ds4`, `ds4-server`, `ds4-agent` link `ds4_qwen_lifecycle.o` and
   `options_init` selects NATIVE whenever the accessor resolves). The MLX
   Python worker is an explicitly invoked oracle only: `--spec-prefill-mlx`,
   `--spec-prefill-scorer mlx`, a real scorer path, or
   `DS4_SPEC_PREFILL_NATIVE=0`. Unsupported/unavailable backends fail open:
   an implicit choice disables compression with a startup notice and the
   unchanged prompt prefills; an explicit pin fails loudly
   (`stats.backend_unavailable`) instead of silently switching scorers.
   `ds4-server-native` is a compatibility alias of `ds4-server`. CPU and
   CUDA builds keep the worker contract bit-for-bit (weak accessor NULL).
   Help text and README now state the native default. Fixed a latent
   borrowed-pointer bug surfaced by the cutover: `ds4_qwen_lifecycle_open`
   now deep-copies `model_path`/`delimiter`, which the front-end stack copy
   previously exposed after `compress()` returned. Gates: 20/20 cutover
   contract assertions, `test-spec-prefill-native` PASS, `test-qwen35-metal`
   PASS, `test_qwen_lifecycle DS4_LC_HASH=1` exact hashes preserved,
   c-review parity gate green on the cutover tree.
   Target-side acceptance (human-run, round 40): production path passed -
   raw story fixture to a live `--spec-prefill` server (native default
   confirmed from startup log) compressed 140,309 B to 7,792 target
   tokens and returned the full 16/16 ledger, clean stop, no tool calls.
   Two apparent compressed-fixture failures (6/16) were diagnosed as a
   probe protocol artifact: the pre-compressed /tmp fixture (36,489 B)
   exceeds min_bytes=32768 and the live server compressed it a SECOND
   time (2,027 tokens reported), shredding context while (correctly)
   preserving all 16 statements. Probe v5 refuses that combination and
   adds case N1 as the canonical production-path check.
   Post-fix 37k record closed: `tests/paired_backend_bench.sh` (new; 12
   interleaved pairs, alternating order, per-pair hot-min, byte-identity
   guard) on the story fixture (140,309 B, production policy chunk 32 /
   keep 0.25), tree edeb5fb: native median 0.76x the oracle wall
   (min 0.614, max 0.929; hot-min 4.40s vs 5.90s). Native is FASTER
   than MLX on this long-prefill case - the fused attention + 8-warp
   GEMMs pay off as prefill dominates (the earlier 0.89-1.13x pairs
   were the shorter C-review fixture). Attribution (DS4_QWEN35_PROF,
   31,191 tokens, 4.55s net; prof mode verified byte-identical output):
   attn_flash 44.1%, gdn_core 12.8%, ffn_mm 10.9%, gdn_mm 9.8%,
   ffn_dn 7.6% - consistent with the round-37 ceiling analysis; no
   single remaining lever above the ~2.7s cool prefill floor.
5. **Phase 5 — variants**: parameterize and validate Qwen3.5-2B and 4B, then
   implement Qwen3 dense only if measurements justify maintaining another
   family.

   **Phase 5 code landed (metadata-driven runtime).** The hardcoded
   `QW_LAYERS/QW_HIDDEN/QW_FFN/QW_VOCAB/QW_*` enum is gone from
   `ds4_qwen_runtime.c`; every architecture dimension now flows from a new
   `ds4_qwen_config` (`ds4_qwen_config.h`) read from `qwen35.*` GGUF
   metadata via `ds4_qwen_config_read()` (`ds4.c`) at runtime open, with
   derived widths (`attn_qg`, `attn_kv`, `gdn_qkv`, projections) computed
   once in `ds4_qwen_config_derive()`. The loader asserts family
   invariants (rope interleaving, output gate, tokenizer) and plausibility
   (layers `1..64`, vocab range) instead of literals; tensor binding,
   buffer allocation, KV-state sizing and kernel launches all use `r->cfg`.
   Layer arrays are heap-allocated at open (`QW_CFG_MAX_LAYERS=64` caps
   the fixed per-layer pointer tables; an above-cap file fails the open
   loudly). Support gates where kernels genuinely bake shapes: fused flash
   `head_dim==256`, GDN `head_dim==128` + `conv_width==4` (runtime gate
   plus in-kernel arg check), GQA `heads%kv_heads==0`, derived widths
   `%32==0` for Q4_K tiling; violations print `[sp-native] unsupported…`
   and fail `open`, never miscompute. The Metal wrappers
   (`prepare_attention`, `attention`, `attention_scores`) take
   heads/kv_heads/head_dim/rope_dim as parameters; the runtime passes
   `cfg`, tests/bench pass their existing literals. `[sp-native] arch:`
   logs the geometry actually read at open.
   Validation (0.8B, rebuilt binaries): `test_qwen35_metal` PASS;
   lifecycle hashes bit-identical (`31261/e433220ac7b55d1f`,
   `31221/5dfef715fbb7b81b`); `test-spec-prefill-native`,
   `ds4_agent_test` PASS; C-review floors unchanged
   (jaccard 0.8473/0.9380).

   **2B validated (2026-09-14).** The conversion toolchain was generalized
   the same way (snapshot-derived per-variant dims and name; the fused
   kernel contract stays pinned in the manifest), the official Qwen3.5-2B
   snapshot converted to `gguf/Qwen3.5-2B-Q4_K_M.gguf` with byte-exact
   payload re-verification, and the runtime opened it with no code change:
   2B arch line, end-to-end quality probe, deterministic lifecycle hashes
   (new baselines `31261/7887b00d82ebd5e8`, `31221/61610d38f1f74f96`),
   native spec-prefill gate PASS — full record in SPECULATIVE_PREFILL.md.
   Remaining: optional 4B conversion (disk-bound: ~9 GiB snapshot +
   ~2.3 GiB artifact against 28 GiB free) and the human-run target-side
   comparison of 0.8B vs 2B drafts; production default stays 0.8B.

   **4B: contract-rejected, investigation closed (2026-09-15).** The
   official Qwen3.5-4B snapshot was downloaded and run through the new
   `gguf-tools/qwen35_variant_pipeline.sh` (download → tokenizer hashes →
   manifest → convert → validate → gates). Disk was not the obstacle and
   was never a real constraint for the variant work. The manifest gate
   rejected it with the exact architectural reason: 4B's GDN is
   **asymmetric** — 16 key heads but 32 value heads (qkv projection
   8192 = q16+k16+v32 rows of 128; A_log/dt_bias/decay sized per value
   head; conv1d 8192 channels), versus the symmetric 16/16 every GDN
   kernel, the runtime's `gdn_qkv = 3*heads*dim` derivation, and the
   manifest inventory assume. Attention remains 16/4 heads at head_dim
   256 (in-contract); the layer mix is the same interval-4 rule at 32
   layers (in-contract). Supporting 4B would mean kernel surgery on the
   validated GDN path — split head counts through args, value-head
   gather for k/q rows, per-value-head decay and state — for a draft the
   decision log (Q9/L2) already measured as slower at every length and
   *less* accurate through the target (15/16, `Iris=81`): the original
   "size is not a proxy for quality" verdict, now with a second,
   structural confirmation. Decision: 0.8B remains the only production
   draft; 2B stays on disk as regression evidence that the runtime is
   file-driven; 4B is out of the family contract by measurement and by
   architecture. Phase 5 is closed except Phase 6 (dependency removal).
6. **Phase 6 — CUDA/ROCm and final dependency removal**: implement and validate
   backend-specific GDN, gated-attention, and score-capture kernels. After all
   supported production backends pass the same gates, remove the Python/MLX
   launch path and its CLI/env surface and retain `probes/sp_scorer.py` only as
   a development parity harness.
   - *2026-09-15: dependency removal done first (split decision recorded in the
     status banner above); CUDA/ROCm kernels still open.* Non-Metal builds now
     have no scorer at all and fail open with the unchanged prompt; the kernels
     are the only remaining Phase 6 work, and because no other machine has ever
     run this path, their fail-open behavior is untested on Linux.
   - *2026-09-15 (later): kernels DEFERRED BY OWNER DECISION — not scheduled.*
     The fail-open path is now exercised without Linux hardware
     (`tests/test_spec_prefill_no_backend`, in the safe battery; passes on
     macOS/clang and on a Linux kernel under the production gcc flagset).
     No non-Metal machine runs this path today, so the kernels are deferred
     until one has a concrete need; reopening requires that need, not
     symmetry. Phase 6 is otherwise closed, and with it the native port.

Each phase lands only with its parity gate green; the implementation record in
SPECULATIVE_PREFILL.md gains one dated section per phase.

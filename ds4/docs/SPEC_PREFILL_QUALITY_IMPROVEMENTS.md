# Speculative-prefill quality improvements

## Side-generation checkpoint poisoning and the previous-frontier fallback

The complete-frontier rule has a blind spot the production trace caught on
2026-10-06: a coding agent's **side generations** — the title and summary
requests it sends between real turns — extend the conversation with a tail
that no future request will ever resend. The side generation binds the
checkpoint to a key that ends in its own tail, the next real turn can never
completely extend that key, and every later turn pays a full-context rebuild
("the request rewrites the prompt itself"; evaluated ≈ prompt_tokens).

The fix keeps the frontier a side generation displaced one turn longer. The
slot holds a previous binding alongside the current one, and the resume falls
back to it when the current binding's tail blocks a complete match:

- A prefill bind that resumed **on the current binding** shifts it into the
  previous slot. A request that resumed **on the previous binding** replaces
  the current binding and leaves the previous slot alone — the frontier it
  used stays there. A fresh rebuild clears the previous slot: its frontier
  belongs to a conversation the rebuilt transcript no longer holds, and
  resuming on it would splice the wrong compressed state.
- The fallback accepts only a **complete extension** of the previous
  frontier — the same soundness rule as the current binding. The truncated
  side generation's rows are dropped from the copied transcript
  (`build_live_prompt_suffix` truncates to the previous frontier), so the
  side generation's tail never enters the context permanently.
- The fallback is **text-only**. Splicing historical image blocks assumes
  request coordinates equal transcript coordinates, which holds only for a
  complete extension of the current binding; image requests that miss the
  current binding rebuild.

`tests/repro_side_generation_poisoning.py` reproduces the poisoning
three-turn shape (real turn → side generation → real turn) against a
standalone engine; pass/fail is read from the engine log's resume line.

## Where a binding's rows end

A binding records two token positions, and they are not interchangeable:

- `visible_live_prompt_tokens` is the **prompt boundary**: the row where the
  sampled reply begins. Only a reply rewrite uses it, rewinding there and
  re-prefilling the reply region from the request's own bytes.
- `visible_live_key_tokens` is the **end of the key**: the rows the key's
  bytes cover, the sampled reply included. A complete-frontier resume, on the
  current binding or the previous one, keeps exactly these rows and appends
  the request's bytes past the key.

The previous-frontier fallback above first resumed on the prompt boundary.
On every ordinary agent turn that cut the model's own reply (its tool call)
out of the transcript, because the request's bytes past the key start after
that reply. It also left the session holding rows past the prompt it was
given. The sync extends only a session that is a prefix of its prompt, so
every turn after the first compression rebuilt the whole compressed
transcript from row 0, while the log said "resuming compressed live
checkpoint". The signs were `ctx=14254..14180:0` (a span whose start is past
its end), "speculative prefill cached prefix 14254 exceeds the 14180-token
prompt", and a `prompt done` time that grew with the conversation.

Rows the session holds past the binding (a side generation's, a cancelled
prefill's) are reconciled against the final prompt just before the sync.
Rows the prompt carries stay. A cancelled prefill's retry compresses the
same suffix the same way, so its rows usually extend. Everything else is
rewound to where the live rows and the prompt part. What that rewind can
land on depends on the engine:

- **GLM-5.3**: its recurrent KDA state rolls back only within the MTP
  window, so the rewind fails and the kept compressed transcript is
  prefilled again ("could not rewind live rows from … the prompt is
  prefilled from row 0").
- **DeepSeek V4 / V4.1**: the native compressor cannot be rolled back at
  all. The outcome is the same as GLM-5.3's, and it is logged the same way.
- **Qwen3.8**: a rewind past its verify snapshots resets the recurrent graph
  while the checkpoint keeps its length, so the sync would rebuild from row
  0. The reconciliation then restores the nearest saved prefill frontier at
  or below the parting row ("restored the saved prefill frontier at …"),
  which every Qwen prefill saves at its own end. A restore drops the saved
  frontiers past it: they describe rows the next sync may replace with
  different tokens, and a save at an occupied position is skipped, so a
  later restore there would have landed on the old rows' state.

`ds4_session_resume_pos()` is how the server knows which of these happened:
it answers from the same conditions the sync extends on, so the log says
"rewound" only when the engine will really extend from there. A binding
that claims more rows than the session holds is not resumed at all ("the
binding ends at row …"): resuming on it would leave text out of the context
that the key says is there.

Not every engine reaches the visible-prefix resume. DeepSeek re-renders its
own reply differently from the sampled text, so its agent loop resumes
through the reply-tail tier ("kept compressed checkpoint at … and prefilled
the re-rendered reply tail"), which never read the binding's frontier and
was not hit by this fault. GLM's rendering matches the sampled reply byte
for byte, so its agent loop takes the visible-prefix resume.

The TTFT line's `evaluated=` field is the effective prompt's length, not the
rows the sync evaluated, so it cannot tell a resume from a rebuild. Each
sync now records the row it started from, and the server prints it after
the prefill: `prefill evaluated rows 3196..3262`. That is the engine's own
account, and it is what the fault broke: the reuse span said 14254, and the
sync started at 0. `tests/e2e_compressed_resume.py` starts the engine itself
and drives three shapes: an agent tool loop after a compressing turn, a
title request between two real turns, and a prefill cut off by the client
followed by its retry. On every turn, whatever reuse tier carried it, it
checks that the sync started where the engine said it would. It writes
`report.md`, `report.json` and the whole `server.log`.

Branch: `spec-prefill-quality-improvements`.
Base: `the 2026-09-29 change` (`fix/jucee-metal-regressions`), the corrective deployment
branch, not original `main`. It retains the existing cache and DSpark fixes
and the speed changes it inherited. This is not a fix or diagnosis for the
separate reported tool-call regression.

## Current implementation: coding-context protection

The byte-window experiment below failed and has been replaced. For tool-enabled
server requests, protect the latest actual user instruction if it fits 2 KiB,
then prioritize complete code units matching identifiers in that instruction
and associated diagnostic lines in the latest tool result. Closed Markdown
fences support any language; raw brace-style functions use lexical detection
that ignores strings/comments and handles multiline braces. Relevant units
outrank generic fenced code. The combined additional protection budget remains
8 KiB. Units exceeding the remaining budget are skipped, never cut into windows;
they remain eligible for the existing scorer, so this is not a blanket guarantee
that every function survives compression. Unclosed fences are not protected.

Image protections are merged with coding ranges. Already-cached portions remain
unchanged. No draft/keep/sampling/kernel/parser changes or new flags are involved.
Logs say `protected coding context`. This is a lexical policy, not an AST or
semantic relevance model; Python raw functions without fences are not recognized.
It is not installed in Jucee.

Model-free syntax/selection tests and the complete server suite passed, and
Metal server plus CPU object compiled. The new model-backed experiment uses
custom checksum constants inside a complete function in the MIDDLE of a large
source listing, plus a matching error. Standard FNV memorization cannot pass.
GLM and DeepSeek are compared serially at a 64K sizing target; actual token counts,
258 executable test vectors, cold/follow-up timings and retained requests/logs
were recorded under `speed-bench/coding-context-20260929` (removed with its
captures; its conclusion is in `speed-bench/README.md`).

Completed results: eight valid submissions, all 258 executable checks each
passed (2064 total). Cold target token counts were unchanged versus baseline;
no model-quality gain was demonstrated on this fixture. GLM cold TTFT worsened
68.234 -> 133.707 seconds; DeepSeek improved 99.677 -> 79.049 seconds, with
uncontrolled single-pass timing drift. Speed is NOT qualified.
Unit tests additionally force zero importance on a relevant complete code block
and verify the production selector retains it intact. Syntax/selection tests
also pass AddressSanitizer and UndefinedBehaviorSanitizer. No installation.

## Failed first implementation: bounded recent-context protection

For server requests advertising tools, speculative prefill now protects the
latest semantic user/tool-result message's first and last 4 KiB. Messages
of at most 8 KiB are retained completely. Larger messages keep their middle
eligible for the existing attention-based selection. UTF-8 boundaries shrink
the protected windows so their combined size never exceeds 8192 bytes.

Cached prefix bytes are not protected again or altered. Recent ranges are
merged with existing image-marker protections before entering the selector.
System/tool envelopes, structural protocol protections, scorer ranking,
draft model, `keep`, sampling, tool parsing and Metal kernels are unchanged.
Non-tool requests and CLI/agent policy are unchanged. Failure to establish
semantic boundaries skips compression rather than silently applying a weaker
policy. CPU builds without a native scorer remain fail-open.

This policy is automatic when a tool-enabled server request uses
`--spec-prefill`; it adds no flags. It is experimental and not deployed to
Jucee. Logs report `protected recent context bytes=... ranges=... budget=8192`.

The budget is bytes, not target tokens or latency. Up to 8 KiB of additional
content may be retained beyond what the scorer would have picked; overlap
with already selected/structural content means the actual increase can be
smaller. No bounded percentage slowdown is claimed. A large recent message's
middle can still lose important code/errors. Older instructions, complete
functions, and semantic relevance are not newly protected by this first patch.
Compression remains approximate; this is not an output-preservation claim.

## Verification and remaining qualification

Model-free gates: build `ds4-server`, run `ds4_server_test`, run
`tests/test_spec_prefill_syntax`, and compile the CPU server object. New server
cases cover DeepSeek/GLM/Qwen rendered transcripts, small/large messages,
UTF-8, fully and partially cached messages, malformed transcripts, and
overlap with image ranges. Existing selection tests verify that explicit
protected ranges survive low-importance selection.

Before installation, run paired baseline/new requests with identical target
GGUF, draft, settings, prompts and cache conditions. Start with realistic
coding/tool histories at approximately 32K, 64K and 100K target tokens,
within each model's configured context. Record cold-prefill and continued-turn
TTFT, evaluated target tokens, draft time, end-to-end latency, valid/executed
tool calls, repetition and code-test success. Distinguish parser failures
from quality failures. Repeat runs; do not report a tiny readiness prompt as
coding-quality qualification.

Model-backed quality and speed measurements require an available model and
have not been performed. No running session, model settings, app install, or
remote host was changed. Next policy changes (larger keep ratio or code-aware
spans) depend on these results; they are not bundled into this patch.

2026-09-29 model-free results: Metal server build passed; complete server
suite reported `ds4-server tests: ok`; speculative-prefill syntax suite
reported `PASS`; CPU server object compiled; `git diff --check` passed.
The existing unused `slot_resume_score` warning remains. CPU object compilation
is not a full CPU link or a CUDA/ROCm hardware qualification.

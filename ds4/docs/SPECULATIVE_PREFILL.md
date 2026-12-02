# Speculative Prefill in DS4

This document is the implementation record for cross-family speculative
prefill in `ds4`, `ds4-server`, and `ds4-agent`. It records what the papers
actually specify, which behavior is DS4-specific, why each decision was made,
known limitations, and the evidence used to validate the implementation.

Status note, 2026-10-10: this tree removed the CUDA and ROCm backends. The
CUDA/ROCm items in this document are closed rather than pending, and any
Linux exercise named for those builds no longer applies. The record of what
was done and measured is kept as written.

## Sources and what they say

The implementation is based on:

- [Speculative Prefill](https://arxiv.org/abs/2502.02789), the original
  in-family method.
- [Cross-Family Speculative Prefill](https://arxiv.org/abs/2603.02631), which
  maps draft-model chunks back to text and retokenizes them for a target model
  with a different tokenizer.

The original method processes the full prompt with a smaller speculator,
decodes lookahead tokens, collects their attention to prompt tokens, takes the
maximum across layers and heads and the mean across lookahead steps, smooths
the scores, and retains the top-scoring contiguous chunks. It preserves the
selected tokens' original position IDs. The paper explicitly lists multi-turn
conversation as a limitation when full context is not recomputed or retained.
It does **not** prescribe running the method only on the first user message.

The cross-family method uses the same attention scoring and chunk selection,
then maps selected draft-token chunks back to text spans, joins discontinuous
spans with a delimiter, tokenizes the result with the target tokenizer, and
uses new contiguous target position IDs. Its reported defaults are eight
lookahead tokens, 32-token selection chunks, average pooling with width 13,
and `[...]` as the general-purpose delimiter. For code debugging it uses
128-token chunks and `// omitted` instead. The paper motivates agentic
workloads, but its experiments are prompt-level benchmarks rather than a live
multi-turn agent protocol. It identifies stronger structural constraints as
future work, especially for code.

Therefore, preserving chat roles and tool protocol syntax is a DS4 correctness
extension. It must not be represented as a behavior already supplied by either
paper.

## Required behavior

The feature is enabled explicitly with `--spec-prefill`. It is off by default.

- `ds4` scores and compresses the complete one-shot prompt before opening the
  large target model.
- `ds4-server` scores every complete stateless request prompt. For live KV tool
  continuations, it scores the complete logical transcript but may alter only
  the newly appended suffix so the existing KV prefix remains valid.
- `ds4-agent` scores the logical user/assistant/tool transcript. On later user
  or tool turns, only newly appended content is eligible for removal,
  preserving the exact cached prefix. Its fixed agent system/tool boilerplate
  remains byte-exact in the target prompt but is omitted from Qwen's lookahead
  context; validation showed that otherwise a long self-contained document
  question could make the draft predict a tool call instead of the answer. A
  short new suffix is skipped without loading the draft.
- System text, chat role boundaries, end-of-turn tokens, reasoning tags, tool
  result tags, and DeepSeek DSML or GLM tool-protocol tags are always preserved
  byte-for-byte. Complete historical GLM `&lt;tool_call&gt;...&lt;/tool_call&gt;` blocks
  are pinned so selection cannot change the function name or arguments.
- Content chunks compete globally by attention score. Forced structural spans
  do not consume the content keep budget, so structurally heavy prompts can be
  slightly larger than the requested keep fraction.
- The compressed text is always retokenized by the target model. Draft token
  counts and character counts are never reported as target token counts.
- A request that originally exceeds the target context is checked again after
  compression. The compressed prompt, not the uncompressed prompt, determines
  whether it can run.
- Server and agent scoring run the Qwen3.5 draft in-process on Metal. Qwen
  loads once, and later turns reuse the longest exact draft-token prefix retained in
  memory. This is independent of the DeepSeek or GLM target KV cache and
  creates no new draft disk-cache directory.
- The Qwen draft policy allows 262,144 positions, the installed Qwen3.5
  model's native context limit. A prompt beyond the configured draft limit is returned
  byte-identical and handled as a clean native-prefill skip.

The text scorer supports DS4's rendered DeepSeek, GLM, Qwen, and HY4 chat grammars.
It auto-detects one-shot/plain input, while `ds4-server` and `ds4-agent` pass
the known target syntax explicitly. The one-shot `ds4` CLI rejects combining
speculative prefill with `--prefix-file`.

Server multimodal prompts use embedding-aware reconstruction. The scorer sees
stable, protected markers in place of request-local image markers and must keep
each marker byte-exactly. After selection, the server restores the live markers,
tokenizes the retained text between them, copies the original target image-token
blocks into the new prompt, and rebases every image span. Existing image blocks
inside a resumed target KV prefix keep their original positions. Any missing,
split, reordered, or modified marker fails open to the unchanged target prompt.
Compressed live-prefix reuse additionally requires matching image fingerprints.

Decoded vision embeddings use a lazy RAM cache controlled by `--image-cache`
(512 MiB by default). The default was set on 2026-09-27 to fit the five image
embeddings, about 100 MiB each, of the long-session workload that motivated this
path; deployments
with larger image sets can raise it, while deployments without images allocate
none of that budget.

For a target KV continuation at 65,536 tokens or longer, the server invokes the
draft only when the uncached suffix is at least 1/12 of the candidate prompt.
This guards the measured crossover where attending over a long draft prefix
costs more than the small amount of target prefill that selection can remove.

### GLM integration design

GLM support reuses the same scorer process, attention capture, pooling, chunk
ranking, text-span reconstruction, target retokenization, cancellation, and
draft-KV implementation as DeepSeek. The syntax-specific code is limited to
classification and structural boundaries:

- `[gMASK]&lt;sop&gt;` identifies the GLM envelope.
- `&lt;|system|&gt;`, `&lt;|user|&gt;`, `&lt;|assistant|&gt;`, and `&lt;|observation|&gt;` delimit
  roles; initial system messages are supplied to Qwen as system context.
- One or more adjacent `&lt;tool_response&gt;...&lt;/tool_response&gt;` wrappers are
  consumed as a single observation. DS4 escapes the wrapper's own closing
  sentinel inside tool output, so literal role strings in tool data do not
  terminate the observation parser.
- GLM reasoning and tool tags remain exact. Historical tool-call blocks are
  entirely structural; tool-response payload text remains eligible for
  compression while its wrappers remain exact.
- The reusable Qwen prefix ends before the final native `&lt;|assistant|&gt;`
  generation marker, matching the existing DeepSeek moving-boundary rule.
- Server and agent retain exact target token IDs for an existing GLM KV prefix
  and retokenize only a compressed suffix.

This text parser cannot distinguish a literal GLM role marker in arbitrary
user or assistant prose from a genuine rendered control token after both have
been converted back to text. Tool responses are protected from this ambiguity
by wrapper-aware parsing. Literal role markers in other content remain a
documented robustness limitation and fail open when they make the transcript
structurally inconsistent.

### Qwen target integration design

A Qwen target is the one case where the draft and the target speak the same
grammar. DS4 renders a Qwen target with ChatML, which is the grammar Qwen3.5 was
trained on, so unlike the DeepSeek and GLM paths the draft prompt is the target
transcript **verbatim**: no re-render, and every draft token offset already lands
on the target bytes it came from.

- The server and agent select `DS4_SPEC_PREFILL_SYNTAX_QWEN` from the loaded
  model's own syntax (`SERVER_MODEL_SYNTAX_QWEN`, `AGENT_TOOL_SYNTAX_QWEN`).
  `AUTO` deliberately does not detect ChatML: the lifecycle hash gate uses
  `AUTO` over its existing fixtures and must keep its byte-exact results.
- Role markers are `&lt;|im_start|&gt;system|user|assistant` and the closing
  `&lt;|im_end|&gt;`. The dynamic span runs from the first user turn to the last
  assistant marker, which is the generation prompt.
- The tool and reasoning tags are the vocabulary entries **without** ChatML
  bars: `&lt;tool_call&gt;`, `&lt;/tool_call&gt;`, `&lt;tool_response&gt;`,
  `&lt;/tool_response&gt;`, `&lt;think&gt;`, `&lt;/think&gt;`. Writing them with
  bars is a real defect class, not a style choice: the barred spelling is the
  turn marker, so a gate that matched it would misread the transcript.
- A tool-result turn opens with `&lt;|im_start|&gt;user` and continues straight
  into one or more `&lt;tool_response&gt;` blocks with no newline between them. The
  turn, not the block, is the user message; its trailing `&lt;/think&gt;` stays
  structural.
- Tool-call stanzas inside a historical assistant turn are pinned whole, so the
  protocol text a past call contains is never rewritten.
- `parsed->system` is intentionally empty. The system turn is already part of
  the transcript, and a second copy would shift every byte range.

#### Tokenizer pairing gate

The verbatim mapping is only sound while both models share one tokenizer. When
the gate was written (recorded 2026-09-18) the pinned pair did: same `qwen35`
pre-tokenizer, the same 247,587 merges, and
248,313 of 248,320 ids byte-identical. The seven that differed are audio and TTS
slots the text-only target pads out, none of which can appear in a text
transcript.

`ds4_spec_prefill_check_tokenizers()` reads only the GGUF KV header of each file
(sequential metadata reads, never tensor data) and compares the pre-tokenizer,
the BPE merge table, the vocabulary size, and the ids of nine grammar tokens.
Front ends refuse to start on a proven mismatch and warn on metadata they cannot
read. A different pre-tokenizer family is the documented cross-family case and
stays allowed, because a DeepSeek or GLM draft re-renders the transcript and
assumes no token identity at all.

#### Qwen validation evidence

In the run recorded on 2026-09-18, `./tests/test_spec_prefill_native gguf/Qwen3.5-0.8B-Q4_K_M.gguf
--fixture tests/spec_prefill_qwen_long.txt --syntax qwen` compressed an 11,426-byte
rendered Qwen conversation to 5,786 bytes (50.6%) through the Metal draft
scorer, with the front end byte-identical to the lifecycle driven directly and a
resident second request byte-identical to the first.

#### Draft-cache reuse

Multi-turn conversations share a prefix with the previous request, so the draft
can keep the KV for that prefix instead of re-prefilling it. The feature is
implemented but **off by default**; set `DS4_QWEN35_KV_REUSE=1` in the
environment of whichever binary runs the scorer.

Without it every request is cold, which is easy to mistake for a bug: a 66k
draft prompt re-evaluates all 66k tokens on each call and the logs read
`draft KV cache: miss | cached=0 new=66011 total=66011 reuse=0.0%`. With it, the
Phase 3 soak (recorded 2026-09-18) measured `reused=31261 (100%)` at
`prefill=0.024s` after a 6.95s cold, with the second request byte-identical.

The gate is read once when the runtime opens, so it needs a restart, not a
rebuild. Two conditions still force a cold prefill regardless:

- the draft map reports a zero stable boundary, which is every single-turn
  prompt;
- the boundary moved *smaller* than the committed prefix, or the conversation
  shape changed underneath it.

The lifecycle re-validates the boundary per request rather than trusting the
commit, so a reused prefix is never assumed to still be valid.

### HY4 target integration design

HY4 reuses the DeepSeek and GLM path unchanged: the draft re-renders the
serialized transcript inside one Qwen user turn, so HY4's markers are plain
text to the draft and no token identity is assumed. The syntax-specific code
is classification and structural boundaries, in `ds4_spec_prefill.c` and the
`hy4` arm of `ds4_qwen_scorer.c`:

- `ds4-server` selects `DS4_SPEC_PREFILL_SYNTAX_HY4` from
  `SERVER_MODEL_SYNTAX_HY4`. `AUTO` detects HY4 by its leading
  `&lt;｜hy_start:6124c78e｜&gt;system&lt;｜hy_middle:6124c78e｜&gt;`, which every HY4
  render begins with (the template synthesizes a system turn when the request
  has none). `ds4-agent` selects the same syntax from its HY4 tool syntax
  (`AGENT_TOOL_SYNTAX_HY4`); its transcript opens with that system turn, which
  carries the tool prompt and the reasoning mode, and each tool result is a
  `tool` turn of `tool_response` blocks.
- Every marker is built from `DS4_HY4_TK` (`ds4.h`), the one copy of the
  `:6124c78e` suffix.
- A turn is `&lt;｜hy_start｜&gt;role&lt;｜hy_middle｜&gt;content&lt;｜hy_end｜&gt;` (each with the
  suffix). Every turn but the generation prompt closes, so the parser ends
  each one at its `hy_end` rather than judging which role marker is credible,
  as GLM must. Message data is escaped where it is tokenized: the engine's
  `ds4_engine_marker_list` holds every special-token text the tokenizer
  matches, and both the server's renderer and the HY4 chat hooks
  (`hy4_append_message`, and `hy4_tokenize_escaped` as the image turn's
  `chat.vision_turn_text`, so `ds4-agent` and the
  CLI too) write a marker inside content as `&lt;` plus the rest of its text
  (`ds4_marker_text_escape` in `ds4_tool_text.h`; tool content is also escaped
  against `&lt;/tool_response:6124c78e&gt;`). So the first `hy_end` after a turn
  opens is the real one, and retokenizing a rendered transcript creates no
  control token from content.
- System turns before the first user or tool turn are the Qwen system context,
  joined by a blank line. The leading one is cut at its
  `&lt;｜reasoning_mode｜&gt;reasoning_effort:E` tail, which is a control setting,
  not content. A system turn after the conversation starts is a pinned message.
- A `tool` turn is the tool-result user message. It must hold one or more
  adjacent `&lt;tool_response:6124c78e&gt;...&lt;/tool_response:6124c78e&gt;` blocks and
  nothing else before its `hy_end`; any other shape fails open. The server's
  recent-instruction protection treats it as tool output, not the instruction.
- An assistant turn is one message, think pair and tool calls included. The
  open generation prompt `&lt;｜hy_start｜&gt;assistant&lt;｜hy_middle｜&gt;&lt;think:6124c78e&gt;` ends the
  parse.
- Message spans run from after `hy_middle` to before `hy_end`, so turn markers
  are never selectable. Inside a span, the HY4 markers (turn markers, reasoning
  mode, think, tool calls, tool call, argument key and value, tool response)
  stay exact, and each historical `&lt;tool_call:6124c78e&gt;...&lt;/tool_call:6124c78e&gt;`
  is structural whole. Tool-response payload text stays eligible.
- The byte gate measures from the first user or tool turn to the last
  assistant marker; `last_message_only` starts at the later of the last user
  and the last tool turn before it. The reusable Qwen prefix ends before that
  final assistant marker, the same moving-boundary rule as DeepSeek and GLM.

`make test-spec-prefill-syntax` covers the byte gate, and the `hy4-single` and
`hy4-tool` cases of `make test-qwen-scorer-parse` cover the parser and draft
mapping against the reference in `tests/qwen_scorer_parse_ref.py`.

## Usage

All three programs expose the same tuning flags. Run
`./ds4 --help spec-prefill`, `./ds4-server --help spec-prefill`, or
`./ds4-agent --help spec-prefill` for the complete list.

```sh
./ds4 --spec-prefill --model target.gguf --ctx 32000 \
  --prompt-file tests/long_context_story_prompt.txt --temp 1

./ds4-server --spec-prefill --model target.gguf --ctx 32000

./ds4-agent --spec-prefill --model target.gguf --ctx 32000 --temp 1

# Paper's code-oriented policy
./ds4 --spec-prefill --spec-prefill-chunk 128 \
  --spec-prefill-delimiter '// omitted' --model target.gguf \
  --prompt-file long-code-task.txt
```

The default draft is `gguf/Qwen3.5-0.8B-Q4_K_M.gguf`. Override it with
`--spec-prefill-model FILE` or `DS4_SPEC_PREFILL_MODEL`. Builds without the
Metal scorer pass the prompt through unchanged.

## Defaults and rationale

| Setting | Default | Basis |
| --- | ---: | --- |
| Draft model | `gguf/Qwen3.5-0.8B-Q4_K_M.gguf` (Qwen3.5-0.8B) | Fastest locally validated native-262k draft; matched the larger candidates on the tested retention tasks |
| Keep fraction | 0.25 | Initial DS4 operating point; configurable |
| Lookahead | 8 | Both paper setup and DS4 validation |
| Selection chunk | 32 draft tokens | Cross-family LongBench/RULER setup |
| Pool width | 13 | Cross-family LongBench/RULER setup |
| Draft execution batch | 2048 tokens | Fastest measured value in the local 31k-token sweep |
| Draft context | 262,144 positions | Qwen3.5's native context limit; configurable extension is not claimed as validated |
| Minimum selectable bytes | 32768 | Avoids loading a draft model when compression cannot repay its latency |
| Maximum eligible bytes | 2400000 | Above it the draft's quadratic prefill would cost more than it saves; 0 disables |
| Delimiter | `[...]` | Cross-family general benchmark setup |

The draft execution batch and the 32-token selection chunk are unrelated. The
former controls the draft's execution memory and throughput; the latter is part of the
selection algorithm. Changing only the execution batch should not change
importance scores or selected chunks.

The draft lookahead always uses greedy decoding (temperature 0). This is part
of importance scoring and is independent of the target model's generation
temperature. If the target is run with `--temp 1`, normal answer text and tool
parameter values still use temperature 1. DS4 separately forces only the
machine-readable DSML grammar bytes to greedy decoding while a tool stanza is
being emitted, which reduces malformed tool calls without making the whole
response greedy.

## Memory implementation

The scorer must never materialize attention with shape proportional to
`layers * heads * prompt_length * prompt_length`. It streams the prompt into
the draft KV cache, then records attention only for each one-token lookahead
query. This bounds the recorded score rows to approximately
`layers * heads * lookahead * prompt_length` and avoids the 155+ GB
allocation and swap growth of the first scorer (recorded 2026-09-18).

## Logging contract

Logs distinguish:

- original target tokens;
- compressed target tokens;
- input, selectable, and output bytes;
- draft model load, tokenization, lookahead scoring, and selection time;
- every Qwen draft prefill chunk with chunk and running-average throughput;
- Qwen model residency plus draft-KV hit/miss, cached tokens, newly evaluated
  tokens, total tokens, and reuse percentage on every scoring request;
- one line per completed lookahead token. The native scorer replaced the MLX
  worker, so there are no `mlx_active`/`mlx_peak`/`mlx_cache` fields and no
  separate phase-start or selection start/finish lines;
- aggregate Qwen draft prefill throughput;
- target-model prefill throughput independently of the draft: server logs
  each completed target chunk and a running average, the interactive agent
  footer shows live average throughput, non-interactive agent logs the final
  cached/suffix rate, and CLI logs progress plus its final aggregate rate;
- server TTFT measured from accepted-request handling through availability of
  the first generated target token, broken into draft/scorer time, explicitly
  named `DeepSeek` or `GLM` native/compressed target prefill,
  first-target-token time, and other request setup (including request parsing,
  vision encoding, and queue time);
- target-only speedup; and
- end-to-end speedup including draft time.

Server and agent logs also identify whether only a new suffix was eligible and
how much of the existing target KV prefix was reused.

Temperature logs name both domains explicitly: `draft_lookahead_temp=0` is
the deterministic Qwen attention probe, while `target_temp` is the configured
target generation temperature.

### Reported throughput is only comparable within one thermal regime

Every `t/s` figure above reflects the current power state of the SoC, not a
device constant. Measured on the M5 Max, 2026-09-18, running this workload:
sustained load settled into a lower clock after roughly four minutes and did not
return to burst until the machine had been idle for several minutes. The run
used 466 cold prefills of an identical 1644 evaluated tokens:

| phase | median |
| --- | --- |
| first 10% of the run (burst) | 870.7 t/s |
| last 10% of the run (plateau) | 547.0 t/s (63% of burst) |
| after 7 minutes idle | 881.4 t/s (101% of burst) |

The decay was not specific to the target model. Splitting the two stages of a
speculative-prefill request over the same run gave draft 0.585s → 0.810s (1.38×)
and target 1.888s → 3.005s (1.59×): two different models in one process degrade
together, which no cache or state defect in the target path can produce. Full
recovery after idle rules out accumulating state.

Reading these logs:

- A `t/s` figure from the first minutes of a session is not comparable with one
  taken later in the same session. Compare like-for-like within a regime, or
  re-measure after an idle period.
- Cold-start and chunk-size effects are separate and often larger. Reported
  throughput for a completed chunk is `evaluated_tokens / seconds`, so a chunk of
  a few hundred tokens absorbs the same fixed per-request cost as a large one and
  reads far slower. Across a 9,578-prefill sample the median for chunks under 500
  tokens was 119.2 t/s against 366.6 t/s for chunks over 3000, a 3× spread with
  no change in the underlying rate.
- `pmset -g therm` reporting "no thermal warning level has been recorded" is not
  evidence against this. It records emergency throttle levels only, not ordinary
  sustained clock settling.

Reproduction: send continuous cold prefills of a fixed evaluated-token count,
with a per-request nonce as the first token so no run can reuse the previous
run's prefix, and read `evaluated_tokens / seconds` from the completed
`prefill chunk` line. Then stop, leave the machine idle for several minutes, and
re-measure. A burst → plateau → burst pattern is the signature; a steady decline
that does not recover is not this, and would indicate a real defect.

The server TTFT line is explicit rather than inferred from the first 50-token
decode progress report. The G1 smoke test of 2026-09-07 logged:

```text
ds4-server: chat ctx=0..7729:7729 RESPPROTO TTFT(first generated token)=17.951s | draft/scorer=3.910s | DeepSeek compressed target prefill=14.039s | first target token=0.000s | other=0.002s
```

For an uncompressed request the same field reads `DeepSeek native target
prefill`. This is model first-token latency measured inside `ds4-server`; a
cold demand-loader startup before the request reaches the server remains part
of client-observed TTFT, not this server-side number.

A long draft phase logged these lines (recorded 2026-09-18). The prefix is
`[sp-native]` because the in-process native scorer owns them.

```text
[sp-native] Qwen3.5 runtime ready: chunk=2048 capacity=66560 weights=0.41 GiB kv=0.76 GiB recurrent=19.27 MiB workspace=312.00 MiB
[sp-native] draft KV cache: miss | cached=0 new=66011 total=66011 reuse=0.0%
[sp-native] draft prefill 2048/66011 (3.1%) chunk=18475.9 tok/s avg=18475.9 tok/s elapsed=0.11s
[sp-native] draft prefill 4096/66011 (6.2%) chunk=8678.1 tok/s avg=16093.8 tok/s elapsed=0.25s
...
[sp-native] lookahead 1/8 token=40
[sp-native] lifecycle: stable=66005 reused=0 (cold) prefill=3.285s (20093.0 tok/s over 66011) lookahead=0.029s
```

The per-chunk, running-average, and aggregate rates are all measured over the
tokens that call actually evaluated, so a warm request that reused a cached
prefix is not credited with throughput for work it never did.

The development oracle `probes/sp_scorer.py` also prints the exact selection configuration, including the two
different chunk concepts and delimiter:

```text
[sp] selection config: keep=0.250 chunk=128 lookahead=8 pool=13 delimiter='// omitted'
```

Draft chunk throughput normally declines as the cached context grows because
each later query attends over a longer key/value history. This is different
from a logging error or an execution-batch change. If a compressed target fits
inside one target kernel, there is no intermediate target callback; the CLI's
final `ds4: prefill` rate is the measurement for that single pass. The CLI's
speculative summary calls the second phase `target run`, not target prefill,
because that wall clock includes target model open, prefill, and generation.
Its `end-to-end` value includes both draft and target-run time.

## Validation evidence

These are the runs that established the contracts above. The first ones were
recorded in this document by 2026-09-18 with no closer date; the two run logs
below carry their own dates.

On `tests/long_context_story_prompt.txt` with the large DeepSeek target, the
30,474-token prompt became 7,797 tokens at 25% keep, and a 128-token quality
run returned all 16 expected name/value facts exactly.

The draft execution batch sweep ran 512, 1024, 2048, and 4096. Selection
results were identical; 2048 was the fastest, which is why it is the default.

First-class front-end integration was exercised with the same target GGUF:

- `ds4` and a cold `ds4-server` OpenAI chat request each compressed the story
  prompt and returned `Bob`.
- A stateless multi-turn server request preserved the prior assistant answer
  (`Bob=34`), compressed the prompt, and correctly answered `Alice` as the next
  person.
- A `ds4-agent` one-shot prompt exercised the normal, non-raw agent path.
- A live `ds4-agent` tool test ran with target temperature 1. The model emitted
  and executed a `read` DSML call, its 6,569-byte tool result triggered a second
  draft pass, and the model returned the required `TOOL_READ_OK` answer.
- A live `ds4-server` OpenAI tool test also ran at target temperature 1. The
  first response emitted `read` with the requested path and line arguments.
  The follow-up request supplied that call ID and a large tool result; the
  server kept the 532 live target tokens, compressed the full logical prompt,
  prefilled only the 560-token suffix, and returned `SERVER_TOOL_OK`. The
  response usage reported `cached_tokens=532` and `cache_write_tokens=560`.
- A two-user `ds4-agent` stdin session exercised the ordinary follow-up path.
  Both long user turns were scored independently, the model returned
  `FIRST_OK` and `SECOND_OK`, and the second turn retained every live target
  token while prefilling only its compressed suffix.

The live tool tests used `--spec-prefill-min-bytes 500` specifically to force
the moderate-sized synthetic tool results through the draft. An earlier test
set that threshold to 100, which also compressed the 185-byte user instruction;
at a 25% chunk keep rate the target no longer followed the tool imperative.
That is not representative of the 32,768-byte production default: short turns
are deliberately left intact because their draft overhead cannot repay itself
and coarse chunk removal can disproportionately damage a short instruction.

The live tool test also found and verified the fix for a target KV reuse defect.
Before the fix, the second tool round logged `cached=0` and replayed all 2,428
compressed target tokens. The unchanged text prefix had been rendered and then
retokenized as part of the whole compressed prompt; a byte-identical string can
receive a different BPE segmentation at a newly introduced tokenizer boundary,
so it no longer matched the already-evaluated target token IDs. The fix copies
the live checkpoint's target token IDs verbatim, protects their exact rendered
byte prefix from the scorer, verifies the scorer returned that prefix unchanged,
and tokenizes only the compressed suffix. The repeated test logged
`live=2006 common=2006 protected=2006`, then
`cached=2006 suffix=417`; target sync processed only that 417-token suffix and
again returned `TOOL_READ_OK`.

A synthetic structure test preserved every occurrence and ordering of
DeepSeek User/Assistant/EOS boundaries, `&lt;think&gt;` tags, `&lt;tool_result&gt;` tags,
and DSML tool-call/parameter tags. A long-prompt structural regression also
reproduced the original single-turn selection and retained all 16 expected
facts.

## Validation run log: 2026-09-07

The following tests were run against
`DeepSeek-V4-Flash-Vision-Exp-Layers37-42Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-AProjQ8-SExpQ8-OutQ8.gguf`
with the local Qwen draft candidates. Results are not collapsed into a single "pass"
when a semantic or formatting assertion failed.

### Baseline versus speculative-prefill timing

Speedup in this table compares target prefill with the full prompt against the
complete speculative prefill path: draft/scorer time plus target prefill of the
compressed prompt. Decode time is excluded because high reasoning can produce
a different number of tokens between stochastic runs.

| Context | Draft model | DeepSeek native target prefill | Draft/scorer | DeepSeek compressed target prefill | Combined prefill path | Speedup | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 32k | Qwen3.5-0.8B | 57.68s | 3.96s | 14.19s | 18.15s | **3.18x** | Exact matched request: native and speculative answers were both 16/16. Saved 39.53s (68.5%) before generation. |
| 64k | Qwen3.5-0.8B | 142.54s | 9.29s | 30.00s | 39.29s | **3.63x** | Exact matched request with zero cached target tokens in both runs; native and speculative answers were both 16/16. Saved 103.25s (72.4%) before generation. |
| 128k | Qwen3.5-0.8B | 329.11s | 26.81s | 59.60s | 86.41s | **3.81x** | Exact A/B prompt prefill; speculative high-thinking answer was 16/16. |
| 256k | Qwen3.5-0.8B | 955.61s | 99.17s | 134.78s | 233.95s | **4.09x** | Exact uncached native prefill control; speculative high-thinking answer was 16/16. Saved 721.66s (75.5%) before generation. |

These are the conventional doubling points; there is no additional standard
power-of-two context between 64k and 128k. The earlier dense-Qwen 32k result
was 1.95x and was historical data, not part of the 0.8B matrix.
The feature activates at 32,768 eligible source bytes by default (about 7k
tokens for this English fixture), so the benchmark matrix starts above its
actual activation floor.

| ID | Surface and workload | Configuration | Result |
| --- | --- | --- | --- |
| B1 | Build and model-free regression suites | Metal binaries/tests; CPU front-end object compilation; both C suites; Python byte-compile and scorer import/help under oMLX; shell syntax; `git diff --check` | Pass. Both C suites reported OK, Metal and CPU front ends compiled warning-free, and all corrected static/runtime-loading checks passed. |
| Q1 | OpenAI Chat, 140,138-byte story retrieval, 16 distributed facts | keep .25, chunk 32, target temp 0, no thinking | Pass. All 16 name/value lines were exact. |
| Q2 | Responses API, long three-fact archive | keep .25, target temp 0, reasoning effort none | Pass. Exact `ALPHA/BETA/GAMMA` answer and zero reasoning tokens. |
| Q3 | Anthropic Messages, long three-fact archive | keep .25, **target temp 1**, thinking disabled | Pass. Exact `NORTH/SOUTH/EAST` answer and `end_turn`. This confirmed greedy draft lookahead does not override target temperature. |
| Q4 | OpenAI Chat, three repeated stochastic long-prompt retrieval trials | keep .25, **target temp 1**, seeds 101/202/303 | Pass 3/3. Every trial returned exact `ORBIT=saffron\|HARBOR=quartz\|MEADOW=indigo` and stopped normally. |
| Q5 | Conflicting evidence: obsolete value, unsigned draft, final signed value | keep .25, target temp 0 | Pass. Selected exact `LATEST=emerald`. |
| Q6 | Three-hop state tracking: key to person, person to crate, crate to dock | keep .25, **target temp 1**, seed 404 | Pass. Returned exact `KEY_LOCATION=Dock 9`. |
| Q7 | Four-field incident synthesis across a long timeline | keep .25, **target temp 1**, seed 505 | Pass. Returned the exact cause, impact, permanent fix, and owner. |
| Q8 | Free-form five-point story summary with native A/B | keep .25 and native, target temp 0 | Semantic pass with a small detail tradeoff. Compressed output covered all five predeclared rubric items, obeyed the exact-five-bullet/no-value-dump format, and did not invent a different plot; native output was somewhat richer. |
| Q9 | Qwen3.5 draft comparison, 31k story | 0.8B, 2B, and 4B MLX 4-bit; keep .25, chunk 32, lookahead 8, batch 2048 | The 0.8B scorer took 3.35s (2.41s prefill at 12,944.9 tok/s), 2B took 4.06s (3.11s at 10,026.5 tok/s), and 4B took 9.42s (8.13s at 3,837.5 tok/s). All retained all 16 literal facts. Integrated target tests returned 16/16 for 0.8B and 2B; 4B returned 15/16 (`Iris=81` instead of 64). The smallest model was both fastest and best on this task. |
| A1 | OpenAI Chat SSE transport with a long prompt | keep .25, target temp 0, usage requested | Pass. `STREAM_OK` arrived across three content deltas, followed by `finish_reason=stop`, a usage event, and `[DONE]`. |
| C1 | `ds4-agent` read-only code investigation using the real `read` tool | min bytes 8,000, keep .25, target temp 1 | Pass semantically. The tool result was compressed, the cached target prefix was reused, and only the suffix was prefilled. The answer correctly identified `waitpid(..., WNOHANG)`, the callback, `SIGTERM`, and the one-second `SIGKILL` fallback, ending in `CODE_TOOL_OK`. |
| C2 | Synthetic 71,742-byte C review, general selection policy | chunk 32, delimiter `[...]`, target temp 0 | Pass. 27,017 target tokens became 6,884 and the exact missing `errno=0`/`ERANGE` diagnosis was returned. Draft 11.99s; target prefill 12.69s. |
| C3 | Same C review, paper's code policy | chunk 128, delimiter `// omitted`, target temp 0 | Pass. 27,017 target tokens became 6,781 and the exact diagnosis was returned. Draft 12.04s; target prefill 13.49s. The code policy was slightly smaller in this one run but not faster end to end. |
| C4 | Multi-file agent reasoning over shared header and server branch | min bytes 8,000, keep .25, target temp 1 | Pass. Used reads of both requested files, compressed the combined tool-result turn, followed the cancellation enum to the no-HTTP-500 branch, and ended with `MULTIFILE_OK`. No files were modified. |
| C5 | Isolated multi-file C patch workflow with a required 500-line tool read | min bytes 8,000, keep .25, target temp 1 | Pass. The long tool result was compressed; the target reused its cached prefix and prefilled only the suffix. The agent then read the exact task/header/source/tests, changed only `config.c`, ran `make test`, reread the result, and returned `PATCH_OK`. Independent ASan/UBSan and extra edge-case tests passed; byte comparisons confirmed the protected task, header, test, and Makefile were unchanged. |
| S1 | Interactive agent lifecycle | long turn, `/save`, `/new`, `/switch`, short follow-up | Pass. The saved session was restored, its prefix reused, and the agent returned exact `RESTORE_OK Bob=34`. The test session was then deleted. |
| X1 | Server disconnect during active draft prefill | client timeout 1.001s | Pass after fix. Server cancelled the scorer at 1.10s, removed its temp files, left no Qwen child, and remained responsive at `/v1/models`. |
| X2 | Batched server: second client disconnects while waiting for scorer mutex | two resident sessions; first request owns Qwen | Pass after fix. The second request exited without launching a stale scorer after the first released the mutex; only the first draft pass ran. |
| X3 | Agent Ctrl-C during an active draft pass | interactive PTY | Pass after fix. Agent and scorer exited promptly and left no scorer process or speculative-prefill temp files. |
| X4 | Model-free external-process failures | fake sleeping scorer and fake exit-7 scorer | Pass. Cancellation returned `DS4_SPEC_PREFILL_CANCELLED` in under two seconds; a nonzero child exit was reported as an error. These are permanent unit regressions. |
| X5 | CLI contract and pre-load failure matrix | missing prompt, valid prefix-file conflict, even pool, empty delimiter, missing draft directory, missing scorer | Pass. Parse/compatibility errors exited 2; unavailable runtime assets exited 1; all failed before target-model initialization. |
| X6 | SIGINT during scorer execution in one-shot CLI and non-interactive raw agent | fake 30-second CLI scorer; real Qwen agent scorer | Pass after fix. Both exited 130, terminated the scorer process group, and left no scorer/helper processes or speculative-prefill temp files. The CLI test also proved the target was not opened. |
| X7 | Original 393,216-position extension policy and over-limit identity fallback | native option/parser unit; real Qwen forced-limit run; production restart | Historical pass, later superseded by the native-range decision in defect 7. The parser still accepts an explicit extension, and a forced over-limit scorer run reproduced the source byte-for-byte so the shared layer classified it as a clean native skip. The supported default is 262,144. |
| R1 | Demand-loaded runner family `deepseek-vision-spec` | launchd supervisor, family selector, separate KV directory | Pass. The live server command contained the Vision-Exp target, `--vision DeepSeek-V4-Flash-Vision-Encoder.gguf`, and `--spec-prefill`; discovery advertised `deepseek-v4-flash-vision-exp-spec-prefill`. Invalid family names exited 2 without changing selection. The original `deepseek-vision` family remained the native control. |
| V1 | Real attached-encoder vision suite through the speculative family | six OpenAI image requests, target temp 0 | Pass 6/6: diagram reading, OCR, spatial reasoning, screenshot inspection, photograph recognition, and an unrelated-image negative. Logs showed the vision encoder loaded and every request took the intentional `speculative prefill skipped for a multimodal request` path. This validated native vision pass-through, not image compression. |
| V2 | Long text request through the same loaded vision-enabled family | 140,204-byte story, keep .25, target temp 0 | Pass. The text branch invoked Qwen, compressed the prompt, and returned all 16 facts exactly. |
| T1 | Agent story keep-rate comparison | same deterministic task at .25 and .35 | At .25: exact 16/16 visible answer plus one unnecessary `bash true`, 9,664 target prompt tokens, draft 13.67s, target prefill 15.81s. At .35: exact 16/16 with no tool call, 12,758 target prompt tokens, draft 13.42s, target prefill 21.96s. Native control: exact 16/16 with no tool call. |
| L1 | Live Responses API coding session through `deepseek-vision-spec` | 443,923 input bytes, 128,632 Qwen tokens, 123,540 target tokens, keep .25, target temp 1, tools enabled | **Performance failure.** Full-precision Qwen3 draft prefill took 1,156.00s (111.3 tok/s average) and its eight-token lookahead took another 670.88s. The wrapper reported 1,829.14s total draft time. Compression produced 44,614 target tokens (63.9% reduction). The server emitted no tool call and the semantic response body was not captured by this log audit, so this is only a transport/completion result, not a semantic pass. |
| L2 | 128k repeated-story Responses test | 0.8B draft, 121,821 target tokens, keep .25, target temp 1, reasoning high, output budget 2,048 | Pass. All 16 assignments were exact. Standalone 128k scorer totals were 26.45s/29.93s/88.72s for 0.8B/2B/4B; each retained all 16 literal facts. |
| L3 | Native-limit repeated-story Responses test | 0.8B draft, 249,279 Qwen tokens, 243,617 target tokens, keep .25, target temp 1, reasoning high, output budget 2,048 | Pass through direct server after transport diagnosis. The response stopped normally and all 16 assignments were exact. Scorer MLX peak was 15.83 GiB with no observed swap growth or thermal warning. |
| L4 | 64k Responses native/spec A/B | 0.8B draft, keep .25, target temp 1, reasoning high, output budget 4,096 | Pass. Both accepted runs had zero cached target tokens and returned all 16 assignments exactly. |
| X8 | Demand-load supervisor transport regression | 1,200,001-byte invalid upload; real high-thinking spec request; real high-thinking no-spec request; disconnect during scoring | Pass after fixes. The large upload returned the complete structured HTTP 400 instead of resetting. Spec returned HTTP 200 and 16/16 facts, no-spec returned exact `OK`, discovery/health remained correct, and a one-second disconnect cancelled the scorer after 0.25s with no child or temp-file leak. |
| G1 | Explicit server TTFT logging | Live Responses request through `ds4-serv`, spec family, zero cached target tokens, one-token output smoke | Pass. The server's first-generated-token TTFT summed exactly to its draft/scorer, compressed target prefill, first-token sampling, and other setup parts. The request intentionally used one output token only to validate timing instrumentation, not response quality. |
| X9 | Pi tool-result control-marker regression | focused parser suite plus real Qwen3.5-0.8B scorer replay; one and two adjacent tool results containing literal DeepSeek User, Assistant, EOS, thinking, DSML, and escaped tool-result-close text | Pass after fix. All four focused tests passed, including malformed-input fail-open before draft-model loading. The real two-result replay completed with no parse error and preserved all outer chat/tool boundaries. Both `ds4-server` and `ds4-agent` rebuilt without warnings. |
| P1 | Persistent Qwen model and incremental draft KV | Growing multi-turn DeepSeek transcripts through the Python worker protocol and C integration | Pass after defect 32. The worker preserves the original logical-transcript prefix rather than the compressed target prompt. A real three-turn run reused 4,844 of 4,885 stable draft tokens (99.2%) and evaluated only 41 new tokens. The permanent C regression confirms two calls launch only one worker; cancellation kills the resident worker cleanly. |

## GLM implementation and validation log: 2026-09-08

These runs used `GLM-5.3-Flash-Q2.gguf`, its separate
`GLM-5.3-Flash-Vision-Encoder.gguf`, and the existing Qwen3.5-0.8B MLX 4-bit
draft. Unless noted, target temperature was 1 and GLM reasoning was high.
Speedup below compares native GLM target prefill against the complete
speculative prefill path: Qwen draft/scorer plus GLM compressed target
prefill. Every request was uncached, used a 4,096-token output budget, and
returned all 16 assignment lines exactly. The 32k row uses the original cold
story fixture; the other rows use one deterministic repeated-story fixture for
byte-matched native/speculative A/B requests.

| Context | GLM native target prefill | Qwen draft/scorer | GLM compressed target prefill | Combined prefill path | Speedup | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32k | 95.897s | 4.193s | 20.355s | 24.548s | **3.91x** | 71.349s (74.4%) |
| 64k | 180.986s | 9.465s | 43.950s | 53.415s | **3.39x** | 127.571s (70.5%) |
| 128k | 433.200s | 31.241s | 97.605s | 128.846s | **3.36x** | 304.354s (70.3%) |
| 256k | 976.188s | 130.853s | 211.737s | 342.590s | **2.85x** | 633.598s (64.9%) |

| ID | Surface and workload | Result |
| --- | --- | --- |
| GLM1 | Shared build plus parser regressions | Pass. `ds4-server`, `ds4-agent`, and both front-end test binaries compiled without warnings; `ds4-agent` tests passed. Ten focused Python parser tests passed, including single-turn GLM, multi-turn assistant history, adjacent tool responses, literal GLM role text inside escaped tool output, inter-turn system reminders, malformed response handling, and complete historical tool-call preservation. Existing DeepSeek parser cases remained green. |
| GLM2 | Cold OpenAI Chat story retrieval | Pass. Qwen classified `format glm`, compressed the target prompt, and all 16 assignment lines were exact. |
| GLM3 | OpenAI Chat tool call and tool-result follow-up | Pass. The first request was compressed, then emitted exactly one `lookup_assignment({"name":"Bob"})` call. The replay containing that historical GLM call and a `&lt;tool_response&gt;` was compressed with the complete call block kept structural, and the model returned exact `TOOL_GLM_OK`. The resident Qwen model was reused. The draft KV miss was expected only because the first single-user request and later serialized multi-turn request use different Qwen renderings; it was not evidence that compressed-prompt KV was the correct persistent representation. |
| GLM4 | Native `ds4-agent` built-in read tool | Pass. A production-threshold long prompt was compressed and invoked the real `read` tool. The returned 500-line result was below the normal 32,768 eligible-byte threshold and therefore correctly bypassed Qwen; GLM reused its cached target prefix, prefilled only the suffix, and returned exact `AGENT_GLM_TOOL_OK`. |
| GLM5 | Agent persistent-Qwen KV mechanics | **Invalid acceptance criterion; superseded by defect 32.** The threshold was intentionally lowered to 1,000 bytes for this focused test. Although the worker logged a hit, it reused only 427 template/system tokens while recomputing 8,281 tokens. That proved worker residency and a tiny common prefix, not conversation-KV reuse. The target result `AGENT_GLM_KV_OK` remains a valid functional check, but this row must not be cited as proof of efficient draft reuse. |
| GLM6 | Attached-encoder image request through a spec-enabled GLM server | Pass. The server loaded the GLM vision encoder, logged `speculative prefill skipped for a multimodal request`, performed native GLM prefill, and exactly transcribed all six fields in `tests/vision-fixtures/glm53/text.png`. No Qwen worker was launched for the image. |
| GLM7 | Demand-loaded `glm-spec` runner entry | Pass. `glm-spec` is registered in `ds4-serv`, `ds4-model`, the launcher's family switch, supervisor discovery, and runner documentation. It uses the same GLM target and vision encoder, Qwen3.5-0.8B with a 262,144 draft limit, `CTX=262144`, and the separate `~/.ds4/kvcache/glm-spec` target namespace. Ordinary `glm` remains unchanged as the native control. Shell and Python syntax checks passed, and an isolated live supervisor advertised `glm-5.3-flash-spec-prefill` while leaving the user's selected production family unchanged. |
| GLM8 | Responses, Anthropic Messages, and OpenAI Chat SSE transports | Pass with the scoring threshold lowered only to keep this transport test fast. Responses returned exact `RESPONSES_GLM_OK`; Anthropic returned exact `ANTHROPIC_GLM_OK` with `stop_reason=end_turn`; SSE streamed exact `SSE_GLM_OK`, emitted usage, and terminated with `[DONE]`. All three logs named `GLM compressed target prefill`. |
| GLM9 | Cold 32k/64k/128k/256k native/speculative matrix | Pass. All eight target runs returned the exact 16-line answer with target temperature 1 and high reasoning. The 256k Qwen pass peaked at 13.39 GiB, finished with 0.00 GiB allocator cache after its persistent-KV commit, and showed no paging cliff or unexplained stall. |

### Defects found

1. **Cancellation blocked in `waitpid`.** The initial implementation called
   `waitpid(pid, &status, 0)` and supplied no request cancellation callback.
   A disconnected server client could therefore leave Qwen running to
   completion. The fix adds a cancellation callback, polls with
   `waitpid(..., WNOHANG)` every 10ms, sends `SIGTERM`, escalates to `SIGKILL`
   after one second, reaps the child, cleans both temporary files, and returns
   a distinct cancelled result. The scorer has its own process group, so helper
   children receive the same termination signals. Waiting for the server's
   single scorer mutex is cancellation-aware as well.
2. **Agent tool boilerplate dominated the draft query.** In a valid plain-story
   agent test, Qwen's lookahead was a DSML tool-call prefix. Selection then
   lost six of the 16 requested facts. The fixed agent policy keeps the system
   prompt exact for DeepSeek but omits it from Qwen's ranking context. The
   lookahead became `Alice=52 ... Bob=3`, and the repeated target answer
   recovered 16/16 facts.
3. **Residual quality regression and measured mitigation:** the fixed
   25%-keep agent story run made
   one unnecessary `bash true` tool call before returning the exact 16-line
   answer. The uncompressed temp-0 A/B control returned the same facts without
   the tool call. A 35%-keep repeat also returned all facts without the tool
   call, at the cost of 3,094 more target prompt tokens and 6.15s more target
   prefill. One task was insufficient evidence to change the
   default, and it must not be described as full behavioral parity merely
   because the visible answer was correct. A later
   raw-completions re-probe of the same compressed input with reasoning off
   (seeds 4242 and 7, `probes/story_answer_probe.sh`) returned the 16/16
   ledger with no tool call, so the spurious call is a harness/thinking-mode
   interaction, not deterministic selection behavior.
4. **Nested control-marker misuse:** one lifecycle test passed the already
   rendered story fixture as an agent user message, embedding literal DeepSeek
   role markers inside another user turn. It returned only 10/16 facts. This is
   not the normal agent input path and is excluded from quality claims, but
   reserved-control-token handling remains a robustness case to address.
5. **One-shot front ends could orphan the scorer on SIGINT.** The scorer uses a
   separate process group so DS4 can terminate its helper processes safely.
   Before the fix, `ds4` had no SIGINT handler during the pre-target draft
   phase, and `ds4-agent --non-interactive` installed no SIGINT handler at all;
   terminating the parent could therefore leave Qwen alive. The CLI now
   installs its interrupt latch around draft scoring and returns 130 after
   cleanup. The non-interactive agent now forwards its SIGINT request to the
   worker, handles raw-prompt scorer cancellation as an interruption rather
   than a model error, waits for a stable idle boundary, and returns 130.
6. **Runner model-selection helper was missing.** `ds4-serv` referenced
   `~/.local/bin/ds4/ds4-model`, but that file did not exist, so even
   `ds4-serv model status` exited 1. The helper was restored with atomic,
   mode-0600 state-file writes; status, family selection, invalid-family
   rejection, and the documented `kick` command are now implemented. The new
   speculative family was registered consistently in the helper, management
   CLI, launch script, supervisor discovery table, and runner README.
7. **Draft context was initially extended past model metadata without a
   boundary-scale quality result.** The earlier policy set 393,216 because
   the MLX RoPE path did not mechanically reject it. That was not evidence of
   model quality at that length. The default and production spec family now
   stop at Qwen3.5's native 262,144 positions; identity output remains a clean
   native-prefill fallback beyond the configured limit. A separate 393k
   extension experiment must be explicitly requested and cannot redefine the
   supported default.
8. **The 30k tests hid a severe long-context memory/performance cliff.** A
   live 128,632-token Qwen draft used the dense Qwen3-4B model's full-precision
   KV cache while the approximately 93 GiB target remained loaded. The draft
   KV payload alone is approximately 17.7 GiB at this length
   (`36 layers * K/V * 8 KV heads * 128 dimensions * fp16`). The GPU driver
   reported 149.49 GB allocated on a system with 137.44 GB of physical memory,
   device utilization was only 16%, free-memory readings fell to 8-10%, and
   swap repeatedly grew into the 10-16 GB range. Draft chunk throughput fell
   from 4,356.9 tok/s initially to 24.3 tok/s at the end. macOS reported no
   thermal or performance warning, and no thermal-monitor event was present;
   a process sample showed the scorer waiting inside `mlx::core::eval`.
   Therefore this is primarily full-attention scaling plus memory paging, not
   evidence of thermal throttling. That Qwen3-4B configuration was not
   production-viable at 128k on that machine.
9. **Lookahead scoring had no progress heartbeat.** After draft prefill, the
   scorer printed nothing until all eight lookahead tokens completed; in L1
   this created 670.88 seconds of unexplained silence. The scorer source now
   logs lookahead start, every completed step, selection start/finish, and MLX
   active/peak/cache memory on progress lines. This was validated at 31k,
   128k, and 249k draft lengths with all eight steps visible.
10. **Qwen3.5 template trimming initially broke prompt mapping.** The Qwen3.5
    chat template trims trailing user whitespace. That removed the final
    newline after a DeepSeek generation prefix in multi-turn input and the
    final newline of a plain single-user prompt, so the scorer's requirement
    that the entire input occur byte-for-byte rejected both forms before
    inference. The mapper now locates either form after removing only trailing
    whitespace and caps the draft content range before Qwen's closing template
    tokens. Target reconstruction and its exact-prefix checks remain unchanged.
    The fixed mapper passed single-turn and multi-turn smoke tests on the 0.8B,
    2B, and 4B Qwen3.5 models, plus integrated 31k/128k/249k requests.
11. **The demand-load proxy reset uploads larger than its immediately writable
    socket buffer.** It put both sockets in nonblocking mode but called
    `sendall()` and treated `EAGAIN` as a dead connection. A 1.12 MB request
    therefore reset before reaching `ds4-server`. The supervisor now queues
    bytes per destination and uses selector write readiness to drain them.
12. **The first buffered-proxy fix could discard a final response at EOF.** If
    upstream EOF and the final response arrived in the same selector batch,
    pair teardown dropped bytes still queued to the client. EOF handling now
    unregisters the source but retains the destination until its queue drains.
    The large-upload, spec, no-spec, discovery, health, and disconnect checks
    in X8 passed after this correction.
13. **Changing runner families could leave the old family serving traffic.**
    `ds4-model` atomically changed the selection file but did not restart an
    already-idling upstream server. One attempted speculative 64k run therefore
    reached the previous native server, reused 61,440 native-cache tokens, and
    never invoked Qwen; it is excluded. The supervisor now refreshes selection
    state before routing every accepted request. Existing inference drains
    safely, while new inference receives HTTP 503 until the old family unloads.
    `ds4-model` waits for selection acknowledgment without killing active work.
    A regression switched spec -> native -> spec and verified discovery after
    each change; the accepted spec run then logged the spec flag, the
    `deepseek-vision-spec` cache path, Qwen progress, and zero cached target
    tokens.
14. **Literal DeepSeek protocol markers in Pi tool output crashed the scorer.**
    Two real Pi sessions failed partway through their rendered prompts. In both cases the immediately preceding assistant action read
    or printed `probes/sp_scorer.py`, its diff, or
    `docs/SPECULATIVE_PREFILL.md`. Those files contain literal
    `&lt;｜User｜&gt;`, `&lt;｜Assistant｜&gt;`, and `&lt;｜end▁of▁sentence｜&gt;` strings. DS4
    correctly treats tool output as data inside
    `&lt;tool_result&gt;...&lt;/tool_result&gt;`, but the scorer parser used a global
    `find("&lt;｜Assistant｜&gt;")` to end each rendered user turn. It therefore
    treated the marker copied from the file as a real role boundary and later
    raised `unrecognized DeepSeek transcript structure`. Pi retried the same
    unchanged request three or four times, so every retry failed at the same
    offset and surfaced as HTTP 500. The parser now consumes one or more
    adjacent tool-result wrappers before looking for the real assistant
    boundary. This is safe because the server renderer already escapes an
    occurrence of the wrapper's closing sentinel inside tool data. A focused
    regression covers single and adjacent results containing every relevant
    control marker. As a second line of defense, a dedicated transcript-
    structure exception is handled before Qwen loads: the scorer logs the
    reason, writes the original prompt byte-for-byte, and exits successfully.
    The shared C layer recognizes identity output as a clean skip, so server
    and agent continue with native DeepSeek prefill instead of failing the
    valid request. Skip logs now say `target prompt unchanged` rather than
    incorrectly claiming every identity result was below the byte threshold.
15. **The draft model and its KV were rebuilt on every turn.** The original C
    bridge forked a one-shot Python scorer for each request. Consequently every
    eligible agent/server turn reloaded Qwen, called `make_prompt_cache`, and
    evaluated the entire Qwen-rendered transcript even when DeepSeek already
    had an exact protected target prefix. This was an implementation shortcut,
    not a requirement of either paper. The bridge now maintains a persistent
    Python/MLX worker, loads Qwen once, and retains an exact token-prefix draft
    cache between calls. A growing Qwen rendering is not simply append-only:
    its closing user/generation-template suffix moves when the next DeepSeek
    turn is inserted. Qwen3.5 also mixes full attention with non-trimmable
    linear-attention cache entries. The scorer therefore snapshots the cache
    before the final DeepSeek Assistant generation marker, verifies that the
    saved token sequence is an exact prefix of the next rendering, and evaluates
    only the remainder. A mismatch safely performs a cold draft pass.
    Cancellation terminates the resident worker and the next request starts
    cleanly. This cache is in memory only; `~/.ds4/kvcache` continues to hold
    the independent DeepSeek target checkpoints.
16. **GLM was blocked despite the cross-family scorer being model-neutral.**
    Both server and agent contained explicit DeepSeek-only guards, the shared
    eligible-byte helper searched only for DeepSeek role markers, and the
    scorer accepted only the DeepSeek envelope. Consequently enabling the flag
    on a GLM target silently left requests native. The fix adds one syntax enum
    to the shared options, has each front end set it from the already-existing
    model/tool syntax detection, dispatches only transcript-boundary parsing,
    and reuses all scoring, compression, cancellation, target-token rebuild,
    and persistent-Qwen code. GLM TTFT logs now say `GLM native target prefill`
    or `GLM compressed target prefill` rather than the hardcoded DeepSeek name.
17. **Tag-only preservation was insufficient for GLM historical tool calls.**
    GLM stores its function name and argument values between separate XML-like
    tags. Preserving only the tags would allow ranking to delete or alter the
    semantic identity of an already-executed call. The GLM structural mapper
    therefore pins each complete `&lt;tool_call&gt;...&lt;/tool_call&gt;` range while
    leaving tool-response payloads compressible. A focused span test and the
    live tool-call/replay test verify this rule.
18. **The first GLM Responses transport fixture nested a rendered DeepSeek
    envelope inside GLM user content.** The server's rendered-chat tokenizer
    recognized both families' reserved spellings; with a GLM vocabulary, the
    embedded DeepSeek User/Assistant strings became GLM role token IDs when
    tokens were rendered back for scoring. (It now maps a marker only when it
    is the vocabulary's own spelling for that token, so the other family's
    markers are text, as each model's own tokenizer reads them.) The GLM parser correctly rejected
    the resulting impossible role sequence and failed open, and GLM still
    returned the requested answer through native prefill. The transport test
    was rerun with the semantic user body extracted from the fixture and a
    preflight assertion that no role markers remained; Responses compression
    then ran and returned the exact expected result. This is another reserved-
    control-token input case, not evidence that ordinary Responses prompts are
    unsupported.
19. **Persistent draft-KV commit retained MLX allocator slack beside the GLM
    target.** The first 128k GLM matrix attempt completed Qwen scoring and
    committed the persistent prefix, but MLX still reported 21.97 GiB in its
    allocator cache as the approximately 96 GiB GLM target began prefill. The
    live draft KV arrays were intentional; the inactive allocator reserve was
    not. That attempt was stopped and excluded from timing results. The worker
    now calls `mx.clear_cache()` after the commit while retaining the live
    prefix arrays. The accepted 128k and 256k reruns both reported 0.00 GiB
    allocator cache before target prefill, returned 16/16 facts, and preserved
    resident-model and draft-KV behavior.
20. **An interrupted Pi tool turn made speculative prefill fall back to native
    GLM prefill.** Pi persisted a generated tool call without its tool result,
    then the user sent a normal message to resume the session. The replayed
    transcript contained a user turn immediately after a completed GLM
    observation. DS4's renderer permits this abandoned-continuation shape, but
    the scorer required every `&lt;/tool_response&gt;` to be followed immediately by
    `&lt;|assistant|&gt;`. It rejected the prompt, returned it
    unchanged, missed the newer live target-KV frontier, loaded a smaller
    disk checkpoint, and natively prefilled the rest. This was a parser fallback and cache rebuild, not thermal or memory
    pressure. DeepSeek had the equivalent strict check after
    `&lt;/tool_result&gt;`. Both parsers now accept either their assistant marker or
    a new user marker after a complete wrapped tool result while continuing to
    reject arbitrary trailing data and unterminated wrappers. Focused
    regressions cover the interrupted shape for both target grammars.
21. **Pi compaction summaries exposed a second valid consecutive-user
    shape.** Pi converts a `compactionSummary` context message to a normal LLM
    user message, then appends the compactor's retained tail. Both Pi's default
    compactor and extensions such as `pi-vcc` may retain a tail beginning with
    another user message. DS4's normal renderer accepts that sequence, but the
    speculative-prefill parser required every ordinary user message to be
    followed by an assistant marker. In the observed `pi-vcc` session,
    compactions retained a user entry, and the request after each one failed
    GLM speculative parsing and fell back to native target prefill.
    The parser now ends an ordinary user message at the earliest recognized
    user or assistant boundary. This matches the renderer without adding
    compactor-specific logic. Focused regressions cover compaction-summary plus
    retained-user transcripts for both GLM and DeepSeek.
22. **Literal reasoning tags in Markdown code were parsed as live protocol.**
    While implementing the native Qwen draft, GLM quoted Qwen's Jinja template,
    including `&lt;/think&gt;` inside fenced and inline code. The server treated that
    literal string as the end of reasoning, routed the remaining internal work
    into visible output, and GLM later emitted EOS while the visible answer was
    still inside an unfinished code fence (the last visible byte was a single
    quote). The failing request did not run speculative prefill:
    `draft/scorer=0.000s` and the server logged an explicit speculative skip.
    Git history confirms the unqualified delimiter search existed on `main`
    before speculative prefill; the new workload merely exercised it. The
    shared reasoning scanner now ignores delimiters inside Markdown fenced and
    inline code while continuing to ignore them inside tool argument wrappers.
    Model stop tokens are now masked while generated Markdown, reasoning, or
    tool-call protocol state remains open. The model must emit its own closing
    syntax; exhausting the output/context budget reports `finish=length`
    instead of falsely reporting a structurally incomplete response as stopped.
    Terminal generation logs include the stop reason and token ID, so an EOS
    can be distinguished from a client stop without a trace file.
    Focused server tests cover chunk-split reasoning state, final parsing,
    Responses streaming, existing literal tool arguments, and both target
    syntaxes. This fix is shared by native and speculative GLM/DeepSeek paths.
23. **Quoted tool syntax inside reasoning was recovered as an executable call.**
    After the Markdown reasoning fix, GLM discussed Qwen's literal
    `&lt;tool_call&gt;` text and did not close reasoning. The legacy recovery scan
    accepted that prose as a completed call, producing a garbage tool name and
    a downstream `invalid JSON request`. Speculative prefill was skipped on the
    failing request; this was shared server parsing. Tool recognition now uses
    one Markdown-aware classifier across parsing, streaming, decode tracking,
    and recovery. Parsed calls and truncation repair must also name a tool
    advertised by the request. Tests cover prose, inline and fenced code,
    unknown names, and valid calls for both GLM and DeepSeek.
24. **The first quoted-tool fix rejected valid inline GLM calls, and GLM
    arguments lost their JSON types.** Pi and DeepSeek Harness sessions showed
    valid calls emitted immediately after assistant prose, for example
    `I'll inspect.&lt;tool_call&gt;read...`. Requiring a line or reasoning-close
    boundary caused DS4 to stream the call markup as visible text and finish
    with `stop`. That boundary rule was the regression introduced by defect 23
    and has been removed; Markdown-code exclusion plus validation against the
    request's advertised tool names remains. The same logs exposed an older
    shared GLM defect: its tag grammar has no type bit, while DS4 converted
    every `&lt;arg_value&gt;` to a JSON string. Consequently numeric `read` offsets
    and `todo_write` arrays were rejected by both clients. DS4 now records each
    advertised property's JSON-schema type and normalizes the completed call
    before any transport emits it. Strings stay strings; validated integers,
    numbers, booleans, arrays, and objects are emitted as JSON values. Invalid
    values fail tool parsing rather than reaching a client with the wrong type.
    OpenAI Chat streaming (DeepSeek Harness) and Responses streaming (Pi) tests
    cover inline GLM calls and typed arguments; parser tests cover both target
    syntaxes and Markdown/unknown-tool rejection. This fix is independent of
    speculative prefill and applies to native and compressed requests alike.
25. **The terminal-state and delimiter-data rules were still too narrow.** A
    real Pi continuation rendered 185,303 GLM tokens after speculative prefill
    rejected a literal `&lt;|observation|&gt;` copied from DS4 source. The target then
    generated 16,610 tokens entirely inside reasoning, emitted its stop token,
    and DS4 accepted `finish=stop` without ever seeing `&lt;/think&gt;` or an
    assistant action. The earlier EOS safeguard covered only an open Markdown
    fence, so it did not enforce protocol completeness. A proposed recovery
    that synthesized `&lt;/think&gt;` was rejected because it fabricated model output
    and could conceal the underlying state error. The implemented rule is a
    generation invariant instead: model stop tokens are unavailable while
    reasoning, Markdown, or tool-call state is open. The model must close its
    own syntax; temperature/top-k/top-p/min-p sampling is otherwise preserved,
    and output/context exhaustion is reported as `length`, never a false
    `stop`. This applies to direct and MTP decode paths.
    Separately, both GLM and DeepSeek renderers now escape their reserved role
    spellings when those strings occur in system, user, assistant, reasoning,
    argument, or tool-result data. They remain literal data instead of becoming
    role tokens. The scorer also validates the required payload after legacy
    GLM assistant/observation markers, allowing existing unescaped transcripts
    to recover while rejecting genuinely malformed wrappers. Server tests cover
    both model-family renderers and the full shared server suite; scorer tests
    cover legacy role spellings inside assistant reasoning and normal malformed
    observation rejection. These are shared rendering, parsing, and terminal-
    state invariants, independent of Pi, DeepSeek Harness, or speculative mode.
26. **Persistent draft-KV commit accumulated long-context MLX workspaces.** On
    a 116,255-token GLM request, scoring completed at a reported 9.08 GiB MLX
    peak, but the scorer was killed repeatedly immediately after selection.
    macOS Jetsam reports at the failure times identified `python3.11` as the
    largest process at roughly 114--116 GiB while swap was nearly exhausted.
    The scoring prefill cleared inactive MLX allocations after every 2,048-token
    chunk; the second pass that builds the persistent committed KV cleared them
    only after the entire loop. Because each growing-KV chunk uses a different
    attention-workspace shape, inactive workspaces accumulated before that
    final clear could run. The commit loop now calls `mx.clear_cache()` after
    every evaluated chunk, retaining the active persistent KV while bounding
    temporary allocator memory. This was a scorer-memory defect, not evidence
    that the 0.8B draft weights themselves require that footprint.
27. **A quoted tool-argument tag hid the real reasoning close and discarded a
    valid DSML action.** During native-Qwen work, DeepSeek's visible reasoning
    discussed backticked `&lt;arg_key&gt;`/`&lt;arg_value&gt;` spellings, then emitted a
    real `&lt;/think&gt;` followed by a complete `bash` DSML call. Streaming correctly
    treated the backticked tags as Markdown literals and left reasoning, but
    final parsing used a second wrapper scan that treated the quoted unmatched
    `&lt;arg_key&gt;` as live protocol. It therefore classified the real reasoning
    close and DSML block as argument data, returned a reasoning-only `stop`, and
    Pi had no tool call to execute. This request skipped speculative prefill;
    the defect was in shared response parsing. Tool-literal wrapper discovery
    now uses the same Markdown-aware classification as reasoning and tool-call
    marker discovery. The regression reproduces the complete sequence—quoted
    unmatched wrapper, real reasoning close, and valid typed DSML—and verifies
    that streaming and final parsing agree and return the `bash` call.
28. **The persistent draft worker inherited the active HTTP connection and
    prevented tool turns from finishing.** The scorer was first forked while a
    speculative-prefill request was already connected. Because the server's
    listening and accepted sockets were not close-on-exec, the long-lived Qwen
    worker retained duplicate descriptors for both. DS4 could emit a complete
    Responses tool call and close its own descriptor, while the worker's copy
    kept the connection open indefinitely; Pi displayed the call but waited for
    EOF instead of executing it. Server-owned network sockets are now marked
    `FD_CLOEXEC` before any request thread can launch a helper. This fixes the
    process-boundary invariant for every spawned helper rather than special
    casing a particular tool or transcript. A regression verifies the flag on
    both listener and accepted-client socket paths.
29. **A large protected compaction request paid the full draft cost for almost
    no possible reduction.** A 430,534-byte request contained only 1,356
    selectable Qwen tokens; the rest was protected compaction context. The
    server's inexpensive envelope estimate admitted it because the overall
    request was large. Qwen then spent 66.59 seconds scoring and committing
    128,438 draft tokens before reducing the 131,756-token target by only 0.5%.
    The scorer now performs an authoritative second gate after parsing exact
    semantic and structural ranges but before loading or running Qwen. It uses
    the existing `--spec-prefill-min-bytes` value, returns the target prompt
    unchanged when parsed selectable content is smaller, and logs selectable
    bytes plus the maximum removable share. This is content-based and applies
    to every client and compactor; it does not identify compaction requests by
    name or request shape.
30. **An unterminated Markdown fence hid a real reasoning close and caused a
    65,536-token generation loop.** The failing Responses turn skipped
    speculative prefill and reused the target KV normally. In generated text,
    the model opened a fenced code example and never closed the fence, then
    emitted a raw `&lt;/think&gt;` and a complete DSML action. The shared
    Markdown-aware parser correctly refused to execute a single action that
    still appeared to be quoted code, but that also left reasoning open and
    stop-token masking active. The model repeated the action until it exhausted
    the requested output budget. Shared GLM/DeepSeek generation now has two
    bounded escape paths: two byte-identical, schema-valid, advertised tool
    actions after the raw reasoning close are treated as a proven loop and one
    action is recovered. A subsequent real-world turn exposed a second form:
    reasoning closed normally, but the tool-enabled assistant then repeated
    visible text until the same 65,536-token cap. The exact-cycle circuit
    breaker therefore covers the entire tool-enabled chat generation, not only
    reasoning: three exact occurrences of a 256-token cycle stop the request
    with an explicit repetition error. Normal parsing remains Markdown-aware,
    so a single quoted tool example is never made executable. This is a
    model-output/protocol-state defect independent of speculative prefill, Pi,
    DeepSeek Harness, or the target backend.
31. **The deployment cache limit was accidentally per-directory and grew to
    547.8 GB in aggregate.** The launcher selected a separate directory for
    each model/configuration and also raised the selected directory's limit to
    the already-stored size. Consequently, no single cache exceeded its own
    reported cap while their sum was unbounded, and the populated-cache floor
    prevented cleanup. DS4 now supports a flat shared directory with
    namespaced checkpoint filenames. The namespace isolates incompatible
    target/model/speculative states, while eviction accounts for every
    namespace under one hard directory budget. The deployed launcher migrates
    the legacy family directories by rename and applies one 10%-of-disk global
    cap. This changes only disk checkpoint naming and eviction; live target KV
    and draft-scorer KV behavior are unchanged.
32. **The resident Qwen worker rebuilt the entire logical transcript on every
    multi-turn request.** The first persistent worker made the model process persistent but
    saved Qwen KV for DS4's compressed, target-private prompt. The next client
    request contains the original logical transcript, so its token prefix could
    never match that compressed representation; logs consequently showed
    `cached=0` and `reuse=0.0%` despite `resident Qwen reused`. The original GLM5
    check accepted a 427-token template-prefix hit while 8,281 tokens were still
    recomputed and therefore did not validate conversation reuse. The scorer now
    snapshots Qwen's cache at the stable boundary during the original scoring
    pass and persists the matching original token prefix. It no longer
    re-tokenizes and prefills the compressed prompt merely to construct a cache.
    A real three-turn DeepSeek worker run established a 4,844-token stable prefix
    on turn two; turn three reused all 4,844 tokens, evaluated only 41 new tokens
    (`99.2%` reuse), and reduced draft prefill from 0.93 seconds to 0.05 seconds.
    The first single-user turn intentionally has no reusable boundary because it
    uses Qwen's semantic chat template while later multi-turn requests use the
    serialized target transcript.
33. **The target re-prefilled the compressed history on every stateless Chat
    Completions turn even after Qwen draft reuse was fixed.** The client replays
    the original logical transcript, while the target KV contains the selected,
    compressed transcript. The ordinary live-token and token-text disk keys
    therefore cannot match: production logs showed Qwen reusing 98.1% of its
    draft KV in 1.74 seconds, but DeepSeek still prefilling 35,314 target tokens
    for 90.282 seconds. The target disk cache now has a `spec-visible` key type:
    the key is the original client-visible transcript and the payload remains
    the exact compressed target tokens and KV. A hit restores that exact target
    prefix, scores an eligible original logical suffix with its visible byte
    prefix protected, and appends only the newly selected suffix. Suffixes below
    the configured speculative-prefill threshold are appended natively and the
    resulting target state is promoted under the new visible prompt key; defect
    34 records why retaining an older anchor was rejected.
    Generic token-text checkpoints are suppressed for this lineage because they
    cannot match the original transcript and previously wrote a redundant
    650-800 MiB file on every turn. After restart, real DeepSeek tool turns hit
    60,334 then 60,757 cached target tokens, prefetched only 423 then 373 target
    tokens, reused 99.1-99.3% of Qwen draft KV, and reached TTFT in 5.159 and
    4.373 seconds. Logs correctly identify both as `DeepSeek compressed target
    prefill`; no redundant token-text eviction checkpoint was written between
    turns.
34. **Retaining an old compressed anchor to batch small suffixes caused a
    severe warm-turn latency regression.** The adaptive break-even policy did
    bypass Qwen for small turns, but it deliberately refused to promote those
    native appends. Every following request therefore reloaded the same old
    `spec-visible` checkpoint and re-prefilled an ever-growing target suffix.
    In matched production windows around 177k-180k logical target tokens, seven
    turns before the policy averaged 5.22 seconds TTFT; seven turns after it
    averaged 11.92 seconds. Later cycles grew from a 356-token/2.73-second turn
    to a 5,049-token/24.10-second turn before scoring the accumulated tail.
    Disk target hits remained healthy at roughly 0.10-0.17 seconds and Qwen KV
    reuse remained 97-99%, proving that the latency came from anchor retention,
    not cache failure, memory pressure, or thermals. The moving-average model
    also understated Qwen's rapidly increasing long-context cost and compared
    unlike target-throughput samples, so adjusting its margin cannot make the
    design reliable.

    The anchor/EMA gate is removed. The normal configured minimum selectable
    bytes (32 KiB by default) now applies to warm `spec-visible` suffixes too.
    If a suffix is below that threshold, DS4 appends it natively and immediately
    stores the resulting target KV under the current visible prompt as the next
    `spec-visible` checkpoint. Thus each following turn starts at the newest
    target frontier and evaluates only its own new suffix. Qwen still handles
    cold prompts and individually large eligible suffixes. Native appends become
    protected history rather than being compressed later; this is the explicit
    latency-first tradeoff, and it avoids periodic multi-second Qwen passes plus
    replay of accumulated target text. Non-speculative requests never enter the
    `spec-visible` storage path and are unchanged.
35. **Shared cache namespacing broke exact tool replay after restart, which in
    turn hid valid newer target checkpoints.** The restart-time tool-map scan
    still recognized only legacy `<sha>.kv` filenames after the cache switched
    to `<namespace-sha>-<prompt-sha>.kv`. It therefore restored zero mappings
    from every current cache file. Historical tool calls fell back to canonical
    JSON-to-DSML rendering; even a two-newline difference changed the visible
    prompt hash, so the newest `spec-visible` entry was rejected and lookup fell
    back to a much older prefix. The common cache filename parser is now public
    and used by the replay scan for both legacy and namespaced files, with
    namespaced files restricted to the active server namespace. The regression
    fixture itself now uses the shared namespaced form. The affected real cache
    was confirmed to contain the tool-map trailer (34 mappings); the failure was
    discovery, not missing data or a corrupt KV payload.
36. **Graceful shutdown could delete the checkpoint needed for restart.** A
    failure while evaluating the suffix of a successfully loaded disk payload
    unconditionally unlinked that payload as `reason=prefill-failed`. Shutdown
    cancellation therefore deleted a healthy `spec-visible` anchor immediately
    before relaunch, forcing the next process to score and prefill the full
    prompt. Disk payload integrity is already validated during load, where truly
    corrupt files are discarded. A later suffix-sync failure now clears only
    the invalid live-slot state and preserves the independently valid disk
    checkpoint.
37. **The first Responses quality rerun used the wrong thinking control.** A
    top-level `think:false` is a Chat-style control and is ignored by the
    Responses parser; Responses uses `reasoning:{"effort":"none"}`. The first
    256-token response exhausted its budget in thinking and supplied no
    semantic result, so only its performance data was retained. The corrected
    request returned all 16 facts, and production-style tests now use target
    temperature 1 with `reasoning:{"effort":"high"}` and a 2,048-token budget.
38. **The first 64k quality control exhausted its reasoning budget.** High
    reasoning consumed all 2,048 output tokens and returned no visible answer
    with `finish=length`, so that attempt was excluded from the A/B. The
    byte-matched A/B was rerun with a 4,096-token output budget; both sides
    stopped normally and returned all 16 assignments exactly.

## Decision log

- The initial scorer retained full prompt-token attention matrices and caused
  the extreme memory use. It was replaced with generated-query-only scoring.
- Qwen3-4B-Instruct-2507 matched the cross-family paper's named draft, but L1
  proved that its dense 36-layer cache is not viable beside the 93 GiB target
  at 128k on that machine. Qwen3.5 0.8B, 2B, and 4B 4-bit candidates were then
  tested at 31k and 128k. The 0.8B model was fastest, retained every literal
  fact at both lengths, produced the exact integrated answer, and completed a
  249,279-token native-limit draft pass. It is now the default; model size is
  not being used as a proxy for quality.
- Target and draft execution batch sizes are independent. DS4's target Metal
  prefill uses its own backend default; the MLX draft defaults to 2048.
- A temporary implementation skipped multi-turn server requests to prevent
  chat-marker corruption. That was rejected because it did not satisfy the
  stated server/agent requirement. The guard was removed, and structural
  preservation became a hard requirement instead.
- Agent follow-up turns must preserve an exact cached prefix. Recompressing old
  history on every turn would invalidate KV reuse; scoring the full logical
  transcript while restricting removal to the new suffix preserves both
  contextual scoring and cache correctness.
- Exact text is not sufficient for KV reuse: exact target token IDs are the
  cache identity. Agent reconstruction therefore carries the already-evaluated
  token prefix forward verbatim and retokenizes only the compressed suffix.
  This mirrors the server's live-prefix reconstruction rule.
- External Qwen execution is cancellable. A blocking child wait without a
  front-end cancellation probe is incorrect for both a live server and an
  agent. One-shot CLI and non-interactive agent signal handling must also keep
  the scorer process group from becoming orphaned.
- Qwen process residency and draft KV reuse are required for multi-turn use.
  Releasing MLX after every request reduced steady memory but caused repeated
  model loads and context-length-growing draft prefill. The adopted worker keeps
  the model and one exact reusable prefix resident, invalidates on option/model
  or token-prefix mismatch, and releases everything at front-end shutdown.
- Persistent draft KV does not require retaining MLX's inactive allocator
  reserve. Clearing allocator slack after each committed prefix preserves the
  reusable arrays while returning headroom to the simultaneously resident
  target model.
- The agent's fixed tool-heavy system prompt is protected target context, not
  useful evidence for ranking chunks inside a long task or tool result. It is
  therefore omitted only from the agent's Qwen lookahead context. This is a
  DS4 agent quality policy, not a claim from either paper.
- The code-specific delimiter is a native option because chunk size 128 alone
  does not reproduce the paper's code setup; `// omitted` must be selectable
  too. The general default remains `[...]`.
- The demand-loaded runner uses separate `deepseek-vision-spec` and `glm-spec`
  families rather than silently changing either native vision family. This
  keeps unchanged native controls, gives speculative runs independent target
  disk-KV namespaces, and makes the active policy visible in model discovery.
- Draft context is an explicit DS4 execution policy. The default 262,144
  positions match Qwen3.5's documented native window; 393k remains a separate,
  opt-in extension experiment rather than a supported default.
- Speculative prefill must fail open when it cannot safely classify a rendered
  DeepSeek or GLM transcript. Structural uncertainty returns the exact target
  prompt for native target prefill and must not turn an otherwise valid server
  or agent request into HTTP 500. This exception is deliberately narrow: draft
  model, inference, I/O, and other runtime failures remain hard errors rather
  than being silently hidden.
- Phase 5 addendum (2026-09-14): the 2B/4B variant work did not reopen the
  draft-size decision, and the process should have cited this log's Q9/L2
  measurements (0.8B fastest AND tied-best at 16/16; 4B 15/16) the moment a
  variant was proposed, instead of re-deriving the argument. The work was a
  test of the new metadata-driven runtime, not a candidate search: feeding it
  a different-sized file with zero C changes proved the runtime reads the
  file rather than its own headers (2B: arch line, byte-exact payload
  verification, deterministic lifecycle hashes, native gate PASS).
  4B is rejected at the manifest gate with a precise reason, not a guess:
  its GDN is asymmetric (16 key heads, 32 value heads; qkv 8192 = q16+k16+
  v32 rows of 128; A_log/dt_bias per value head), while every GDN kernel and
  the runtime's `gdn_qkv = 3*heads*dim` derivation assume symmetry. Adding
  4B would require kernel surgery on the validated GDN path for a draft
  already measured slower at every length and less accurate on the target
  (Q9: 15/16). Decision unchanged: 0.8B is and remains the only production
  draft; 2B exists on disk solely as regression evidence that the runtime is
  file-driven.
- Phase 6 executed 2026-09-15: the Python/MLX launch path and its
  CLI/env surface were removed from the production binaries, ahead of the
  CUDA/ROCm kernels that the original plan made a precondition. Rationale
  for the split: the oracle's only remaining role was the parity floor, and
  the C-review gate drives `probes/sp_scorer.py` directly — keeping the
  fork/pipe worker inside the shipped binaries bought nothing the dev
  harness does not already provide, and the oracle had earned removal by
  passing every paired gate through Phase 5 plus the production acceptance
  run. Removed: worker process machinery (one-shot and persistent),
  `--spec-prefill-mlx/-native/-scorer/-python`, `DS4_SPEC_PREFILL_NATIVE/
  SCORER/PYTHON/PYTHONPATH`, the backend enum and `backend_explicit`,
  `persistent_worker`, and `stats.backend_used`. The native lifecycle is
  now the only backend; where it is not linked (CPU, CUDA until their
  draft kernels land) or its GGUF is absent, speculative prefill disables
  itself and the prompt passes through unchanged with
  `backend_unavailable` — there is no longer any loud-explicit variant of
  that path because no selector exists. Old invocations of the removed
  flags now fail at argument parsing (NO_MATCH → front-end unknown-option
  error), which is the intended loud failure for stale scripts. Evidence
  the surgery changed no behavior: full safe battery green the same day,
  C-review parity floor exact at jaccard 0.9380 / recall 0.9649 with all
  sentinels surviving on both scorers, lifecycle hash anchors byte-exact, and
  `test_spec_prefill_native` byte-identity against the direct lifecycle.
  Agent-level policy tests (cancel, backend failure, identity-skip,
  resident-handle reuse) moved from `/bin/sh` mock workers to a fake ops
  table injected through the same link-time accessor the Metal lifecycle
  uses — the test binary never linked the worker again. One real latent
  bug surfaced during the rebuild: `ds4_qwen_lifecycle.o`'s Makefile rule
  was missing `ds4_spec_prefill.h`, so the shrink of the options struct
  produced a silent cross-object ABI mismatch until the gate opened a
  garbage path; the dependency is now declared. The native
  port is closed.

## Removing the MLX scorer dependency (done 2026-09-15)

The scorer ran as a Python/MLX child process (oMLX-bundled interpreter by
default) until 2026-09-15; it now runs natively in the engine, and the MLX
worker and its flags are gone. The plan that ran the Qwen draft scorer
natively in the DS4 engine — Qwen GGUF loading, Qwen tokenization with offset mapping,
gated-delta-net execution, score capture, and the phased cutover that removes
the third-party inference engine — lives in
[QWEN_NATIVE_DRAFT.md](QWEN_NATIVE_DRAFT.md). No behavior contract changes;
that document records its own acceptance gates and risks.

## Phase 1 — 0.8B supply chain and text contract (implemented)

Phase 1 landed with no behavior change to the feature. It established the
official-HF-to-GGUF supply chain, the Qwen3.5-0.8B text contract (tokenizer,
offsets, chat-template renderers), and the parity gates. Record and decisions:

- **Official snapshot, not MLX-quantized.** The source is the official
  Qwen/Qwen3.5-0.8B HF snapshot (`gguf-tools/data/qwen35-08b`), not the
  installed MLX-community quantized checkpoint. The converter pins a manifest
  gate on the snapshot and builds two artifacts: `Qwen3.5-0.8B-BF16-ref.gguf`
  (byte-exact BF16/F32 round trip, the numerical-parity reference) and
  `Qwen3.5-0.8B-Q4_K_M.gguf` (the production draft). Both validate
  byte-for-byte (`qwen35_validate_gguf.py --verify-payload`).
- **Denormal flush before K-quant.** The official weights contain a handful of
  f32-denormal-scale (~1e-37) entries in a layer-0 GDN QKV projection; an
  unweighted Q4_K sub-block would drive `63/max_scale` to infinity. The
  converter flushes `|x| < 1e-30` to zero before K-quant. Numerically inert at
  bf16 inference scale; required for the quantizer's range assertion.
- **Tokenizer metadata is synthesized from `tokenizer.json`** and pinned as
  `tokenizer.ggml.model="qwen35"`, `tokenizer.ggml.pre="qwen35"`, 248320
  tokens (248044 base + 26 added + `[PAD]`), 247587 merges, `eos_token_id=248046`
  (`&lt;|im_end|&gt;`), and the full `tokenizer.chat_template`. The model config's
  `eos_token_id` (248044 = `&lt;|endoftext|&gt;`) is the generation stop; the
  tokenizer-level EOS is 248046. The scorer's EOS set is exactly {248046}.
- **Native tokenizer keyed on `tokenizer.ggml.pre`.** The Qwen pre-tokenizer is
  a hand-rolled port of the Split regex
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  with leftmost-first alternation and greedy quantifiers. The `\s+(?!\S)`
  alternative is the subtle one: for a multi-space run before a word it
  backtracks to leave one trailing space for the word/punctuation rule. The
  dispatch reads `tokenizer.ggml.pre` (copied to owned `vocab->pre`, since
  GGUF strings are mmap views) and falls back to the compile-time family for
  GLM/DS4.
- **Offsets are native byte offsets.** `ds4_tokens` carries optional per-token
  `[start,end)` UTF-8 byte offsets from the BPE path. Byte-level BPE maps one
  original byte to exactly one codepoint, so a token's byte footprint is its
  codepoint count. The BPE core, span tokenizer, and rendered-chat/tool paths
  thread an absolute byte base. Public surface: `ds4_tokenize_text_offsets`,
  `ds4_tokenize_rendered_chat_offsets`, `ds4_decode_text`, tokenizer-only file
  helpers, and `ds4_token_span_contiguous` (the scorer's contiguity guard).
- **Chat-template renderers, not Jinja.** `ds4_render_qwen_one_shot` and
  `ds4_render_qwen_serialized` mirror `apply_chat_template(tokenize=False,
  add_generation_prompt=True)` with no tools/images. Both feed one user
  document (optionally preceded by a system message) plus the assistant
  generation prompt. The scorer passes `enable_thinking=True` explicitly,
  matching `mlx_lm.TokenizerWrapper`'s effective default, so the generation
  suffix is the open `"&lt;think&gt;\n"` prefix. User/system content is trimmed with
  Jinja's `|trim` (Unicode-aware whitespace scan). The template identity is pinned:
  the GGUF `tokenizer.chat_template` is byte-identical to the official
  `chat_template.jinja`.
- **Parity gates green.** `make test-qwen-tokenizer` (20/20) compares token
  IDs, byte offsets, decode round-trip, and contiguity against the HF fast
  tokenizer on the official snapshot (NFC-normalizing fixtures, converting HF
  char offsets to bytes). `make test-qwen-template` (5/5) compares the C
  renderers against pinned golden fixtures and pins template identity.
- **Known limitation (deferred):** the native tokenizer does not apply the NFC
  normalizer; the harness pre-normalizes fixtures so both sides see identical
  text. Full NFC in C is a follow-up only if byte-identical mapping on non-NFC
  input is needed.

## Phase 2 — numerical gate for the native CPU scorer (implemented)

Phase 2 establishes the authoritative forward-pass equations from the HF
Qwen3.5-0.8B source, a pure-numpy Python reference, and a native C port of the
GDN forward, gated full-attention with score capture, and chunk selection.
The unquantized numerical parity gate is green on the BF16-ref checkpoint.
Record and decisions:

- **Authoritative equations recorded in [QWEN_NUMERICAL_GATE.md](QWEN_NUMERICAL_GATE.md).**
  GDN (torch_recurrent_gated_delta_rule): causal conv1d + `silu`, split into
  q/k/v + beta + a, QK-norm (l2norm), per-step recurrence
  `state = state*decay; kv_mem = state·k; delta = (v − kv_mem)*beta; state += k*delta`,
  and output `state·q` → RMSNormGated (`rms_norm` × `silu(z)`) → o_proj.
  Gated full-attention: RMSNorm(1+w) QK-norm, interleaved mrope RoPE on the
  first 64 dims, causal softmax, `attn_out * sigmoid(gate)` output gate, o_proj.
  Both add the pre-attention-norm residual before the post-norm + SwiGLU MLP
  (`silu(gate)*up` then down-proj + residual), then the final RMSNorm + tied LM
  head.
- **Python oracle `tests/qwen_numerical_ref.py`** loads the DS4-custom GGUF
  (BF16→F32 by shifting the 16-bit payload into the high half of a float32),
  runs the full 24-layer
  forward in float32 numpy, and emits `top_logits`, `gdn_states`, `layer_scores`,
  `final_hidden` under the same keys as the C port.
- **C port `tests/test_qwen_numerical.c`** mirrors the oracle exactly
  (`make tests/test_qwen_numerical`, `cc -O2 -std=c99 -lm`). Per-token residual
  buffers (`pre`/`post`) must index `t*HIDDEN`, not a shared slot; the MLP
  residual is the pre-`ffn_norm` input, not the normalized value.
- **Four real bugs caught while independently grounding the gate.** (1) The C RoPE `inv_freq` exponent was
  `i/ROT` but the HF formula is `arange(0,ROT,2)/ROT` = `2*i/ROT`; the wrong
  exponent silently rotated the wrong frequencies (cos/sin at t=11 were
  `0.934/0.356` vs the correct `−0.642/0.767`), corrupting full-attention
  layers and everything downstream. (2) The C MLP residual added the MLP output
  to the *normalized* value instead of the pre-norm input, and the `post` buffer
  was written only into slot 0 across tokens. (3) Both C and numpy initially
  decoded BF16 as FP16, making their agreement a shared-oracle false positive;
  both now use real BF16 expansion. (4) Both initially reversed the causal
  Conv1d tap order. The GGUF stores framework cross-correlation order: tap 3 is
  current, then taps 2, 1, and 0 are the three historical states. This was
  verified against the installed MLX implementation and official HF fallback.
- **Parity harness `tests/qwen_parity.py`** compares `gdn_states` (loose 5e-3,
  an internal recurrent diagnostic that amplifies float32 accumulation through
  12-token × 24-layer recurrences), and `layer_scores`, `final_hidden`, and
  `top_logits` values (strict 1e-3). Top-k index swaps at the selection boundary
  (logit differences ~1e-6) are accepted as float noise when the swapped values
  match.
- **Gate green.** `make tests/test_qwen_numerical` + both runs exit 0; the parity
  harness prints `PARITY PASS (strict 0.001, state 0.005)` with
  `max_rel=0.000968` after the independent BF16 and Conv1d corrections. The
  fixture has 12 tokens only; no large CPU inference is claimed.

### Phase 2 selection gate (implemented)

The second half of numerical gate #3 — byte-identical selected spans and final
compressed bytes for the selection/compression algorithm, independent of the
24-layer forward. The forward's per-step importance vectors are supplied as
input so this gate stays separately testable.

- **Python reference `tests/qwen_scorer_select_ref.py`** is a clean, explicit
  float32-numpy mirror of the selection block in `probes/sp_scorer.py`
  (the pinned source of truth): mean over lookahead steps → `imp`, then per
  message `np.pad(local_scores,(pad,pad))` + uniform-kernel convolution
  `mode="valid"` (avg-pool width `pool`), chunk into `chunk`-token blocks, score
  each chunk as the mean smoothed score, force chunks overlapping structural
  protocol spans (deepseek/glm tags), rank candidates by score, keep the top
  `keep` fraction, merge eligible + structural + kept ranges, and join kept
  spans with the `[...]` delimiter.
- **C port `tests/test_qwen_scorer_select.c`** (`make test-qwen-scorer-select`)
  mirrors that math: same padded convolution, chunking, ranking, and range
  merge. Reads the importance vector, prompt text, token byte offsets, a
  messages array (role/content/ranges/eligibility/draft indices), and optional
  structural spans; emits per-chunk JSON identical in shape to the reference.
- **Parity harness `tests/test_qwen_scorer_select_parity.py`** compares
  byte-for-byte compressed text, merged output spans, per-chunk
  text_start/text_end/forced, chunk scores, and the selected index list.
- **Two C bugs caught by the gate.** (1) The first smoothing pass placed raw
  scores at index 0 with only *trailing* zero padding instead of the
  reference's symmetric `(pad,pad)` front+tail padding, shifting every smoothed
  score (chunk scores differed: 0.35 vs 0.25). (2) The JSON message parser
  misread the `eligible` boolean (`atoi("true")` → 0), silently skipping
  messages and compressing nothing.
- **Gate green.** `make test-qwen-scorer-select` → `PASS (2/2)` on two
  margin-stable fixtures: a 12-token plain case (pool 3 / chunk 4 / keep 0.5)
  and a 20-token structural case with a `&lt;thinking&gt;` span forced and two-step
  lookahead (mean of two step vectors, pool 5 / chunk 4 / keep 0.4). Compressed
  text, spans, chunk scores, and selected lists are byte-identical between C and
  Python. Structural spans are always kept, exactly as the scorer requires.

### Phase 2 end-to-end gate (implemented)

The full native pipeline: run the real 24-layer forward to *produce* the
importance vector (not a synthetic one), then run selection on it — what
`probes/sp_scorer.py` actually executes end to end.

- **Shared forward `tests/qwen_forward.h`.** The 24-layer forward was extracted
  from `test_qwen_numerical.c` into a header so the numerical gate and the
  end-to-end gate share one source of truth. `qwen_forward(g, ids, T,
  want_scores, capture_nkeys)` captures the last-position softmax over keys,
  max over heads, per full-attention layer, truncated to `capture_nkeys` (the
  scorer keeps only original-prompt keys, never lookahead keys).
- **Shared selection `tests/qwen_scorer_select.h`.** The selection/compression
  algorithm was extracted from `test_qwen_scorer_select.c` into a header,
  exposing `scorer_select(imp, ...)`. Both the standalone selection gate and the
  end-to-end gate call the same code.
- **Native harness `tests/test_qwen_scorer_e2e.c`** runs the real pipeline:
  forward over the rendered draft prompt (length S) → greedy argmax of the
  last-position logits = first lookahead token → forward over prompt+lookahead
  (S+1) capturing scores over the first S prompt keys → max over layers →
  per-step imp → `scorer_select`. Emits lookahead token, imp, chunks, selected
  spans, compressed text.
- **Python oracle `tests/qwen_scorer_e2e_ref.py`** mirrors the same pipeline via
  `qwen_numerical_ref.py`'s `run_forward` + `qwen_scorer_select_ref.py`, so the
  forward, capture, and selection math are all shared with the already-green
  reference gates.
- **Parity harness `tests/test_qwen_scorer_e2e_parity.py`** generates a real
  fixture on the fly (renders the draft prompt via the parser ref + official
  snapshot tokenizer, so token ids and byte offsets are real, not synthetic),
  runs both sides, and compares the greedy lookahead token (exact), imp
  (1e-4), chunk scores (1e-4), spans, selected indices, and compressed text
  (byte-identical).
- **Refactor safety.** After extracting both headers, the numerical, selection,
  and parse gates all still pass unchanged — `make test-qwen-numerical` →
  PARITY PASS, `make test-qwen-scorer-select` → PASS (2/2), `make
  test-qwen-scorer-parse` → PASS (6/6) — proving the extraction changed no
  behavior.
- **Gate green.** `make test-qwen-scorer-e2e` → `PASS (1/1)`: 24 real draft
  tokens, real captured imp, greedy lookahead token matches exactly, and
  compressed text is byte-identical between the native C pipeline and the Python
  oracle.

## Phase 3 — native Metal production-quant quality checkpoint

These runs were recorded in this document by 2026-09-18; none names a closer
date. The first Q4_K_M quality runs used the checked-in real prompts and
compared the native scorer with the then-existing MLX 4-bit scorer. The native
path includes Qwen RMS/GDN/full-attention/score-reduction Metal kernels, reuses
the existing Q4_K matmul and FlashAttention implementation, and uses the shared
GGUF loader via a small internal model-access API. At this checkpoint it was a
quality runner rather than a server cutover: each invocation opened a fresh
native runtime, and persistent draft KV across requests came later.

The comparison converts the MLX JSON's Python character offsets to UTF-8 byte
offsets before measuring overlap. It also compares the complete ordered
tool-marker sequence against the source. The latter avoids a false failure on
the security fixture, which quotes an unmatched DSML opening marker in prose
and is therefore unbalanced before either scorer sees it.

| Fixture | Draft tokens | Selected-byte Jaccard | MLX/native recall | Compressed bytes (MLX/native) | Lookahead exact | Protocol markers preserved |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Multi-turn | 304 | 1.0000 | 1.0000 / 1.0000 | 926 / 926 | No | Yes / Yes |
| Tool-marker | 296 | 1.0000 | 1.0000 / 1.0000 | 1,061 / 1,061 | No | Yes / Yes |
| Long story | 31,191 | 0.6582 | 0.7956 / 0.7922 | 36,290 / 36,475 | Yes | Yes / Yes |
| Security review | 37,167 | 0.9822 | 0.9912 / 0.9908 | 117,557 / 117,569 | No | Yes / Yes |

The long-story selection boundary is an extreme near tie: the native selected
floor minus rejected ceiling is `1.35e-08` (MLX `1.75e-07`). Boundary movement
therefore explains the lower span overlap; it is not reported as byte parity.
All 16 name/value retrieval facts remain in both compressed story outputs. The
security fixture retains all 20 forced structural chunks and its two outputs
differ by only 12 bytes.

That evidence-preservation check is not a substitute for the downstream answer
gate. A fixed-seed (`temperature=1`, seed 4242) run of the current local
DeepSeek production GGUF against each compressed story output failed on both
sides: both responses incorrectly claimed that no `"was assigned the number"`
statements were present, and neither emitted the required `Bob=34`. A greedy
MLX-output control also entered a repetition loop. Because the identical task
failure occurs with both compressed inputs even though every assignment
sentence is present, it is not evidence of a native-vs-MLX selection regression;
it is nevertheless a failed end-to-end quality gate. The security-answer run
was not attempted after this common target failure, to avoid treating another
large inference as useful validation.

The first timing run found and fixed two scheduling defects rather than treating
its result as inherent native overhead. The GDN recurrence originally launched
only 16 threadgroups and made one scalar thread walk all 128 state columns; it
now uses one SIMD group per `(head, value-row)`, keeps four columns per lane in
registers, and uses SIMD reductions. Convolution/QK preparation likewise moved
from a 16-group serial token loop to `(token, head)` parallelism, with the
three-token carry advanced by a separate ordered kernel to avoid state races.
Intermediate prefill chunks also no longer compute a vocabulary projection
whose result is discarded. Metal primitive parity remained green and the story
output/lookahead remained unchanged. The Metal gate now also compares one-shot
GDN execution with a 2+3-token split execution, including output, convolution
carry, and recurrent state, so chunk-boundary persistence is covered directly.
These changes reduced the 31k-token run from 18.50s to 4.47s.

**Phase-3.7 split-K attention work.** A single unsplit story-fixture GPU
timeline attributes 3.600s of 5.905s to the F16 dk256 attention kernel, 1.220s
to Q4_K matrix multiplications, 0.883s to the GDN kernels, and 0.202s to all
remaining kernels. Attention is therefore the measured dominant stage. The
timeline does not by itself establish whether the kernel is latency- or
bandwidth-bound.

The split-K instantiation (`DS4_QWEN35_ATTN_NWG`) stripes key blocks across
multiple threadgroups and then combines their online-softmax partials. Three
alternating NWG=1/NWG=4 story runs reduced native prefill-plus-lookahead by
4.6-6.9%. Review then found three defects in the first implementation: it
dispatched the complete reduction NWG times for every output row, cleared a
temporary buffer whose valid rows are completely overwritten, and allocated
only 16 KiB of dynamic threadgroup memory for a kernel layout that reaches 20
KiB after its per-simdgroup K/V staging banks. Those defects are fixed. A
post-fix ordinary story run reduced native prefill-plus-lookahead from
4.619s to 4.110s (11.0%); the eight lookahead token IDs were unchanged. NWG=4
is now the default, with `DS4_QWEN35_ATTN_NWG=1` retained as the rollback.
The Metal primitive gate remains green (`max_abs 1.49e-08` for score capture);
the compressed output changes only at the documented near-tie boundary.

Two larger-tile candidates were explicitly rejected rather than shipped:
Q=16 exceeds the matrix kernel's eight-query mapping, while C=128 does not fit
its 64-key softmax lane mapping. C=64 with NSG=8 was correct but slower
(4.233s versus 4.048s prefill), so NSG=4 remains the default.

**Startup compile cost.** A standalone native quality-runner process spends
roughly four seconds initializing the runtime-compiled Metal library before a
tiny inference. That is process-startup overhead, not yet established as an
incremental speculative-prefill TTFT cost: a production DS4 target process
already initializes the shared Metal library before loading the Qwen runtime.
The integrated server must separately measure one-time Qwen pipeline creation
and steady resident requests. The standalone compile delta must not be added to
production scorer TTFT without that measurement.

The timing gate went green when same-window paired runs put the native scorer
at 0.89-1.13x of the MLX oracle's time, winning in both paired regimes. Earlier
ratios were void: they compared an oracle-cool window against a native-hot
window on a thermally bimodal machine (the M5 flipped between ~2.7s and ~4.25s
GPU regimes within seconds), so only interleaved same-window pairs are
meaningful. The lever that closed it was warp width: q4_K matmul2d NR1=128
tiles were warp-starved at execution_simdgroups<4>; 8-warp dispatch ran 1.49x
faster in isolation (28.9 -> 43.1 TF/s) with bit-identical accumulation
(max_rel=0). Resident request latency is the release criterion and is what
those pairs measured.

The MLX side of the former gap was explained. On MLX 0.31.1 the oracle's six
full-attention layers never reach a fused SDPA kernel: `use_fallback` admits
only 64/80/128 fused head dims, so D=256 prefill dispatches to a composite
graph (QK matmul, causal mask build, where, precise softmax, PV matmul). The
dispatch was proven from source, from the shipped `mlx.metallib` kernel names
(no bd256 steel kernel exists), and by a 0.0-diff numerical identity against a
hand-written composite. Stage-splitting the real chunked schedule gave PV
35%, QK 26%, mask-where 19%, softmax 19% of an estimated 2.12s composite
attention — about 96% of the 2.22s oracle prefill wall. The oracle was slow
because it is not fused, not because a 256-head-dim fused kernel is
unavailable on that hardware. Native peak process footprints were about 0.92GB
and 0.99GB versus MLX Metal peak footprints of 4.73GB and 5.31GB, so the
native cutover was not blocked on throughput or memory.

The downstream compressed story-answer blocker closed as a gate-protocol
artifact: under reasoning-on with the gate's 512-640 token budget, the target
exhausted its budget on the derivation preamble before emitting the ledger,
and every fact it did emit was correct. With reasoning disabled and a
4096-token budget, `probes/story_answer_probe.sh` returned 16/16 correct on
compressed-native at seeds 4242 and 7 and on the uncompressed control, all
clean stops with no tool calls. The C-review coverage gap closed too: the
fixture is repo-resident and deterministic
(`tests/generate_long_context_c_review_prompt.py`, seed 42, byte-identity
asserted), and `make test-qwen-c-review` scores it with both backends under
the historical C2/C3 policies against a 0.5 selected-byte jaccard floor (it
read 0.85 / 0.94) and asserts all eight diagnosis sentinels survive
compression on both paths. The target-model BUG-line diagnosis requires the
production GGUF and is skipped unless `DS4_TARGET_CMD` is set. With both
closures, every recorded Phase 3 release gate was green.

The ordinary repository build and `make test` passed with these kernels (the
existing environment-dependent GLM continued-prefill, streaming decode, MTP,
and DSpark cases reported their normal explicit skips). The dedicated Qwen
tokenizer 20/20, template 5/5, parser 6/6, numerical, selection 2/2,
end-to-end 1/1, and Metal primitive gates also passed. That established build
and non-Qwen regression coverage, not the native server lifecycle and
cancellation tests.

## Phase 5 — metadata-driven runtime and the 2B variant: 2026-09-14 (implemented, 2B validated)

The runtime no longer knows which Qwen3.5 it is running. All architecture
dimensions (layers, hidden, ffn, vocab, attention heads/kv-heads/head-dim,
rope dim/theta, GDN heads/dim/conv width, EOS id) are read from `qwen35.*`
GGUF metadata into `ds4_qwen_config` at open (see `ds4_qwen_config.h`);
derived widths are computed once in `ds4_qwen_config_derive()`. The loader
enforces the family contract (interleaved mrope, output gate, tokenizer,
kernel-baked shapes flash head_dim=256 and GDN 128/conv-4) and plausibility
(1..64 layers, vocab range) and fails the open loudly otherwise; the
Metal wrappers take head geometry as parameters. The 0.8B regression anchors
(its lifecycle hashes) were bit-identical across the refactor.

The conversion tools (qwen35_manifest / qwen35_convert / qwen35_validate_gguf)
were then generalized the same way: per-variant dims (hidden, ffn, layer
count and its attention-interval mix) are derived from the snapshot config,
`general.name` is derived from the snapshot directory (or --model-name), and
the GGUF validator's entire metadata table is snapshot-derived rather than
pinned to 0.8B literals. The fused-kernel geometry stays a hard family
contract in the manifest: head_dim=256, 8:2 GQA, GDN 16x128, conv 4,
partial-rotary 0.25, tied embeddings, shared byte-identical tokenizer.

Qwen3.5-2B (official snapshot, verified byte-identical tokenizer files to
0.8B; hidden 2048, ffn 6144, same 24-layer 6/18 mix) converted to
`gguf/Qwen3.5-2B-Q4_K_M.gguf`: manifest OK, full payload re-verification
byte-exact against the pinned conversion. Runtime gates, all green: open logged
`arch: layers=24 hidden=2048 ffn=6144 qh=8 kvh=2 hd=256 gdn_h=16 gdn_d=128
conv=4`; the quality probe ran end-to-end; lifecycle hashes were deterministic
across two runs and became the variant's baselines; `test_spec_prefill_native`
passed. The committed 0.8B artifact re-validated through the derived validator
unchanged. Production default remains 0.8B; 2B is an available, gated variant,
and target-side quality/speed comparison of the two drafts is a human-run
measurement.

**Close-out (2026-09-15).** The 4B candidate was carried through the new
one-shot pipeline (`gguf-tools/qwen35_variant_pipeline.sh`) and correctly
rejected at the manifest gate for a real architectural reason — asymmetric
GDN (16 key heads, 32 value heads), incompatible with the symmetric GDN
kernel contract — not for disk. The full reasoning, the empirical
confirmation of the per-shape warning already recorded in
QWEN_NATIVE_DRAFT.md's deferred-targets list, and the reaffirmation that
Q9/L2 had settled draft size before any of this work started are in the
Decision Log (Phase 5 addendum). No production default changed: 0.8B.

## Native port: production front-end acceptance (human-run, 2026-09-15)

`probes/agent_native_accept.sh` ran the shipped `ds4-agent` (one-shot,
`--spec-prefill --spec-prefill-native` (a flag Phase 6 removed the same day), production defaults: 0.8B Q4_K_M
draft pinned via `--spec-prefill-model`, keep 0.25, batch 2048) against
the real target with the long-context ledger fixture. All six auto-scored
criteria passed:

- `[sp-native] arch: layers=24 hidden=1024 ffn=3584 vocab=248320
  qh=8 kvh=2 hd=256 gdn_h=16 gdn_d=128 conv=4` — native draft engaged
  in-process with correct geometry; no Python worker.
- Compression event `32,397 -> 9,679` target tokens (70.1% reduction)
  with `draft 3.49s` — the native draft in the live agent matched the 37k
  paired-bench scale (~3.4s), and ~22.7k tokens never reached the target.
- Ledger answer **16/16 exact** (seeded by the fixture's own derived
  ground truth; the `Iris=81` class of failure from Q9 did not appear —
  Iris answered 64, the correct value, as the standalone follow-up).
- Target-side reuse: system prompt prefilled first (`suffix=1839`), then
  the compressed turn reused `cached=1839` and prefetched only the
  `suffix=7840` at 493.65 t/s (15.88 s) — the shipped prefix-reuse rule
  worked unchanged on the native path.
- Clean exit; process max RSS as reported by `/usr/bin/time -l` was
  255 MiB (mapped target pages are not fully attributed by that metric).

Honest scope note: the follow-up instruction rode the same stdin stream
and was answered in the same completion, so this run does not
independently exercise a *second* prefill sync; multi-turn KV reuse
remains covered by the earlier server/agent MLX-era records and the
trace-visible system-prefix reuse above. An interactive two-turn rerun
would close that last detail; it is not a native-path concern — the sync
machinery is backend-agnostic and already gated. This completes the
native-port acceptance that Phase 4 opened with the completions probe.

## Work still requiring validation or correction

- ~~Diagnose or mitigate the compressed agent story's unnecessary no-op tool
  call without disabling legitimate tools.~~ **DIAGNOSED 2026-09-15 — no
  code defect; closed as model-level stochastic behavior.** Evidence:
  (1) comparing the saved compressed prompt to the fixture shows the
  final instruction block (the 422-byte "Final task" section) is
  byte-intact at 26.0% keep with zero elision markers inside it — the
  scorer elided only story body (127 markers, all earlier); compression
  did not damage the task. (2) The harness cannot fabricate the call: an
  empty shell command is rejected with an explicit tool error, so the
  model itself supplied the no-op command deliberately. (3) The parser
  rejects tool stanzas emitted inside the thinking region (prompt rule
  plus enforced suppression), and every controlled retest is clean:
  uncompressed temp-0 control, 35%-keep repeat, reasoning-off seeds
  4242 and 7, and the 2026-09-15 native production-agent
  acceptance run (thinking on, keep 0.25, same fixture: zero tool
  rounds, 16/16). One gesture in the whole project history, in the
  thinking/tool-loop path, correct answer anyway. The 35% keep
  mitigation works but is NOT adopted: +3,094 target tokens and
  +6.15 s prefill for a ghost observed once; the "measure, don't
  assume" rule is honored by measuring and rejecting it. Optional
  hardening, unmeasured and not scheduled: one added system-prompt
  sentence favoring direct answers when the context already suffices;
  requires a human stochastic probe before adoption.
- Phase 6 follow-through (2026-09-15): builds without the Metal scorer fail
  open with no scorer at all, and `tests/test_spec_prefill_no_backend` links
  `ds4_spec_prefill.o` without the lifecycle object to assert it
  (accessor-NULL, resolve-disables, fail-open pass-through, safe shutdown).
  The CUDA and ROCm draft kernels this bullet once awaited went with those
  backends (2026-10-10).
- Broaden quality evaluation beyond the current targeted retrieval, conflict,
  synthesis, multi-hop, free-form summarization, C diagnosis, and isolated
  patch cases: real repository-scale patches and larger stochastic trial
  counts.
- Repeat 128k and 262k with non-repeated, repository-scale coding and tool-use
  workloads. L2/L3 establish performance and retrieval behavior, not broad
  semantic equivalence on every long-context task.
- Treat 393k as a separate extension experiment. It must use a model/config
  with verified support beyond 262,144 or explicitly report the quality risk.
- Evaluate quantized draft KV caches only if they improve the adopted 0.8B
  path without changing selected spans or downstream answers.
This section must be updated as those checks finish; unvalidated behavior must
not be described as complete.

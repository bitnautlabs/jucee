# Serving Models

[README](../README.md) | [Client setup](CLIENTS.md)

## Start locally

```sh
./ds4-server --ctx 32768
```

The default address is `http://127.0.0.1:8000`. Use `--host 0.0.0.0` to listen
on other interfaces. Restrict access to trusted clients; for an Internet-facing
deployment, put authentication and TLS in front of the server.

`--cors` enables browser cross-origin headers. It does not change the listening
address or provide access control.

The selected build chooses the backend. Pass `-m FILE` for an explicit model.
Use `--chdir /path/to/ds4` when starting outside the project directory so
relative runtime files such as Metal kernels can be found.

## APIs

| Endpoint | Use |
| --- | --- |
| `GET /v1/models` | Loaded model information |
| `POST /v1/chat/completions` | OpenAI-style chat |
| `POST /v1/responses` | Responses-style requests and continuations |
| `POST /v1/completions` | Text completions |
| `POST /v1/messages` | Anthropic-style messages |

The Flash and PRO names accepted by the model endpoints are compatibility
aliases, not separate loaded models. The GGUF passed at startup selects the model.

GLM models are advertised separately: `glm-5.2` / `GLM 5.2`, `glm-5.3` /
`GLM 5.3` (full), and `glm-5.3-flash` / `GLM 5.3 Flash`. Each also advertises
`-chat` and `-reasoner` variants. Full 5.3 shares the `glm-dsa` inference shape
with 5.2, so its display version is identified from the GGUF `general.name`
prefix (`GLM-5.3` or `GLM 5.3`, case-insensitive), not from architecture alone.
Missing or unrecognized names retain the existing 5.2 identity; Flash retains
its own shape-based identity. This distinction changes labels, not computation,
cache formats or model-loading validation. Existing 5.2 aliases remain accepted.

Model-free regression checks: `ds4_server_test` verifies IDs and thinking
aliases; `tests/test_session_state` verifies real metadata decoding and engine
display names for full 5.3, 5.2, and Flash, without changing inference variants.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Explain Redis streams."}],"stream":true}'
```

Chat, Responses, and Anthropic support tools and SSE streaming. Reasoning is
returned separately from visible text in each API's native form. Standard
sampling and output-budget fields are supported; explicit request parameters
take precedence over defaults.

The default sampling settings are temperature 1, top-p 1, and min-p 0.05.
For DeepSeek, thinking is on by default. `reasoning_effort=max` selects Think
Max only with sufficient context; otherwise it falls back to normal thinking.
`xhigh` maps to normal thinking, not Think Max. Use `think:false`, a disabled
thinking object, or a non-thinking model alias for direct answers.

A chat completion can score a given continuation instead of generating one:
`score_continuation` (a string) and `top_logprobs` (0 to 20). The server
syncs the prompt as for any request, then feeds the continuation's tokens
one at a time, reading each token's log probability under the model before
it is fed (no drafter, no sampling; on a tensor world the leader's eval
drives the workers). The answer is a `chat.completion` whose message is the
continuation, with OpenAI's `logprobs.content` (`token`, `logprob`, and
`top_logprobs` when asked) and a `score` block (`tokens`, `nll`,
`mean_nll`); the log line `score ctx=… continuation=N tokens nll=… mean=…`
reports it. Streaming is refused for a scored request. This is the
official-continuation quality metric (`gguf-tools/quality-testing`) through
the server; send `thinking:false` to score a non-thinking fixture.
For a Muse Spark score, `score_prompt_date` pins the system prompt's date for
that request only. The dated score reports `score.prompt_date` from the prompt
renderer. The official collection uses `2026-10-19`; ordinary chat keeps its
usual date.

The continuation's last token is read but never fed. The first pair scoring
run (V4 on the pair, 2026-10-12) ran the evals the sampler's way, with the
reduced vocabulary merge and a fetch of the slices each token, and fed the
last token too: the second request failed with `tp: worker sync logits slice
missing`, and the world went down. With the head kept whole for the evals and
the last token read but not fed, the pair scored all 100 cases.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Explain B-tree insertion."}],"thinking":false,"score_continuation":"A B-tree keeps its keys sorted","top_logprobs":5}'
```

A generating request can ask for `logits_digest: true`: the server folds the
bits of the whole logits row it samples each token from into one FNV digest
and logs `<response id> logits digest D over N sampled steps in slot S` when
decoding ends. Two runs of a seeded request whose digests agree read the same
logits at every sampled step, which equal texts alone do not show (a logit an
ulp away rarely changes a sampled token). The digest compares a request with
itself in the same grouping: the same build against another, or a wide batch
cut into chunks against the native step of the same rows. A batched row is
held to its text alone, not its bits: grouping changes the order of floating
point reductions, so its digest can differ from the same request decoded
alone. With `DS4_SERVER_BATCH_LOG` set, each decode batch's line names the
slots it stepped together and how (`decode batch count=N slots=a,b,...
rows=R drafted=D tokens=T`: R slots stepped as rows of one batch, D drafted
in turn, T tokens kept by the step), so a request's grouping is read beside
its digest.
`DS4_SERVER_BATCH_LOG=2` writes it even while a status reader is attached,
which a launch through the app always has.

## Multiple sessions

```sh
./ds4-server --ctx 4096 --batched-session 4
```

Without `--batched-session`, there is one resident session. With it, the server
preallocates independent KV states and queues requests when all slots are busy.
Choose context and slot count together: a context that fits once may not fit
four times. Idle slots can be cached before reuse; active requests are not evicted.

Sixteen resident slots let sixteen requests hold independent state. They do not
imply that a family decodes sixteen rows together. For plain decode,
`DS4_METAL_SESSION_BATCH_GROUPS=1` lets an eligible eight-row family use two
native groups for nine through sixteen ready requests. It does not raise the
memory limit, force the scheduler to stop drafting, or make a pipeline use rows.
Compare slot counts at the **same number of concurrent requests**, using total
completed output tokens divided by client wall time, not the sum of request rates.

`--batch-plain-from N` steps every row of a batch of N or more plain, dropping
the drafts those rows hold: a wide batch's kept drafts a row fall while the
verify cost stays, and this makes that trade the caller's. Zero, the default,
drafts every row as before.

One resident session belongs to whoever spoke last: a second conversation that
takes turns with the first finds another's state live, and a family that cannot
rewind to the two conversations' shared prefix prefills its whole history again
on every request. The app therefore starts the server with two sessions
unless the machine names another count (`supervisor/README.md`).

A streaming request that has waited five seconds for a session is told so
rather than left on a silent connection: the server sends the SSE headers and
then a `: waiting for a session` comment every five seconds until a session
takes the request, after which the stream goes on as any other; an error from
that point is an SSE error event, the status line having gone. A request that
does not stream has no way to be told before its one response, so the log
carries it for both kinds: `a request is waiting for a session: all N are busy`
once the wait passes five seconds, and how long it waited when a session takes
it (`a request waited N s for a session to be free`).

DeepSeek V4, DeepSeek V4.1, GLM-5.3 Flash, Qwen3.8 Flash Next, Muse Spark and HY4-Flash share one prefill workspace
between the slots instead of each keeping its own, so an extra slot costs its
caches and the buffers that carry its own state from one call to the next. The
first session allocates the workspace and hands it to the engine, every later
one borrows it, and the engine frees it at close. Nothing is kept in it from
one call to the next, and the server's inference lock with its `model_busy`
turn keeps a batch step off it while another slot's prefill quantum runs.
Within one call several sessions' work can be encoded before one commit (a
batch step that takes the sessions a row at a time), and the GPU runs it in
the order it was encoded, filling each shared buffer before it reads it. The
host reaches a shared buffer only inside one session's own call, which
completes before the next session's work is encoded (a pipeline stage's or
Co-Prefill's hidden rows written in and read out, a profile's router rows),
never while another session's work is encoded: a buffer the host writes or
reads in a step that encodes several sessions stays with its session. For
GLM-5.3 Flash the workspace is every prefill-sized buffer the GPU fills: the
batch activations, the indexed prefill's scores and selections, the mHC rows
and the KDA projections, and the MTP drafter's prime rows. The prefill tokens
(the host writes a session's tokens there, decode's one too), the KDA
recurrent and convolution state, the caches and pooled indexer keys, the
one-row decode buffers, the logits, the drafter's own buffers (the draft
layer's cache, the copies of the recurrent state a speculation keeps, the
prime's tokens and last hidden row) and a tensor world's exchange rows stay
with the session. A session
that needs a larger workspace than the shared one keeps its own and the log
says which buffer it needed, unless no session holds the shared one, which is
then made again at the new size; a GLM engine whose layers sit on more than
one tier keeps one per session, since each session mirrors its batch buffers
on every tier. For Muse Spark the workspace is every row buffer its prefill
chunk and its session batch fill (the tokens, the residual and attention
rows, the router, the experts' rows and lists); the KV caches, the window
mask (each row of a session batch builds its own on its own tape), the head's
norm row and the logits stay with the session, and a session whose chunk is
longer than the shared one's keeps its own. For DeepSeek V4.1 the workspace
is its prefill chunk's row buffers (the batch activations its prefill and its
session batch fill, a row per session in an N-row step), the carry rows a long
prompt's encoder layers leave for its decoder layers, and the Engram rows read
ahead for a prompt's pieces with their index (the thread that reads them is
joined before the prompt's call returns); the matmul's half-activation buffer,
one per process already, is counted once with it. The raw window and
compressed caches, the indexer keys, the compressor's previous rows, the
one-row buffers (an N-row step runs each session's attention on its own), the
prefill's raw rows and packed indexer rows, the Engram tables and hash
history, the prefill tokens, the logits and the DSpark drafter's state stay
with the session; a session whose chunk or carry is longer than the shared
one's keeps its own. At ctx 32,768 the engine plans a further V4.1 session at
0.20 GiB beside the first's 7.56 GiB workspace, where it planned 7.75. GLM-5.3
Flash's, Qwen3.8's, Muse Spark's, HY4-Flash's and DeepSeek V4.1's tensor worker ranks share
theirs as the leader does; a pipeline stage keeps one per session. The memory line counts a further session as
its caches and own buffers beside the first's workspace, with a GLM tensor
world's exchange rows and the drafter's own buffers on every session, and
the startup line reports both figures.

| Backend/model | Decode execution |
| --- | --- |
| Metal, resident Flash | Native decoding of up to 8 sessions a step, more as steps of eight, each row on its one-row kernels' code (ordered fallback with a support model loaded, a session on placement, SSD streaming, quality or steering, a weight type the rows do not cover, or `DS4_METAL_V4_BATCH_ROWS=0`) |
| Metal, resident V4.1 Flash | Native plain decoding of up to 16 sessions in one step on one machine (and 3–8 on RDMA TP, with `DS4_METAL_SESSION_BATCH_GROUPS=1` splitting 9–16 TP requests into two groups). |
| Metal RDMA TP, V4.1 Flash | Native decoding for 3-8 sessions; ordered fallback for two |
| Metal SSD streaming, V4.1 Flash | Ordered fallback |
| Metal, GLM 5.2 | Ordered fallback |
| Metal, GLM 5.3 | Eligible plain steps can batch sixteen rows. Beyond 2,051 visible tokens a single rank needs the compact cache and indexed rows; tensor ranks fall back to turns. By default MTP and DFlash draft in turn, not as sixteen native drafts. |
| Metal, Qwen3.8 Flash Next | Eligible batches admit up to sixteen sessions in one plain batch or up to thirty-two packed target/verify rows by default (`DS4_QWEN4_BATCH_WIDE16=0` limits to eight plain or four speculative). Recurrent state, caches and PLE history stay per session. |
| Metal, HY4-Flash | Native plain decoding of up to sixteen sessions in one step, on one machine or a tensor world; a pipeline stage uses ordered decode. |
| Metal, Muse Spark | Native plain decoding of up to sixteen sessions in one step on one machine with resident experts. Each session keeps its own attention cache, including image rows placed during prefill when a vision encoder is set (the app's Downloads offer none for Muse in v0.1.0). Tensor, pipeline, SSD streaming, unsupported dense weights (not Q8_0 or Q6_K), or `DS4_METAL_MUSE_BATCH_ROWS=0` use ordered decode. |

Fallback executes the rows separately. It provides concurrency and scheduling
fairness, not the aggregate speedup of native batching. Native grouping may
change floating-point reduction order slightly. V4.1 sessions containing images
use the ordered fallback.

With `DS4_METAL_SESSION_BATCH_LOG` set, the leader reports each completed
native step once. `groups`, `firstGroupRows` and `secondGroupRows` distinguish
one sixteen-session submission from two eight-session submissions in a `sessionBatch` event.
The human log uses `groups`, `first_group_rows` and `second_group_rows` and
names the native path (`native_muse_rows=1` for Muse Spark). A step that takes
turns says why (`session batch takes turns: ...`). Muse Spark's session rows
keep every row's bits: each batched row runs its one-row kernels' code.

A prompt that arrives while others generate syncs whole as well: it is the sync
the request makes alone, so the session's state is the one it has alone, and
every generating session waits for it, with one decode step between two
waiting prompts. `--mixed-prefill-quantum N` feeds it N tokens at a time
instead (1,024 at least for GLM-5.3), a decode step between slices. The
generating sessions then pause one slice at a time, at two costs. A slice is
not a pass a request alone makes: each family picks its kernels, its chunks and
its sweep from a pass's row count, so a sliced prompt's state is not held to
the lone request's. And a pass costs most of what it costs at any size: with
eight 1.3K-token requests at once on the Studio (2026-11-13, 512 tokens each),
the 128-token slices that were the default gave V4.1 80.5 t/s in all against
107.6 whole, and Qwen3.8 146.6 against 169.9, the decode step unchanged.

A prompt that arrives while nothing is generating syncs whole, as it does
without batched sessions: each family's own prefill sizes its chunks and
sweeps. The quanta this replaced, the family's prefill chunk, cost the lone
prompt in every family whose prefill sweeps past its chunk (2026-10-25, the
Studio, batched against not, 8K / 32K): V4.1 ~1,100 against 1,755 t/s at 32K
(2,048-row quanta), GLM-5.3 Flash 1,490 / 1,805 against 1,840 / 2,060
(4,096), Qwen3.8 2,368 / 3,719 against 3,631 / 4,160 (8,192); DeepSeek V4,
whose own chunk is the 4,096, the same either way. A request that arrives
meanwhile waits for that sync, as it would without batched sessions.

On Metal every family with a drafter drafts in batched mode: Qwen3.8's `--mtp` batches speculative decoding for its requests, and every other family drafts a greedy request's steps, one session at a time (the startup line says so). A sampled request drafts while it is the only request decoding, through the cycle one session runs (`ds4_session_eval_speculative`), and steps as a row of the batch beside any other request. `DS4_SERVER_BATCH_SPEC=0` keeps batched mode plain for every
family but Qwen3.8, whose `--mtp-exact-sampling` mode drafts a nonzero-temperature
request the same way: alone it drafts, beside others it takes ordinary batches.

`DS4_METAL_SESSION_BATCH_VERIFY=1` tries grouped verification before the
joined-plain decision when 9–16 greedy speculative requests are ready. V4.1
DSpark packs target rows into groups of at most eight. GLM-5.3 Flash's
compact-cache MTP chain batches the sessions still verifying at the same
depth; its draft proposals remain separate. A greedy request with stop
tokens masked verifies up to, but does not commit, an excluded token;
the next ordinary selection uses that request's mask. Token budgets stay
per request. This local experiment does not widen DFlash or sampled
verification, change the slot limit, or reserve memory for slots that do
not fit. An ineligible batch uses the existing
chooser; an error after work starts fails the step rather than replaying it.

Drafting a session at a time is one request's rate shared out: two greedy
requests in turn decode about what one does alone. Joining lets the decode
worker step the greedy requests of a step as rows of the family's native
batch instead, beside the sampled ones, whenever that batch takes every
pending row. It chooses per step and per width from what it has measured on
this launch: the tokens kept and the time taken by joined steps and by
drafted turns at that count of requests, each a running mean. It tries the
rows for eight steps and the turns once when a width is new, then keeps the
faster and returns to the other for one step in 512 (the rows winning) or two
in 32 (the turns winning). One request alone always drafts. A step whose rows
the native batch refuses runs as it did before, and that width is not tried
again for 64 steps. A request's log line `batched steps=N` counts its steps
that ran as rows; `drafts steps=` counts only the ones that drafted. A family
joins by default, from the count of requests where it measured faster, once
its batched rows are shown equal to the same request alone and faster than
its turns. Eight greedy requests with the drafter loaded, the Studio alone,
2026-11-13, in t/s in all, joined against not: DeepSeek V4.1 110.7-111.1
against 53.3-53.8 (two requests 70.6-74.5 against 50.1-55.2): from two;
GLM-5.3 Flash 99.5-101.9 against 59.0-61.6 (two 68.9-70.5 against
52.6-56.3): from two; Qwen3.8, whose turns are its own batched MTP (four
sessions at most, so five or more take turns), 180.1-181.1 against
92.6-94.9, five to seven requests 148.3-183.2 against 88.6-96.9 (2026-11-14),
but two requests 98.5-103.0 against 107.0-118.8 and four the same either
way: from five. V4 and Muse Spark do
not join unless asked. `DS4_SERVER_BATCH_JOIN=1` joins any family from two,
`DS4_SERVER_BATCH_JOIN=0` none.

The joined step is the plain batch step, asked inside the same bracket
(`ds4_sessions_eval_batch_rows`), so it reaches whatever that step reaches in
each mode. One machine, and a machine whose prompt a Co-Prefill helper
started, join where the family has a native batch. A tensor world whose
leader decodes alone joins as one machine does, the sessions parked on the
leader for the step; decoding by rank it joins only where the family's
native batch runs across the ranks (Qwen3.8's does; V4.1's refuses a tensor
world while its drafter is loaded). A pipeline's sessions are refused by
every family's batch, sampled and greedy alike, and take turns.

Each batched session is admitted at a measured size before it is made
(`ds4_session_room`), on the server and on each tensor worker: the second at
what the first took, or, where the sessions share a prefill workspace, at the
engine's own count of a further session (the first holds what the others
share), and every later one at what the second took, or at that count where
it is larger, since a drafter allocates its buffers when the session first
prefills, after the second was measured. Admission counted from the plan falls
short for V4: 6.43 GiB a session measured against its plan's 4.36
(2026-10-27).

## Images

Start with the matching language GGUF and `--vision FILE`; see
[model-specific instructions](MODELS.md#vision).

OpenAI chat and Responses accept inline PNG/JPEG data URIs. Anthropic accepts
base64 image sources. Remote URLs and server-side file paths are rejected.
Image blocks preserve their order in the request. The limit is 256 images and
a 64 MiB HTTP body.

An image appended to a conversation reuses the cached prefix; the same marker
over different pixels does not. Visible-transcript replay survives the
request-local nonces in image markers. The probe that decides a slot's reuse
compares the image fingerprints as a prefix, and the visible tiers compare in
the visible prompt key's space (`visible_prompt_key`).

A cache record holds an image conversation as it holds a text one. The text a
record is keyed by carries, in place of each image, a tag made from that
image's fingerprint and as long as a request's marker
(`ds4_kvstore_vision_tag`), so the same words over other pixels, or the same
pixels in another order, are another key. The session payload carries each
image's position, length and fingerprint ahead of the family's state, and a
restore is used only when they are the request's images and the suffix can
extend the restored state (`build_live_prompt_suffix`). An incompatible
request leaves the RAM or disk record available for another turn. No record
ends inside an image: a store that would is moved to before it
(`kv_cache_vision_store_len`), and an invalid recorded image range is rejected.

KVC v1 extension bit 5 (`DS4_KVSTORE_EXT_VISION_TOKEN_TEXT`) identifies keys
rendered directly from the checkpoint's tokens and image spans. Before it
can rebase the request's image positions, the loader checks the fingerprint
bytes at the token-rendered tag positions without allocating decoded token
strings. Legacy keys and visible-transcript overrides do not attest those
positions; they still check the request's full image identities before reuse.

## Keeping the next turn warm

The resume frontier (`server_multimodal_resume_frontier`, `server_session_sync`)
requires an exact token prefix of the session being resumed. The same assistant
text can have a different token spelling when sampled and when rendered into
the next prompt. If the live transcript is an exact byte prefix of the request,
the server keeps the live IDs and tokenizes only the new suffix. For images,
this compares the text between markers, the marker positions, and the ordered
image fingerprints and lengths. New images are rebased to the suffix's token
positions. DeepSeek V4 image blocks can move only by a multiple of four rows,
because their padding depends on their starting position. Changed history,
changed image identity, incompatible padding, or a replay that reaches the
context limit falls back to normal checkpoint lookup and prefill.

Tool checkpoint canonicalization is separate: it replaces sampled tokens
with the renderer's spelling of the tool turn. A multimodal rewrite preserves
image embeddings anchored before the common prefix and uses multimodal sync
for any rebuild.
When a rebuild adopts a speculative checkpoint, the completed canonical turn
owns its actual restored-and-extended frontier. Tool IDs are published only
after that frontier is finalized. An interrupted rebuild never trims the
restored prefix using the superseded sampled reply's length or binds it to
the unfinished turn. The tool-result suffix supplies the assistant turn end
where the model's format uses one; GLM instead starts the observation directly.

A rewrite behind the live end rebuilds or loads a disk checkpoint
(`ds4_session_rewrite_requires_rebuild`). Replacing a small live suffix in
place looked tempting, because the raw SWA ring may still hold the rows, but
the compressed KV counters and the compressor and indexer frontiers are
already past the shared prefix; until those frontiers can be restored
exactly, the suffix is not rewritten in place.

With the speculative prefill on, a cached prefix may be an uncompressed
transcript (a plain token-prefix resume) or a compressed one (the
visible-prefix resume of a live, RAM, or disk checkpoint). Both reuse the
resumed KV, so the protected prefix is the prefix's own rendered bytes and the
compressor rebuilds only the tail. The share is measured in the original
prompt's bytes while the resumed KV holds the compressed transcript, so a
share compared against the compressed rendering could never agree once
compression had shrunk anything.

The provisional replay may be longer than the context because the eligible
suffix can compress to fit. For a restored image checkpoint, the server owns
the restored session while it releases the cache and inference locks to
score. Once it reacquires both locks, it checks for cancellation before
installing the accepted trailer and recording a hit. Cancellation restores
the original image positions and stops lookup before trying a shorter
checkpoint. The server accepts replay only if the final prompt fits.
A concurrent replacement of the stored record does not undo an accepted
restore or receive its hit.
If the replay still reaches the context limit, the server restores the
original image positions and can try a shorter checkpoint. If no restored
candidate fits, the original prompt follows the same prefill and compression
rules as a cold request.

A successful restore replaces the slot's physical checkpoint and detaches the
old transcript, image and protocol bindings before the request can return.
The restored rows and stored tool mappings survive even if the new turn is
cancelled. Lookup checks for cancellation before reading each candidate
payload, leaving the old bindings intact when no payload was loaded.

## Disk KV cache

Disk caching saves useful prefixes across slot reuse and server restarts:

```sh
./ds4-server --ctx 100000 \
  --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192
```

`--kv-disk-space-mb` is a hard budget for the entire directory. Multiple
models/configurations can share that directory by setting a distinct
`--kv-cache-namespace`; DS4 stores flat
`<namespace-sha>-<prompt-sha>.kv` files and evicts globally across all
namespaces. The namespace must change when model weights or hidden-KV prompt
semantics change (for example, native versus speculative-prefill operation).
Without an explicit namespace, `ds4-server` derives one from its model,
vision, backend, and speculative-prefill configuration, plus the
pre-tokenizer split for the families that use the exact joyai splitter
(DeepSeek V4/V4.1 by default, and HY4), so checkpoints written under another
split are not resumed with different token ids.

HY4-Flash checkpoints keep their existing disk namespaces and distinguish
FP16 and FP32 KV formats by the payload tag. A checkpoint with an incompatible
tag cannot be restored.

Clients can resend complete conversation histories. The server first tries
the live token prefix, then compatible rendered-text prefixes from disk, and
prefills the new suffix. With multiple slots, each slot has its own live state;
disk is the additional persistence layer, not the only way to retain sessions.
On a live-prefix mismatch, DS4 checks disk for a prefix of the incoming prompt
before persisting the incompatible live state, so a large outgoing checkpoint
cannot evict the only checkpoint capable of resuming the new request. If that
lookup misses, DS4 persists the live state and retries the lookup to support
canonical visible-history keys.

A tensor world restores a checkpoint on every rank: the leader sends the
payload to each worker on the control channel, and each rank loads it as one
machine would, taking its own part of what is split by rank (GLM-5.3's KDA
heads, Muse Spark's KV heads under its attention cut, which a rank with the
full-head cache loads whole). A store pulls each worker's part first, so the record is the one
machine's payload and restores on a machine alone as well. A restore that
fails rebuilds the saved token prefix on every rank instead, and
`DS4_TP_CHECKPOINT_RESTORE=0` keeps that rebuild. Pipeline loading
redistributes the saved layer state over its route. A Qwen3.8 stage's part
also carries the n-gram history and the positions every stage keeps beside
its layers; the coordinator writes the parts into the single machine's
checkpoint, so one stored on a pipeline restores alone and the other way
round.

Defaults are intended to avoid saving fragile token boundaries. For unusual
workloads, the controls are `--kv-cache-min-tokens`,
`--kv-cache-cold-max-tokens`, `--kv-cache-continued-interval-tokens`,
`--kv-cache-boundary-trim-tokens`, and `--kv-cache-boundary-align-tokens`.
Check `./ds4-server --help` for their defaults.

Checkpoint cadence follows the continued interval by growth, not by turn: a
visible-transcript store goes through only when the live prefix has grown a
full interval since the last store, so a deep session pays its serialization
once per interval, not once per turn, and a turn that grew less than the
interval pays nothing at all. A fresh session with no store yet pays its
first checkpoint as soon as its prefix is an interval deep.

A continued interval of 0 is the session-end policy, not "off": the engine
stores a session's prompt when it is evicted and at shutdown whatever the
interval, and 0 stops only the checkpoints a growing prompt takes on the way
(`--kv-cache-continued-interval-tokens`, the console's
`kvCacheContinuedIntervalTokens`; its tip had said 0 turns checkpoints off,
2026-10-26).

A continued record inside a prefill is made where a prefill report lands on
the interval's grid with the session's checkpoint marked. DeepSeek V4.1 alone
and Muse Spark mark their checkpoint only at the end of a sync (V4.1 runs a
long prompt in passes of up to 32,768 rows and reports only their ends), so
there the server asks the engine for the last pass end short of the prompt's
end (`ds4_session_prefill_frontier`), stops the sync there as it stops at a
cold checkpoint, stores the prefix as `reason=continued` and finishes the
prompt: the same passes, plus the output head at the stop. It does so once the
frontier is a full interval past what the request reused and past the slot's
last record, and not for a prompt that takes a cold checkpoint. A 37,248-token
V4.1 prompt stores at 32,768, where it kept no record before and a
conversation's next turn after a side request prefilled all 37,368 tokens
again (2026-10-31).

A cold prompt's prefix is stored at the length the boundary rules give it
(the prompt less `--kv-cache-boundary-trim-tokens`, rounded down to the
alignment), cut to a length the family can hold as a checkpoint: the server
asks the engine (`ds4_session_cold_store_len`) for a length at or under the
store length, and stores there, then finishes the rest of the prompt as a
second sync. DeepSeek V4.1 answers only on a tensor world with its by-rank
prefill on (`DS4_V41_TP_ROWS`): the largest 2,048-aligned length that ends one
of its passes owing no decoder suffix, whose passes and the remainder's passes
both run by rank. A 12,305-token prompt cut at the prefill chunk (8,192) left
4,113 rows, under the 5.3K the tail rank needs on the pair, so the remainder
ran by heads and then in one-row steps; at 6,144 a 6,144-row prefix and a
6,161-row remainder both run by rank (2026-11-08). Elsewhere it answers 0, and
so does every family without the hook: the store point is then the store
length rounded down to the prefill chunk, as one machine keeps it.

A finished prefill stores its own prompt end, at exactly the row the session
holds, once that end is at least a minimum record (512 tokens by default) past
the slot's last record and the prompt's last token is one a suffix cannot
retokenize across: a role or think marker, or a stop token. DeepSeek V4, V4.1
and GLM-5.3 end their chat prompts on such a marker and store there; Qwen and
Muse Spark end on plain text and do not. The continued interval defaults to
the boundary alignment (2,048) instead of 10,000, so frontier and grid stores
land at pass ends and grid points a long append already reaches, and a
divergence before the prompt end loses one interval rather than a run of them.
On 2026-11-08 a 35,522-token prompt whose answer diverged kept no record that
was a prefix of it and re-prefilled every row in 23.1 s, with the turn behind
it waiting 24 s; the prompt-end record leaves only the 1,077 tokens past it.
A prompt 3 tokens shorter than the one before it restored 13,184 rows back,
because the last pass end was under one 10,240 interval past that record; at
2,048 that pass end is stored. A live miss with `reason=token-mismatch` names
the tokens on each side of the divergence (`live_near=`, `prompt_near=`,
escaped and bounded), so the next miss says what the client rendered
differently.

A store that cannot fit is refused before it is built. A rejected store
measures how large the session's serialized payload has become; once that
measured bound already overflows the cache budget, every later store of a
longer prefix would serialize the whole session only to be rejected, so those
stores are skipped up front and the budget is left for entries that fit.
The bound is recorded whatever the budget decides, and a bound of zero is
unknown, not small: without a measurement nothing is proven and the store
proceeds, paying for its own measurement
(`ds4_kvstore_payload_bound_wastes_serialization`). A save is told the
largest payload its record can carry and still fit the budget, so a payload
the budget will refuse is refused before it is written. A budget of zero is
no limit; a record whose text alone is over the budget may carry one byte,
which every payload is over.

Quantization variants may share compatible prefixes. Add
`--kv-cache-reject-different-quant` for same-quant reuse only.
Cache files contain prompt text and model state: treat the directory as
private. It is disposable; stop the server before clearing it.

## Tool history and debugging

For DeepSeek, the server preserves sampled DSML tool blocks and assigns
unguessable tool IDs. Replaying those IDs avoids retokenizing a differently
formatted JSON history. The bounded replay map can be stored in cache files.
When exact replay is unavailable, canonical rendering may require rebuilding
part of the prefix.

`--tool-memory-max-ids` bounds this map.
`--disable-exact-dsml-tool-replay` disables it for diagnostic comparisons.
Use `--trace /tmp/ds4-trace.txt` to record prompt rendering, cache decisions,
generated text, and tool-parser events. Traces can contain sensitive content.

An Anthropic history replayed with its message objects' keys in another order
(`{"content": ..., "role": ...}`, as Crush sends it, GitHub #127) still
records the earlier assistant `tool_use` ids. Without them, old `tool_result`
blocks read as live-only continuations and are rejected once the live
frontier has moved on to newer tool calls.

An assistant turn replayed with reasoning that is only whitespace renders as
a turn with no reasoning, whichever API carried it (`reasoning_content`, an
Anthropic `thinking` block, a Responses `reasoning` item). Some clients send
`" "` for a turn that produced no reasoning because a hosted API refuses an
empty string; rendered as sent, that space is a token the model never
sampled, and prefix reuse misses at it and re-prefills every turn after it.

The Anthropic streaming tool parser mirrors the OpenAI tool-delta parser but
keeps Anthropic's content-block lifecycle in its own code. A shared callback
would save lines and hide the different block and stop semantics, which are
what is read when a client reports a streaming regression.

## When a tool block is not a tool call

Models quote their own grammar, and a quoted block must stay a normal assistant
message. Three rules decide it, in order:

1. A block inside a Markdown code span or fenced block is never structural. The
   scanner skips code regions, so documentation and examples round-trip as
   content. The final parser and the streaming reasoning state agree on it: a
   backticked, unmatched argument opener once read as live protocol to the
   final parser while the stream treated it as Markdown, and it hid the real
   reasoning close and discarded the complete DSML action after it.
2. A parsed call whose name cannot be a real tool name - empty, or built only
   from punctuation such as an ellipsis placeholder - is treated as prose about
   the protocol. It returns verbatim as assistant content with no error and no
   recovery turn, because the text already streamed to the client was correct.
   This is the common shape of a truncated or quoted block.
3. A closed block with a real but unadvertised name, or arguments that conflict
   with the advertised schema, is a genuine protocol failure. Non-streaming
   requests answer it with a model-visible tool error and one retry; streaming
   requests cannot, because their content deltas are already on the wire, so the
   raw turn is returned as content and the warning names the parse error.
4. A tool-call end marker with no opened block is the mirror image of an
   unterminated call: the model wrote the closing tags of a call it never
   opened. The closing tag is not a parse entry point, so without a rule the
   text round-trips as ordinary content with finish=stop, as if the model had
   simply answered — GLM and Deepseek have both been caught doing exactly that
   mid-session, and the harness received prose with tool-call tags embedded.
   A stray end marker beside a real, complete call rides along in the content:
   the call wins. But an end marker with no call at all, on a request that
   offered tools, gets the unterminated path's own treatment. Non-streaming
   requests append a model-visible tool error and decode again so the call can
   be re-issued; streaming requests, an exhausted output budget, or a model
   that repeats the fault after the tool error finish with an error that names
   it. A closing tag counts only outside Markdown code, outside an argument
   literal and with no opener before it, so a reply that quotes the closer in
   backticks rides along as content; bare prose that quotes it can still hit
   this rule, since syntax alone cannot tell it from a botched call, and the
   recovery round is the model's chance to say which it was.

The guards that refuse a start — an argument literal left open before it,
echoed prompt scaffolding, a second reasoning close — read only the visible
answer, from the close that ends the reasoning (the first close outside
Markdown code, where the reasoning state ends it too). Reasoning is not
output: on 2026-11-08 a coding agent's reasoning quoted the template tokens and
argument wrappers of the code it was reading, the guards refused the
well-formed call after it, the call streamed as plain text, and the turn ended
in an error. A close echoed in the answer still counts against a block after
it.

Bare prose that quotes the grammar with a real advertised tool name is not
distinguishable from an invocation by syntax alone. It is a known limitation,
not a bug the parser attempts to guess around.

The termination log prints a stop reason only when a stop token or a client stop
sequence ended generation. A stop that came from the tool parser carries no
reason, so it no longer inherits the stale output-budget label.

Cache formats are implementation details. The current header and extension
definitions are in [ds4_kvstore.h](../ds4_kvstore.h) and
[ds4_kvstore.c](../ds4_kvstore.c); model-specific payload handling is in
[ds4.c](../ds4.c).

## Muse Spark's channels

Muse Spark's template is Harmony-shaped, and the server reads it by its own
syntax (`SERVER_MODEL_SYNTAX_MUSE`). `<|eom|>` (200007) ends one message, not
the turn: after it the model opens another `<|start|>assistant to=...` header
and goes on. Only `<|eot|>` (200008) and `<|end_of_text|>` (200001) stop, as
in mlx-lm. A parser that takes `<|eom|>` as a stop ends the answer after the
reasoning, and the user sees nothing. The recipient in each header routes the
message: `to=self` goes to `reasoning_content`; `to=user`, `to=commentary` and
an `assistant` header with no recipient go to `content`; `to=<name>` is a tool
call whose body is the `<atem:function_calls>` block. The parser tests in
`ds4_server.c` carry a `to=self ... <|eom|><|start|>assistant
to=user<|message|>...` case (no `<|eot|>`: the answer runs to the end of the text).

The reasoning strength comes from the template inside the GGUF, not from
llama.cpp's checked-in `muse-spark.jinja`; the two disagreed when they were
read (2026-10-18). The file maps low 8, medium 32, high 256 and xhigh 512, with
xhigh the default, matching the model card's four levels; llama.cpp's copy
maps minimal 1, low 16, medium 64 and high 256 and has no xhigh. The file is
what runs (`ds4_muse_reasoning_strength`). The template has no "off", so a
request without thinking (`DS4_THINK_NONE`) renders as low (8). The system
block with its `Reasoning strength: N.` line is built in one place
(`ds4_muse_system_text`), which both the engine's prompt and the server's
renderer call, so the two cannot drift apart.

## When generation repeats

Every chat request is watched for it, tools or no tools. The guard used to run
only on requests that carried tools, and a plain chat loop ran to the end of
the context emitting the same span over and over. When the tail of the
generated text repeats, the run stops, and the engine says why in its own
words:

- Outside a tool block the request fails. The finish carries `error`, and a
  stream carries one `error` event, sent as the run stops and not repeated when
  the stream closes —
  `data: {"error":{"message":"repetitive generation detected after N tokens"}}`
  — so a client can say what stopped the run instead of watching it end
  silently. The log and the trace say `stopped repetitive generation after N
  generated tokens`.
- Inside an open tool block it is a broken tool block, not a failed request.
  The finish stays `stop`, the normal parse failure runs, and the model is
  handed a visible tool error carrying the same message with one corrected
  attempt. Forcing an error finish here would skip that machinery and throw
  the turn away, which is what made the guard unrecoverable in production.

A repeated *validated* tool call still takes the third road: the loop is
stopped and the recovered call is emitted as the turn's tool call, with no
error anywhere.

## When a stop token ends an open block

While a reasoning block or a tool block is open, generation holds every stop
token back — the model must close what it opened, and EOS or a role marker
sampled mid-protocol would strand the turn. The courtesy is bounded
(`DS4_MASKED_STOP_GRACE_TOKENS`, 1024 tokens): past it, with the block still
open, the mask ends, because a model kept inside forever has no exit at all.
A stop token sampled after that is the model's way out. The turn ends with
`finish=stop` — the sample path logs `honoring stop token after N tokens of
stop masking with an open reasoning block still unresolved token=…`, the same
sentence and the same decision the eval loop already made for a stop token
arriving inside a drafted batch — and the open block's own cleanup runs: an
unclosed reasoning block is closed for the client, and incomplete tool calls
inside reasoning are ignored as reasoning.

What stays an error is a stop token the sampler returned while it was still
asked to hold one back (`stop-token mask selected stop token …`). The mask had
the token and the sampler picked it anyway; that is an internal fault worth
naming. The two cases were once one: the sample path errored whenever a stop
token came back with a block open, so a thinking turn that ran past the grace
window died with that error the moment the model reached for EOS, and the
client saw a bare provider error for a turn the engine had simply ended.

## Tokens a drafted block would discard

A speculative step is given a block rule (`ds4_session_set_block_limit`): the
tokens the generation loop would discard from a drafted block -- past a stop
token, past the token that leaves a tool call and, under exact sampling, past
the token where the greedy tool syntax and the sampled payload change places
-- are not evaluated, so the loop has nothing to rewind. The rule is set for a
session that cannot rewind in place, which rebuilt its whole prefix at each
such token: DeepSeek V4.1 as a pipeline re-prefilled its 32K context from
position 0 at every DSML boundary of a tool call and at a stop token inside a
block, decoding at 0.2-0.8 t/s against 25-56 (2026-10-28). The rule runs the
loop's own trackers on copies, gated as the loop gates them; where it misses,
the loop's rewind still runs and says so.

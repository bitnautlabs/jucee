# Metal DSpark correctness

A DSpark block on Metal is verified by `metal_graph_verify_rows_phased`: every
row's logits are bit for bit those of ordinary one-token decode, so greedy
DSpark writes ordinary decode's text and a sampled request keeps only drafts
that are the target's own greedy tokens.

- The decode layer is cut into phases (`metal_decode_layer_phase`). Stages
  between the cuts that read large weights run over every row at once with
  multi-token kernels that keep the one-token kernel's K walk and reduction
  tree per row (q_a/kv, q_b, the compressor projections, the attention
  output, the shared expert, the output head); the stages between run row by
  row, recorded as dispatch tapes and replayed side by side, each row on its
  own scratch.
- Compressor stores of the rows up to an emitting row run side by side; the
  emitting row then pools in order. Indexers run after every row's update, each
  at its own count of compressed rows.
- A partial accept rewinds the compressor frontiers to the one saved just
  before the first rejected row that pooled; rejected rows before it wrote
  only the open window's slots of their own positions, which their real tokens
  overwrite before any pool.
- `DS4_DSPARK_METAL_EXACT_ROWS=3` runs the reference verifier (one decode layer
  a row) and the phased verifier over the same rows and compares every logit:
  `verify oracle: 0 of N rows differed` is the expected line.

Gates: `tests/deepseek_dspark_identity.sh <model> <dspark>` (plain decode's text
at several thresholds, an 8K-token prompt for the indexer) and the oracle above.
A tensor-parallel world verifies a block the same way on every rank
(`metal_graph_verify_rows_tp`, each row decode's own arithmetic and its
world's combine; `DS4_DSPARK_TP_EXACT=0` turns it off, `DS4_DSPARK_TP_ROWS=0`
checks each draft by its own eval); multi-tier and SSD-streamed Metal runs keep
the older one-token checks and target-only sampling.

## Upstream `the 2026-10-07 change`, the response-boundary rewind: not imported

Upstream keeps the verifier's frontier after every DSpark block and, when a
response ends inside an accepted block, restores a bounded prefix and replays
at most one token instead of invalidating the session and prefilling the whole
context again. Here no rewind reaches that point, so there is nothing to
restore: the server sets a block rule on the session around each speculative
step where a rewind would rebuild (`ds4_session_rewinds_in_place` is false for
V4 and V4.1 everywhere and for every family as a pipeline), and the rule says
how many of a block's rows may be evaluated -- none from a stop token on,
through the token that leaves a tool call, and under exact sampling through the
token where the step's greedy and sampled modes change places
(`ds4_spec_block_rows`, `ds4_spec_block_takes`; `docs/SERVER.md`). Exact
sampling does draft on Metal: V4.1 alone, as a pipeline and on a tensor world,
and V4's Metal verifier. Before the rule, a V4.1 pipeline's tool calls rebuilt
the whole prefix from position 0 at each such boundary and decoded at 0.2-0.8
t/s against 25-56 for the thinking around them (MacBook Pro, 2026-10-28); the
rule removed the rebuilds, which is what upstream's restore was for.

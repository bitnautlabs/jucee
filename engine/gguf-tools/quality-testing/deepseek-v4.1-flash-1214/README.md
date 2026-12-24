# DeepSeek V4.1 Flash (1214) continuations

Collected from the official DeepSeek API on 2026-12-15, using `deepseek-flash`
(`1214` checkpoint, system fingerprint `73542ed2c8053d571c85d712aa4ac397`).
Reference weights: `deepseek-ai/DeepSeek-V4.1-Flash-1214`, revision
`1589ebaad349c28fa53ee02584ff0b48c1728522`.

Thinking is disabled. Temperature is **1**, because this endpoint reports
post-temperature probabilities: at temperature zero the logprobs collapse to
`0` and `-9999`. Responses retain the returned top-20 logprobs and fingerprint.
These are sampled continuations, not greedy continuations or full logits.
Use teacher-forced NLL and API top-token agreement; a short greedy prefix alone
is not a quality failure for this set.

All 256 prompts match the combined `20260910`-`20260919` V4.1 suite (short,
batch, general, router stress, 8K-32K long context, and 98K extended context).

Run from the repository root on a supported Metal host:

```sh
./gguf-tools/quality-testing/score_official MODEL.gguf \
  gguf-tools/quality-testing/deepseek-v4.1-flash-1214/manifest.tsv \
  scores.tsv 102400 --ssd-streaming --ssd-streaming-cache-experts 32gb
```

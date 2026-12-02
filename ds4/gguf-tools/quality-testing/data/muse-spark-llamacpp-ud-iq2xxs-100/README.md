# Muse Spark: 100 continuations from llama.cpp

Muse Spark's large official set: the same 100 prompts as every other family's
(`../../prompts.jsonl`), each answered by llama.cpp master serving
`Muse-Spark-Open-816B-A42B-UD-IQ2_XXS.gguf` on the Mac Studio, with top-20
logprobs. They were collected with this directory's own `collect_official.py`
pointed at that server (`collection.json`), on 2026-10-19.

- **The server:** llama.cpp master, built on the MacBook Pro, serving the UD
  file on the Studio's GPU through an ssh tunnel to 127.0.0.1:8089. The
  effort is given to the chat template on the server's side
  (`--reasoning-effort high`, the template kwarg).
- **The requests:** greedy (temperature 0), 64 tokens each, top-20 logprobs,
  no system message.
- **The continuations:** each answer as llama.cpp gave it, opening with the
  template's ` to=self<|message|>` marker. About 6,400 tokens in all.

Scoring it through the app (`score_continuation`, the Studio alone):
- **The date:** Benchmark pins `score_prompt_date: "2026-10-19"` on each
  request. Its result records the date the engine rendered as `promptDate`;
  a missing or different date is not a score for this collection.
  The quality gate keeps the dated receipt series (`muse-official@2026-10-19`)
  separate from any older `muse-official` records. It neither replaces the
  old anchor nor treats an unverified date as the collection date.
- **The request:** each sends `reasoning_effort: "high"`, so the engine
  renders the same prompt the server did, and no `thinking` field.
- **The anchor:** it read 0.3215 nats a token on 2026-10-19, against
  llama.cpp's own 0.3200 from these logprobs. Our greedy text for the probed
  cases was llama.cpp's byte for byte. That first score is the anchor and is
  never refreshed (CONTRIBUTING.md, "The quality budget").

This copy was committed on 2026-10-25. The collection had stayed on the
MacBook, and the commit that named it (0c65b2a) carried only the plan's text.
The responses' `model` field, and `collection.json`'s `observed_models`, are
reduced from the server's absolute path to the file's name. This README was
rebuilt from the Muse Spark plan's record and the collecting script's own notes.

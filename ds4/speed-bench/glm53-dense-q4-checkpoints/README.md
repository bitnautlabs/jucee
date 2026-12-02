# GLM-5.3 linear-attention Q4_K gate

Device: Apple M5 Max, 128 GiB unified memory. The baseline is
`GLM-5.3-Flash-Q2.gguf`; the candidate changes 170 eligible linear-attention
tensors from Q8_0 to Q4_K and leaves all other payloads byte-identical.

## Decision

Reject the candidate. It saves 1.083 GiB and improves target-only Metal decode
by a directional 6.92%-8.78%, but fails both continuation-quality gates:

| Gate | Baseline | Candidate | Delta/verdict |
| --- | ---: | ---: | --- |
| Short NLL, 100 cases / 11,559 tokens | 0.458177271 | 0.466298151 | +1.772% worse; fail |
| Short case wins | 66 | 34 | fail |
| Short first-token matches | 90/100 | 87/100 | fail |
| Long NLL, 8 cases / 740 tokens | 0.668884120 | 0.681837850 | +1.937% worse; fail |
| Long case wins | 7 | 1 | fail |
| Target-only decode cell medians | 22.55-29.56 tok/s | 24.98-30.48 tok/s | +6.92% to +8.78%, directional |

The scheduled-MTP run also favored the candidate, but its exact percentages
are not promotion evidence: model processes ran sequentially under substantial
thermal drift, and quantization changed all 32 retained continuations. Raw TSV,
JSON, comparison output, and server logs are retained in this directory.

Stages 5 and 6 were optional follow-ups. They were intentionally skipped after
the Stage 4 quality failure: no additional GLM groups were built, and there is
no winning checkpoint recipe to port to DeepSeek, Qwen, or DSpark.

## What changed

## Why

## Environment

- Mac(s), chip, and RAM:
- macOS version:
- Cluster setup (single Mac, pair, or 3+ Macs, if relevant):

## Verification

Paste the exact commands and observed outputs you ran. For `engine/` engine or kernel changes, include before/after speed and quality gate numbers.

## Checklist

- [ ] `make lint` passes locally
- [ ] Tests for touched components pass (`make -C launcher test`, `make -C supervisor test`, `DS4_TEST_SPEED=0.1 node tests/console_ui_test.js --fixtures`, `make -C engine test-family-contract`, `make -C engine test-download-model`, or real-model app gates for `engine/` changes)
- [ ] Owning docs updated where contracts changed
- [ ] User-facing changes (models, Console, launcher, cluster, API, installer, benchmarks) have a corresponding jucee-web docs update noted or queued
- [ ] If AI-assisted, I reviewed every line, kept the diff minimal, and ran the checks above myself

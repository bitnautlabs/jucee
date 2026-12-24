.PHONY: app dmg jucee-engine lint test clean

app:
	@$(MAKE) -C launcher app

dmg:
	@$(MAKE) -C launcher dmg

jucee-engine:
	@$(MAKE) -C engine jucee-engine

lint:
	@scripts/comment-guard.sh worktree
	@python3 scripts/doc-lint.py
	@python3 scripts/repo-lint.py
	@python3 -m unittest engine/gguf-tools/tests/test_block_hashes.py
	@scripts/log-text-guard.sh
	@scripts/layer-guard.sh check

test:
	@$(MAKE) -C launcher test

clean:
	@$(MAKE) -C engine clean
	@$(MAKE) -C launcher clean

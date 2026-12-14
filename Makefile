.PHONY: app dmg ds4-server lint test clean

app:
	@$(MAKE) -C launcher app

dmg:
	@$(MAKE) -C launcher dmg

ds4-server:
	@$(MAKE) -C ds4 ds4-server

lint:
	@scripts/comment-guard.sh worktree
	@python3 scripts/doc-lint.py
	@python3 scripts/repo-lint.py
	@python3 -m unittest ds4/gguf-tools/tests/test_block_hashes.py
	@scripts/log-text-guard.sh
	@scripts/layer-guard.sh check

test:
	@$(MAKE) -C launcher test

clean:
	@$(MAKE) -C ds4 clean
	@$(MAKE) -C launcher clean

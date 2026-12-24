# DS4 Agent Context Compaction

Context compaction rules for `engine/ds4_agent.c` (verified by `ds4_agent_test` and `engine/tests/test_agent_compaction.py`). Threshold constants live in `engine/ds4_agent.c`.

## Summary Contract & Safety

- **Rollback isolation:** Failed or cancelled compaction rolls back cleanly (`BOTTOM`), leaving the compaction prompt completely out of the user transcript.
- **No tool execution during compaction:** `</think>` and tool/DSML control markers act as hard stop boundaries during summarization so the summarizer truncates cleanly and executes zero tools.
- **Summary content rubric:** Preserve goal, constraints, modified file paths, decisions made, open errors/verification results, and next concrete action; drop stale tool stdout dumps and superseded attempts.

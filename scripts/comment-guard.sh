#!/bin/bash
set -u
ROOT=$(git rev-parse --show-toplevel) || exit 2
case ${1:-check} in
  check|range|tree|worktree) exec python3 "$ROOT/scripts/comment_guard.py" "$@" ;;
  install)
    H=$(git -C "$ROOT" rev-parse --git-path hooks)/pre-commit
    [ -f "$H" ] || { echo "comment-guard: no pre-commit hook; install personal-guard.sh first"; exit 1; }
    grep -q "comment-guard.sh" "$H" || python3 - "$H" <<'PY'
import sys
p = sys.argv[1]; L = open(p).read().rstrip("\n").split("\n")
i = max(k for k, l in enumerate(L) if l.strip() == "exit 0")
L[i:i] = ['C="$(git rev-parse --show-toplevel)/scripts/comment-guard.sh"; if [ -x "$C" ]; then "$C" check || exit 1; fi']
open(p, "w").write("\n".join(L) + "\n")
PY
    echo "comment-guard: on $H" ;;
  *) echo "usage: comment-guard.sh check | range BASE HEAD | tree | worktree | install"; exit 2 ;;
esac

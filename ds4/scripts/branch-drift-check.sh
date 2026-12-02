#!/bin/sh
set -eu

marker='no branch drifts silently'

case "${1:-}" in
install)
    hook="$(git rev-parse --git-path hooks)/pre-push"
    if [ -f "$hook" ]; then
        if grep -q "$marker" "$hook" 2>/dev/null; then
            echo "branch-drift: already installed at $hook"
            exit 0
        fi
        echo "branch-drift: refusing to replace existing hook $hook" >&2
        exit 1
    fi
    cp "$0" "$hook"
    chmod +x "$hook"
    echo "branch-drift: installed at $hook"
    exit 0
    ;;
uninstall)
    hook="$(git rev-parse --git-path hooks)/pre-push"
    if [ ! -f "$hook" ]; then
        echo "branch-drift: no hook installed at $hook"
        exit 0
    fi
    if ! grep -q "$marker" "$hook" 2>/dev/null; then
        echo "branch-drift: refusing to remove unrelated hook $hook" >&2
        exit 1
    fi
    rm "$hook"
    echo "branch-drift: removed $hook"
    exit 0
    ;;
esac

if ! git rev-parse --verify --quiet main >/dev/null 2>&1; then
    echo "branch-drift: no main branch to compare against" >&2
    exit 1
fi

bad=0
for branch in $(git for-each-ref refs/heads --format='%(refname:short)'); do
    count=$(git rev-list --count "main..$branch")
    [ "$count" -gt 0 ] || continue
    echo "branch-drift: $branch carries $count commit(s) main does not" >&2
    bad=1
done

if [ "$bad" -ne 0 ]; then
    echo "branch-drift: refusing the push; merge or delete the branches above," >&2
    echo "or push with --no-verify and record why." >&2
    exit 1
fi

exit 0

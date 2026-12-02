#!/bin/sh
set -eu

case "${1:-}" in
install)
    hook="$(git rev-parse --git-path hooks)/pre-push"
    if [ -f "$hook" ] && grep -q 'no branch drifts silently' "$hook" 2>/dev/null; then
        echo "branch-drift: already installed at $hook"
        exit 0
    fi
    cp "$0" "$hook"
    chmod +x "$hook"
    echo "branch-drift: installed at $hook"
    exit 0
    ;;
uninstall)
    hook="$(git rev-parse --git-path hooks)/pre-push"
    rm -f "$hook"
    echo "branch-drift: removed $hook"
    exit 0
    ;;
esac

if ! git rev-parse --verify --quiet main >/dev/null 2>&1; then
    echo "branch-drift: no main branch to compare against" >&2
    exit 1
fi

bad=0
for b in $(git for-each-ref refs/heads --format='%(refname:short)'); do
    n=$(git rev-list --count "main..$b" 2>/dev/null || echo 0)
    [ "$n" -gt 0 ] || continue
    echo "branch-drift: $b carries $n commit(s) main does not" >&2
    bad=1
done

if [ "$bad" -ne 0 ]; then
    echo "branch-drift: refusing the push; merge or delete the branches above," >&2
    echo "or push with --no-verify and a reason in the messages." >&2
    exit 1
fi

exit 0

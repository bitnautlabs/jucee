#!/bin/sh
set -eu

refuse() {
    echo "personal-guard: refusing commit" >&2
    echo "  $1" >&2
    echo "The rule is CONTRIBUTING.md: nothing personal is committed." >&2
    echo "Bypass with --no-verify only when the commit message says why." >&2
    exit 1
}

case "${1:-}" in
install)
    hook="$(git rev-parse --git-path hooks)/pre-commit"
    if [ -f "$hook" ] && cmp -s "$0" "$hook"; then
        echo "personal-guard: already installed at $hook"
        exit 0
    fi
    cp "$0" "$hook"
    chmod +x "$hook"
    echo "personal-guard: installed at $hook"
    exit 0
    ;;
uninstall)
    hook="$(git rev-parse --git-path hooks)/pre-commit"
    rm -f "$hook"
    echo "personal-guard: removed $hook"
    exit 0
    ;;
esac

want="$(git config --global user.email 2>/dev/null || true)"
[ -n "$want" ] || refuse "git config --global user.email is unset: no identity to check this commit's against"
for who in AUTHOR COMMITTER; do
    email="$(git var "GIT_${who}_IDENT" 2>/dev/null | sed -n 's/.*<\(.*\)>.*/\1/p')"
    if [ "$email" != "$want" ]; then
        role="$(printf '%s' "$who" | tr 'A-Z' 'a-z')"
        refuse "the $role email is <$email>; every commit is made as git config --global user.email <$want> -- drop the -c user.email= or GIT_${who}_EMAIL that set it"
    fi
done

staged="$(git diff --cached --name-only --diff-filter=ACMR -z 2>/dev/null | tr '\0' '\n')"

printf '%s\n' "$staged" | while IFS= read -r f; do
    [ -n "$f" ] || continue
    case "$f" in
        reference/*) refuse "the capture $f is staged; reference/ is never published" ;;
    esac
done

printf '%s\n' "$staged" | while IFS= read -r f; do
    [ -n "$f" ] || continue
    case "$f" in
        */Users/*/*) refuse "the staged name \"$f\" carries a home path" ;;
    esac
done

git diff --cached --no-ext-diff -U0 2>/dev/null \
    | grep -E '^\+[^+]' \
    | grep -E '/Users/[a-zA-Z0-9_.-]+/' \
    && refuse "an added line carries a home path" \
    || true

exit 0

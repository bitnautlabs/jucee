#!/bin/sh
set -eu
echo "log-text-guard: a decision that reads an engine's log text is refused"
echo "usage: scripts/log-text-guard.sh"
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
allow="$here/scripts/log-text-allow.txt"

pattern='"(ds4|ds4-server|jucee-engine|jucee-supervisor|ds4-tp|ds4-worker): |TTFT[(]first generated token[)]=|decoding chunk=|drafts steps=|finish=(ok|error|cancelled)|prompt raw=|prefill chunk |speculative prefill scope=|memory: KV |memory detail: ctx=|resident model |pipeline stages: |co-prefill: |balance: rank |balance prefill|session batch rows=|session batch takes turns'

files=$(printf '%s\n' supervisor/*.c console/app.js $(find launcher/Sources -name '*.swift' -type f) clients/*.py clients/*.ts clients/*.mjs 2>/dev/null)
counts=$(awk -v pat="$pattern" '
    $0 ~ pat && $0 !~ /(fprintf|buf_printf|log_line|fputs|snprintf)\(/ { n[FILENAME]++ }
    END { for (f in n) printf "%s\t%d\n", f, n[f] }
' $files | sort)

fail=0
while IFS="$(printf '\t')" read -r file count; do
    [ -n "$file" ] || continue
    allowed=0
    if [ -f "$allow" ]; then
        allowed=$(awk -F"$(printf '\t')" -v f="$file" '$1 == f { print $2 }' "$allow")
    fi
    if [ "${allowed:-0}" -lt "$count" ]; then
        echo "FAIL: $file reads an engine's log text in $count places; $([ -n "${allowed:-}" ] && echo "the allowance is $allowed" || echo "it is not in scripts/log-text-allow.txt")"
        awk -v pat="$pattern" -v f="$file" '
            FILENAME == f && $0 ~ pat && $0 !~ /(fprintf|buf_printf|log_line|fputs|snprintf)\(/ { print "  " FNR ": " $0 }
        ' $files
        fail=1
    fi
done <<EOF
$counts
EOF

if [ "$fail" = 0 ]; then
    echo "ok: no place reads an engine's log text beyond what the allowance names"
fi
exit "$fail"

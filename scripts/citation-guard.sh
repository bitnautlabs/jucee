#!/bin/bash
set -u
MODE=${1:-}; shift || true
PLATFORM_FILES='^(engine|ds4)/(ds4_metal\.m|ds4_gpu[A-Za-z0-9_]*\.h|ds4_tp\.[ch]|ds4_peer_socket\.h|metal/[^/]+\.metal|models/[^/]+/[^/]+\.metal|models/[^/]+/ds4_metal_[^/]+\.m|core/[^/]+\.(metal|m))$'
PLATFORM_CALLS='\b(setsockopt|getsockopt|ioctl|sysctl|sysctlbyname|RTM_[A-Z]+|getifaddrs|if_nametoindex|ibv_[a-z_]+|IOService[A-Za-z]*|mach_[a-z_]+|mlock|madvise|posix_spawn[a-z]*|SMAppService|ds4_gpu_tensor_copy4?|ds4_gpu_(begin|end|flush)_commands|ds4_gpu_synchronize|ds4_gpu_batch_hold_[a-z]+|ds4_gpu_tp_[a-z_]*(gate|publish|wait|release)[a-z_]*|ds4_gpu_set_verify_concurrent|ds4_gpu_tape_[a-z]+)[[:space:]]*\('
NAMED_SOURCES='Metal documentation|Apple.s documentation|Apple documentation|Metal Shading Language|\bMSL\b|TN3205|\bXNU\b|man page|developer\.apple\.com'
CODE_FILES='\.(c|h|m|metal|swift|py|sh)$'

die() { echo "citation-guard: $*" >&2; exit 1; }

check() {
  local msg="$1" files="$2" added="$3"
  local body; body=$(grep -v '^#' "$msg")
  local need="" why=""
  if echo "$files" | grep -Eq "$PLATFORM_FILES"; then need=any; why="it touches $(echo "$files" | grep -E "$PLATFORM_FILES" | head -3 | tr '\n' ' ')"; fi
  local call; call=$(echo "$added" | grep -Eo "$PLATFORM_CALLS" | head -3 | tr '\n' ' ')
  if [ -n "$call" ]; then need=any; why="${why:+$why; }it adds calls into the platform: $call"; fi
  local named; named=$( { echo "$body"; echo "$added"; } | grep -Eo "$NAMED_SOURCES" | sort -u | head -3 | tr '\n' ' ')
  if [ -n "$named" ]; then need=key; why="${why:+$why; }it names a source: $named"; fi
  local root; root=$(git rev-parse --show-toplevel)
  local ledger="$root/docs/SOURCES.md"
  local keys; keys=$(echo "$body" | sed -nE 's/^Source: *([a-z0-9][a-z0-9-]*) *$/\1/p' | grep -v '^none$')
  local none; none=$(echo "$body" | sed -nE 's/^Source: *none *(-|—|–) *(.*)$/\2/p' | head -1)
  for k in $keys; do
    [ -f "$ledger" ] && grep -q "^## $k\$" "$ledger" || die "\"Source: $k\" is not an entry of docs/SOURCES.md -- read the page with scripts/source-quote.py first"
  done
  [ -z "$need" ] && return 0
  if [ -n "$keys" ]; then return 0; fi
  if [ "$need" = any ] && [ "$(echo "$none" | wc -w | tr -d ' ')" -ge 4 ]; then return 0; fi
  if [ "$need" = key ]; then
    die "this commit needs a \"Source: KEY\" line from docs/SOURCES.md: $why"
  fi
  die "this commit needs a \"Source: KEY\" line from docs/SOURCES.md, or \"Source: none - REASON\" (four words at least) when nothing leans on platform behaviour: $why"
}

added_code() {
  git diff -U0 "$@" | awk -v re="$CODE_FILES" '/^\+\+\+ /{f=$2; sub(/^b\//,"",f); keep=(f ~ re) && f != "scripts/citation-guard.sh" && f != "scripts/source-quote.py"; next} /^\+/ && keep {print substr($0,2)}'
}

case "$MODE" in
  check)
    [ -f "${1:-}" ] || die "usage: check MSGFILE"
    check "$1" "$(git diff --cached --name-only)" "$(added_code --cached)";;
  check-range)
    [ -f "${1:-}" ] && [ -n "${2:-}" ] && [ -n "${3:-}" ] || die "usage: check-range MSGFILE BASE HEAD"
    check "$1" "$(git diff --name-only "$2" "$3")" "$(added_code "$2" "$3")";;
  install)
    hooks="$(git rev-parse --git-common-dir)/hooks"
    [ -e "$hooks/commit-msg" ] && ! grep -q citation-guard "$hooks/commit-msg" && die "$hooks/commit-msg exists and is not this guard; chain it by hand"
    cp "$0" "$hooks/citation-guard.sh" && chmod +x "$hooks/citation-guard.sh"
    printf '#!/bin/bash\n# citation-guard (scripts/citation-guard.sh install): a platform claim lands only with its source.\nexec bash "$(dirname "$0")/citation-guard.sh" check "$1"\n' > "$hooks/commit-msg"
    chmod +x "$hooks/commit-msg"
    echo "citation-guard: commit-msg hook installed in $hooks";;
  *) die "usage: citation-guard.sh check MSGFILE | check-range MSGFILE BASE HEAD | install";;
esac

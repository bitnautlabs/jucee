#!/usr/bin/env python3
import ast, bisect, io, re, subprocess, sys, tokenize
from dataclasses import dataclass

VENDORED = re.compile(r"^engine/(third_party/|linenoise\.|rax)")
KIND_BY_EXTENSION = {
    ".c": "c", ".h": "c", ".m": "c", ".metal": "c", ".inc": "c", ".css": "css",
    ".js": "js", ".mjs": "js", ".ts": "js", ".swift": "swift", ".py": "py", ".sh": "sh",
    ".yml": "hash", ".yaml": "hash", ".mk": "hash", ".html": "html",
}
LAYER_TAG = re.compile(r"^[\s*]*layer:\s*(own|faster than core)\s*:\s*\S", re.I)
DIRECTIVE = re.compile(
    r"^\s*(swift-tools-version:|shellcheck\s|clang-format\s+(on|off)\b|eslint[-\s]|@ts-|noqa\b|type:\s*ignore\b"
    r"|-\*-.*coding|pragma:|pylint:|fmt:\s*(on|off|skip)\b|swiftlint:)", re.I)
LICENCE = re.compile(r"\b(copyright|spdx-license-identifier|licensed under|permission is hereby granted|(MIT|BSD|Apache|GPL|LGPL|MPL)-licensed)\b", re.I)
GENERATED = re.compile(r"\b(begin|end) generated\b|\bgenerated (by|from)\b|\bdo not edit\b|@generated", re.I)
SELF_PRINTED = re.compile(r"""sed -n ['"]?(\d+),(\d+)p['"]? +["']?\$(?:0|\{BASH_SOURCE\[0\]\})""")
C_TOKENS = re.compile(r'//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\\n])*"?|\'(?:\\.|[^\'\\\n])*\'?', re.S)
CSS_TOKENS = re.compile(r'/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\\n])*"?|\'(?:\\.|[^\'\\\n])*\'?', re.S)
HTML_TOKENS = re.compile(r"<!--.*?(?:-->|\Z)", re.S)
JS_REGEX_AFTER_CHAR = set("(,=:[!&|?{};+-*%<>~^")
JS_REGEX_AFTER_WORD = {"return", "typeof", "case", "do", "else", "in", "of", "new", "delete", "void", "throw",
                       "yield", "await", "instanceof"}
SHELL_WORD_BREAK = set(" \t\n;&|()<>")
PYTHON_CODE_ARGUMENT = re.compile(r"\bpython3?\s+(?:-\S+\s+)*-c\s*$")
PYTHON_COMMAND = re.compile(r"(^|[\s;|&(])(\S*/)?python3?\s")
SHELL_COMMAND = re.compile(r"(^|[\s;|&(])(\S*/)?(ba|z)?sh(\s+-s)?\s*$")
HEREDOC = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([A-Za-z0-9_]+))")
RULE = 'CONTRIBUTING.md, "No code comments.": say it in names, types and functions; why goes in the commit message.'


@dataclass
class Comment:
    start: int
    end: int
    text: str
    alone: bool
    doc: str = ""


class LineIndex:
    def __init__(self, src):
        self.starts = [0] + [m.end() for m in re.finditer("\n", src)]

    def at(self, offset):
        return bisect.bisect_right(self.starts, offset)


def alone_on_line(src, i):
    return src[src.rfind("\n", 0, i) + 1:i].strip() == ""


def scan_tokens(src, pattern):
    lines, out = LineIndex(src), []
    for m in pattern.finditer(src):
        t = m.group()
        if t.startswith("//"):
            out.append(Comment(lines.at(m.start()), lines.at(m.start()), t[2:], alone_on_line(src, m.start())))
        elif t.startswith(("/*", "<!--")):
            body = t[2:-2] if t.startswith("/*") else t[4:-3]
            out.append(Comment(lines.at(m.start()), lines.at(m.end() - 1), body, alone_on_line(src, m.start())))
    return out


def scan_js_swift(src, swift):
    lines, out, n, i = LineIndex(src), [], len(src), 0
    stack = [["code", None, 0, False]]
    last, word = "", ""
    while i < n:
        mode, c = stack[-1], src[i]
        if mode[0] == "code":
            if c in " \t\r\n":
                i += 1
                continue
            if src.startswith("//", i):
                j = src.find("\n", i)
                j = n if j < 0 else j
                out.append(Comment(lines.at(i), lines.at(i), src[i + 2:j], alone_on_line(src, i)))
                i = j
                continue
            if src.startswith("/*", i):
                j, depth = i + 2, 1
                while j < n and depth:
                    if swift and src.startswith("/*", j):
                        depth, j = depth + 1, j + 2
                    elif src.startswith("*/", j):
                        depth, j = depth - 1, j + 2
                    else:
                        j += 1
                out.append(Comment(lines.at(i), lines.at(j - 1), src[i + 2:j - 2], alone_on_line(src, i)))
                i = j
                continue
            closer = mode[1]
            if closer and c == closer and mode[2] == 0:
                stack.pop()
                i += 1
                continue
            if closer and c == {"}": "{", ")": "("}[closer]:
                mode[2] += 1
            elif closer and c == closer:
                mode[2] -= 1
            raw = re.match(r'(#+)("""|")', src[i:i + 12]) if swift and c == "#" else None
            if raw:
                stack.append(["str", raw.group(2) + raw.group(1), 0, True])
                i, last, word = i + len(raw.group()), '"', ""
                continue
            if c == '"' or (c in "'`" and not swift):
                quote = '"""' if swift and src.startswith('"""', i) else c
                stack.append(["str", quote, 0, False])
                i, last, word = i + len(quote), c, ""
                continue
            if c == "/" and not swift and (last == "" or last in JS_REGEX_AFTER_CHAR or word in JS_REGEX_AFTER_WORD):
                j, in_class = i + 1, False
                while j < n and src[j] != "\n":
                    if src[j] == "\\":
                        j += 2
                        continue
                    if src[j] == "[":
                        in_class = True
                    elif src[j] == "]":
                        in_class = False
                    elif src[j] == "/" and not in_class:
                        break
                    j += 1
                i, last, word = j + 1, "/", ""
                continue
            if c.isalnum() or c in "_$":
                j = i
                while j < n and (src[j].isalnum() or src[j] in "_$"):
                    j += 1
                word, last, i = src[i:j], src[j - 1], j
                continue
            word, last = "", c
            i += 1
            continue
        quote, raw = mode[1], mode[3]
        if c == "\\" and not raw:
            if swift and src.startswith("\\(", i):
                stack.append(["code", ")", 0, False])
                i += 2
                continue
            i += 2
            continue
        if quote == "`" and src.startswith("${", i):
            stack.append(["code", "}", 0, False])
            i += 2
            continue
        if src.startswith(quote, i):
            stack.pop()
            i += len(quote)
            continue
        if c == "\n" and quote in ('"', "'"):
            stack.pop()
        i += 1
    return out


def embedded_script(kind, body, first_line):
    first = body.split("\n", 1)[0]
    if not kind and first.startswith("#!"):
        kind = "py" if "python" in first else "sh" if re.search(r"\b(ba|z)?sh\b", first) else None
    if not kind:
        return []
    return [Comment(c.start + first_line - 1, c.end + first_line - 1, c.text, c.alone, c.doc)
            for c in SCANNERS[kind](body) if not (c.start == 1 and c.text.startswith("!"))]


def heredoc_kind(command):
    return "py" if PYTHON_COMMAND.search(command) else "sh" if SHELL_COMMAND.search(command) else None


def scan_shell(src):
    lines, out, n, i = LineIndex(src), [], len(src), 0
    stack, pending = [["code", 0]], []
    while i < n:
        mode, c = stack[-1], src[i]
        if c == "\n" and mode[0] in ("code", "cmd") and pending:
            i += 1
            for strip_tabs, delimiter, kind in pending:
                body_start, body = i, []
                while i < n:
                    j = src.find("\n", i)
                    j = n if j < 0 else j
                    text, i = src[i:j], min(j + 1, n)
                    if (text.lstrip("\t") if strip_tabs else text) == delimiter:
                        break
                    body.append(text)
                out.extend(embedded_script(kind, "\n".join(body), lines.at(body_start)))
            pending = []
            continue
        if mode[0] in ("code", "cmd"):
            if c == "\\":
                i += 2
                continue
            if c == "#" and (i == 0 or src[i - 1] in SHELL_WORD_BREAK):
                j = src.find("\n", i)
                j = n if j < 0 else j
                out.append(Comment(lines.at(i), lines.at(i), src[i + 1:j], alone_on_line(src, i)))
                i = j
                continue
            if c == "'":
                j = src.find("'", i + 1)
                j = n if j < 0 else j
                if PYTHON_CODE_ARGUMENT.search(src[src.rfind("\n", 0, i) + 1:i]):
                    out.extend(embedded_script("py", src[i + 1:j], lines.at(i + 1)))
                i = j + 1
                continue
            if src.startswith("$'", i):
                j = i + 2
                while j < n and src[j] != "'":
                    j += 2 if src[j] == "\\" else 1
                i = j + 1
                continue
            if src.startswith("<<", i) and not src.startswith("<<<", i):
                m = HEREDOC.match(src, i)
                if m:
                    command = src[src.rfind("\n", 0, i) + 1:i]
                    pending.append((m.group(1) == "-", m.group(2) or m.group(3) or m.group(4), heredoc_kind(command)))
                    i = m.end()
                    continue
            if mode[0] == "cmd" and c == "(":
                mode[1] += 1
            elif mode[0] == "cmd" and c == ")":
                if mode[1] == 0:
                    stack.pop()
                    i += 1
                    continue
                mode[1] -= 1
        elif mode[0] == "bt":
            if c == "\\":
                i += 2
                continue
            if c == "`":
                stack.pop()
            i += 1
            continue
        else:
            if c == "\\":
                i += 2
                continue
            if (mode[0] == "dq" and c == '"') or (mode[0] == "param" and c == "}"):
                stack.pop()
                i += 1
                continue
            if mode[0] == "param" and c == "'" and stack[-2][0] != "dq":
                j = src.find("'", i + 1)
                i = n if j < 0 else j + 1
                continue
            if mode[0] == "param" and c == '"':
                stack.append(["dq", 0])
                i += 1
                continue
        if c == '"' and mode[0] in ("code", "cmd"):
            stack.append(["dq", 0])
            i += 1
        elif c == "`":
            stack.append(["bt", 0])
            i += 1
        elif src.startswith("$(", i):
            stack.append(["cmd", 0])
            i += 2
        elif src.startswith("${", i):
            stack.append(["param", 0])
            i += 2
        else:
            i += 1
    return out


def scan_hash(src):
    out = []
    for number, line in enumerate(src.split("\n"), 1):
        quote, previous = None, " "
        for k, ch in enumerate(line):
            if quote:
                if ch == quote:
                    quote = None
            elif ch in "'\"":
                quote = ch
            elif ch == "#" and previous in " \t" and line[k - 1:k] != "\\":
                out.append(Comment(number, number, line[k + 1:], line[:k].strip() == ""))
                break
            previous = ch
    return out


def scan_python(src):
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type == tokenize.COMMENT:
                out.append(Comment(t.start[0], t.start[0], t.string[1:], t.line[:t.start[1]].strip() == ""))
    except (tokenize.TokenError, SyntaxError):
        return scan_hash(src)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
            continue
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            out.append(Comment(first.lineno, first.end_lineno, first.value.value, True,
                               "module" if isinstance(node, ast.Module) else "definition"))
    return out


SCANNERS = {
    "c": lambda s: scan_tokens(s, C_TOKENS),
    "css": lambda s: scan_tokens(s, CSS_TOKENS),
    "html": lambda s: scan_tokens(s, HTML_TOKENS),
    "js": lambda s: scan_js_swift(s, False),
    "swift": lambda s: scan_js_swift(s, True),
    "py": scan_python,
    "sh": scan_shell,
    "hash": scan_hash,
}


def kind_of(path, src):
    name = path.rsplit("/", 1)[-1]
    if name in ("Makefile", "GNUmakefile"):
        return "hash"
    dot = name.rfind(".")
    if dot > 0:
        return KIND_BY_EXTENSION.get(name[dot:])
    first = src.split("\n", 1)[0] if src.startswith("#!") else ""
    if "python" in first:
        return "py"
    if re.search(r"\b(ba|z)?sh\b", first):
        return "sh"
    return None


def may_be_code(path):
    name = path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    return name in ("Makefile", "GNUmakefile") or dot <= 0 or name[dot:] in KIND_BY_EXTENSION


def kept(comment, src, self_printed):
    if comment.doc:
        return comment.doc == "module" and "__doc__" in src
    if comment.start == 1 and comment.text.startswith("!"):
        return True
    return bool(DIRECTIVE.match(comment.text) or LAYER_TAG.match(comment.text) or comment.start in self_printed)


def refused_blocks(path, src):
    kind = kind_of(path, src)
    if not kind or VENDORED.match(path):
        return []
    self_printed = {n for m in SELF_PRINTED.finditer(src) for n in range(int(m[1]), int(m[2]) + 1)}
    blocks = []
    for c in sorted(SCANNERS[kind](src), key=lambda c: c.start):
        if kept(c, src, self_printed):
            continue
        tail = blocks[-1][-1] if blocks else None
        if tail and c.alone and tail.alone and not c.doc and not tail.doc and c.start == tail.end + 1:
            blocks[-1].append(c)
        else:
            blocks.append([c])
    out = []
    for b in blocks:
        text = "\n".join(c.text for c in b)
        if GENERATED.search(text) and b[0].start <= 5:
            return []
        if LICENCE.search(text) or GENERATED.search(text):
            continue
        if b[0].text.strip() == "/// script" and b[-1].text.strip() == "///":
            continue
        out.append(b)
    return out


def git(*args, stdin=None):
    return subprocess.run(["git", "-c", "core.quotePath=false", *args], input=stdin, capture_output=True).stdout


def added_lines(diff_args):
    out, path = {}, None
    for line in git("diff", "-U0", "-M", "--no-ext-diff", "--no-color", "--diff-filter=ACMR",
                    *diff_args).decode("utf-8", "replace").split("\n"):
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
            if path:
                out.setdefault(path, set())
        elif line.startswith("@@") and path:
            m = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line)
            first, count = int(m[1]), int(m[2] if m[2] is not None else 1)
            out[path].update(range(first, first + count))
    return out


def blobs(specs):
    data, pos, out = git("cat-file", "--batch", stdin=("\n".join(specs) + "\n").encode()), 0, []
    for _ in specs:
        newline = data.index(b"\n", pos)
        header = data[pos:newline].split()
        if header[-1] == b"missing":
            out.append(None)
            pos = newline + 1
            continue
        size = int(header[2])
        out.append(data[newline + 1:newline + 1 + size].decode("utf-8", "replace"))
        pos = newline + 1 + size + 1
    return out


def describe(path, block):
    text = next((l.strip(" *\t") for c in block for l in c.text.split("\n") if l.strip(" *\t")), "")
    more = block[-1].end - block[0].start
    return f"  {path}:{block[0].start}  {text[:100]}" + (f"  (+{more} lines)" if more else "")


def main(argv):
    mode = argv[1] if len(argv) > 1 else "check"
    if mode == "check" and len(argv) <= 2:
        changed, rev = added_lines(["--cached"]), ""
    elif mode == "range" and len(argv) == 4:
        changed, rev = added_lines([argv[2], argv[3]]), argv[3]
    elif mode in ("tree", "worktree") and len(argv) <= 2:
        changed, rev = None, ""
    else:
        print("usage: comment-guard.sh check | range BASE HEAD | tree | worktree", file=sys.stderr)
        return 2
    if mode == "worktree":
        raw_paths = git("ls-files", "-co", "--exclude-standard").decode().split("\n")[:-1]
        paths = [p for p in raw_paths if may_be_code(p)]
        sources = []
        for p in paths:
            try:
                sources.append(open(p, encoding="utf-8", errors="replace").read())
            except OSError:
                sources.append(None)
    else:
        paths = [p for p in (changed if changed is not None else git("ls-files").decode().split("\n")[:-1]) if may_be_code(p)]
        sources = blobs([f"{rev}:{p}" for p in paths])
    found = []
    for path, src in zip(paths, sources):
        if src is None:
            continue
        for block in refused_blocks(path, src):
            if changed is None or any(n in changed[path] for n in range(block[0].start, block[-1].end + 1)):
                found.append(describe(path, block))
    if not found:
        return 0
    if mode in ("tree", "worktree"):
        print(f"comment-guard: {len(found)} comments in the {mode} are none of the kinds CONTRIBUTING.md keeps")
        print("\n".join(found))
        return 1
    print("comment-guard: refusing commit: it adds comments" if mode == "check"
          else f"comment-guard: {argv[2]}..{argv[3]} adds comments", file=sys.stderr)
    print("\n".join(found), file=sys.stderr)
    print("The rule is " + RULE, file=sys.stderr)
    print("Bypass with --no-verify only when the commit message says why.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

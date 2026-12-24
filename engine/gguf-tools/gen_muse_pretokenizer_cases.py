#!/usr/bin/env python3
import regex

PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

CASES = [
    "Hello world",
    "hello World HELLO WORLD",
    "HTTPServer HTTPSConnection XMLHttpRequest iPhone eBay",
    "don't DON'T Don't it's IT'S we're WE'RE I've I'VE I'm I'M you'll YOU'LL they'd THEY'D",
    "'s 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D",
    "rock'n'roll o'clock 'quoted' \"quoted\"",
    "1 12 123 1234 12345 1234567890 3.14159 1,000,000 2026-10-18 v2.0",
    " 123 abc456def 7th 1st 2nd",
    "日本語のテキスト 中文文本 한국어 텍스트",
    "Привет мир ПРИВЕТ МИР Ελληνικά ΕΛΛΗΝΙΚΆ",
    "café naïve résumé Ångström ÅNGSTRÖM",
    "é ä café ́abc x́̂y",
    "a - b -- c --- d... e!! f?? g: h; i, j.",
    "path/to/file.txt http://example.com/a/b/c ~/jucee-work/x",
    "x = y + z; if (a && b) { return 1; } // comment",
    "foo(bar, baz) [1, 2, 3] {\"k\": \"v\"}",
    "line one\nline two\r\nline three\n\nparagraph\r\n\r\nend",
    "trailing spaces   \nleading\n   indented\n\t\ttabbed",
    "   ",
    " ",
    "\n",
    "\n\n\n",
    "a  b   c    d",
    "a \n b\n  c  \n\nd",
    "emoji 😀 and 🚀🚀 and 👍🏽 and ✨",
    "mixedCASE123abc DEF456ghi",
    "<|start|>assistant to=self<|message|>",
    "< |start| > &amp; &lt;tag&gt;",
    "tab\tseparated\tvalues",
    "ßtraße STRASSE ǅemal ǆemal",
    "ﬁligree ﬀ ﬃ",
    "Ⅻ Ⅳ ① ② ³ ² ½",
    "a1b2c3 A1B2C3 1a2b3c",
    "end with digits 123",
    "end with space ",
    "end with newline\n",
    "x/ y// z///",
    "/leading slash",
    "a b　c",
    "!!!/\n!!!",
    "αβγ ΑΒΓ Αβγ αΒΓ",
    "İstanbul ıi IİiI",
]


def escape(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        else:
            out.append(ch)
    return "".join(out)


def main() -> None:
    pat = regex.compile(PATTERN, regex.V1)
    print("# input (C escapes: \\\\ \\t \\n \\r), a tab, the pieces' byte lengths; made by")
    print("# gguf-tools/gen_muse_pretokenizer_cases.py from the regex module", regex.__version__)
    for case in CASES:
        pieces = pat.findall(case)
        assert "".join(pieces) == case, case
        lengths = " ".join(str(len(p.encode("utf-8"))) for p in pieces)
        print(f"{escape(case)}\t{lengths}")


if __name__ == "__main__":
    main()

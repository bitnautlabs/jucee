#!/usr/bin/env python3
import sys

import tokenizers
from tokenizers import Tokenizer

CASES = [
    "Hello world",
    "The capital of France is Paris.",
    "don't DON'T it's we're I've 'sure 'quoted' \"quoted\"",
    "1 12 123 1234 12345 1234567890 3.14159 1,000,000 2026-10-18 v2.0",
    " 123 abc456def 7th 1st 2nd",
    "foo.bar_baz .com _start x.y.z",
    "path/to/file.txt http://example.com/a/b/c ~/models/x",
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
    "a  !  ?? ...\n!!\n\n",
    "\t!x",
    "end with space ",
    "end with digits 123",
    "<｜hy_start:6124c78e｜>user<｜hy_middle:6124c78e｜>hi<think:6124c78e></think:6124c78e>",
    "你好，世界",
    "abc你好",
    " 你好",
    "a  你",
    "你好abc 世界 123日本語!カタカナ",
    "カ・タ",
    "日本語・テスト",
    "ひらがな゛カナ",
    "ー長音ー",
    "x\x01\x02y",
    "\x01",
    "a\x01\x02",
    "\x01a",
    "a\x7fb\x1fc",
    "a\u200bb",
    "a\u200db",
    "\ufeffhello",
    "soft\u00adhyphen",
    "a\u00a0b",
    "a\u3000b",
    "x\u2003\u2003y",
    "a\u00a0\u00a0 b",
    "end\u00a0",
    "\u2028line\u2029",
    "a\x0bb\x0cc",
    "e\u0301x",
    "\u0301abc",
    " \u0301",
    "a\u0308\u0308b",
    "\u0915\u094d\u0937",
    "मानक हिन्दी",
    "。\n",
    "、\r\n\n次",
    "—\n\nx",
    "a  —b",
    " “quoted”",
    "x —y",
    "Hello—world",
    "“quoted”",
    "«guillemets» ¿qué? ¡sí!",
    "Ⅷ½²3",
    "①②③④⑤",
    "x²+y³",
    "١٢٣٤٥",
    "abc٣d",
    "２０２６年",
    "Привет世界hello",
    "αβγ123δ ΑΒΓ",
    "café naïve résumé Ångström",
    "emoji 😀 and 🚀🚀 and 👍🏽 and ✨",
    "👨‍👩‍👧 family",
    "한국어 텍스트",
    "ℌello ﬁligree",
    "$100 + 5% = €105 ≈ ¥",
    "a\u00a0—b",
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
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: gen_joyai_pretokenizer_cases.py TOKENIZER_JSON")
    pre = Tokenizer.from_file(sys.argv[1]).pre_tokenizer
    print("# input (C escapes: \\\\ \\t \\n \\r \\xHH), a tab, the pieces' byte lengths; made by")
    print("# gguf-tools/gen_joyai_pretokenizer_cases.py from tencent/Hy4-flash tokenizer.json's")
    print("# pre_tokenizer (the joyai-llm/deepseek-v3/hy_v4 regex), tokenizers", tokenizers.__version__)
    for case in CASES:
        at = 0
        lengths = []
        for _, (start, end) in pre.pre_tokenize_str(case):
            assert start == at, case
            lengths.append(str(len(case[start:end].encode("utf-8"))))
            at = end
        assert at == len(case), case
        print(f"{escape(case)}\t{' '.join(lengths)}")


if __name__ == "__main__":
    main()

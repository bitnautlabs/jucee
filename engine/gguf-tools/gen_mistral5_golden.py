#!/usr/bin/env python3
import argparse
import json
import random
import re
from pathlib import Path

import jinja2
import regex
from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest, ReasoningEffort
from mistral_common.protocol.instruct.tool_calls import (
    Function,
    FunctionCall,
    Tool,
    ToolCall,
)
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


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


PRETOKENIZER_CASES = [
    "Hello world",
    "Hello Hello HELLO hEllo HELLo",
    "HELLOworld hellOWORLD",
    "HTTPServer XMLHttpRequest iPhone eBay",
    "A\u00aaA \u00aaA A\u00aa \u00aa",
    "\u0301A \u0301 A\u0301b \u0301abc \u0301",
    "e\u0301x a\u0308\u0308b caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00c5ngstr\u00f6m",
    "\u01c5abc \u01c5 \u01c4abc \u01c4 \u01c6abc \u01c6",
    "don't DON'T Don't it's IT'S we're WE'RE I've I'VE I'm I'M you'll YOU'LL they'd THEY'D",
    "rock'n'roll o'clock 'quoted' \"quoted\"",
    "1 12 123 1234 12345 1234567890 3.14159 1,000,000 2026-10-18 v2.0",
    "123456789012345678901234567890",
    "a1234567b 1a 12a 123a 1234a 12345a",
    "\u0661\u0662\u0663\u0664\u0665 \u0661\u0662\u0663\u0664 \u0661\u0662\u0663 \u0661\u0662 \u0661",
    "\u2460\u2461\u2462\u2463\u2464 \u2167\u00bd\u00b2 3 x\u00b2+y\u00b3",
    " 123 abc456def 7th 1st 2nd",
    "   ",
    " ",
    "  x",
    "x  ",
    "x  y",
    "a  b   c    d",
    "\t\tx",
    "\tx\ty",
    "a\tb\tc",
    "\n",
    "\n\n\n",
    " \n",
    "\n ",
    "\n  ",
    "  \n",
    "a \n b\n  c  \n\nd",
    "line one\nline two\r\nline three\n\nparagraph\r\n\r\nend",
    "trailing spaces   \nleading\n   indented\n\t\ttabbed",
    "a\u00a0b a\u3000b x\u2003\u2003y end\u00a0",
    "a\u00a0\u00a0 b a\u2028line\u2029 a\x0bb\x0cc a\x85b",
    " \u0301",
    "a\u200bb a\u200db \ufeffhello soft\u00adhyphen",
    "emoji \U0001f600 and \U0001f680\U0001f680 and \U0001f44d\U0001f3fd and \u2728",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467 family",
    "\u4f60\u597d\uff0c\u4e16\u754c abc\u4f60\u597d \u4f60\u597dabc \u4e16\u754c 123\u65e5\u672c\u8a9e!\u30ab\u30bf\u30ab\u30ca",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8 \u4e2d\u6587\u6587\u672c \ud55c\uad6d\uc5b4 \ud14d\uc2a4\ud2b8",
    "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440 \u041f\u0420\u0418\u0412\u0415\u0422 \u041c\u0418\u0420 \u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u0395\u039b\u039b\u0397\u039d\u0399\u039a\u0391",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0661\u0662\u0663",
    "\u092e\u093e\u0928\u0915 \u0939\u093f\u0928\u094d\u0926\u0940 \u0915\u094d\u0937 \u0924\u094d\u0930",
    "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd \u03b1\u03b2\u03b3\u03b4",
    "x = y + z; if (a && b) { return 1; } // comment",
    "foo(bar, baz) [1, 2, 3] {\"k\": \"v\"}",
    "path/to/file.txt http://example.com/a/b/c ~/models/x",
    "!//\n\n?\r\n/",
    ".\u3002\n\uff0c\u3001\r\n\n\u6b21",
    "\u2014\n\nx a  \u2014b \u201cquoted\u201d",
    "Hello\u2014world \u00abguillemets\u00bb \u00bfqu\u00e9? \u00a1s\u00ed!",
    "\u00abguillemets\u00bb \u2018single\u2019 \u201cdouble\u201d",
    "x\x01\x02y \x01 a\x01\x02 \x01a a\x7fb\x1fc",
    "<\u2032hy_start:6124c78e\u2032>user<\u2032hy_middle:6124c78e\u2032>hi",
    "[INST]hello[/INST][THINK]x[/THINK]</s>",
    "\U0001f9d1\u200d\U0001f4bb \U0001f1fa\U0001f1f8 \U0001f3f3\ufe0f\u200d\U0001f308",
    "",
]


def pretokenizer_lines(tk) -> list[str]:
    pat = regex.compile(tk._model._pat_str)
    lines = [
        "# input (C escapes: \\\\ \\t \\n \\r \\xHH), a tab, the pieces' byte lengths; made by",
        "# gguf-tools/gen_mistral5_golden.py from the Mistral 5 Tekken n4-v6 config.pattern,",
        f"# regex {regex.__version__}",
    ]
    cases = list(PRETOKENIZER_CASES)
    rng = random.Random(20261217)
    alphabet = list("aAbBzZ09 .,'!?/\t\n\r") + [
        "\u0301", "\u00aa", "\u00b5", "\u0130", "\u0131", "\u01c5", "\u2160",
        "\u00bd", "\u0661", "\u3000", "\u00a0", "\u2003", "\u200b", "\u2028",
        "\u2029", "\x85", "\x0b", "\x0c", "\u4f60", "\u65e5", "\u30ab",
        "\u3042", "\u00e9", "\u00df", "\u03a9", "\u0436", "\u2460", "\u00b2",
        "\u00bd", "\U0001f600", "\ufeff", "\u200d",
    ]
    for _ in range(48):
        cases.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 18))))
    for case in cases:
        at = 0
        lengths = []
        for m in pat.finditer(case):
            if m.start() != at:
                raise SystemExit(f"pre-tokenizer skipped text: {case!r}")
            lengths.append(str(len(m.group().encode("utf-8"))))
            at = m.end()
        if at != len(case):
            raise SystemExit(f"pre-tokenizer did not cover text: {case!r}")
        lines.append(f"{escape(case)}\t{' '.join(lengths)}")
    return lines


TOKENIZER_CASES = [
    "Hello world",
    "Hello, world!",
    " hello",
    "hello ",
    "a",
    "abc",
    "hello hello hello",
    "HelloWorld",
    "HELLO",
    "The capital of France is Paris.",
    "def f(x: int) -> int:\n    return x + 1\n",
    "    indented",
    "1 12 123 1234 12345 1234567890",
    "3.14159 1,000,000 2026-10-18 v2.0",
    "x = y + z; if (a && b) { return 1; } // comment",
    "foo(bar, baz) [1, 2, 3] {\"k\": \"v\"}",
    "path/to/file.txt http://example.com/a/b/c ~/models/x",
    "line one\nline two\r\nline three\n\nparagraph\r\n\r\nend",
    "trailing spaces   \nleading\n   indented\n\t\ttabbed",
    "   ",
    " ",
    "\n\n\n",
    "\t\tx",
    "caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00c5ngstr\u00f6m",
    "e\u0301 x a\u0308\u0308b",
    "\u4f60\u597d\uff0c\u4e16\u754c",
    "\u4f60\u597d\u4e16\u754c",
    "abc\u4f60\u597d",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8",
    "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
    "\u092e\u093e\u0928\u0915 \u0939\u093f\u0928\u094d\u0926\u0940",
    "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341",
    "\u0661\u0662\u0663\u0664 \u2460\u2461\u2462 \u2160\u00bd\u00b2",
    "emoji \U0001f600 and \U0001f680\U0001f680 and \U0001f44d\U0001f3fd",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467 family",
    "a\u00a0b a\u3000b x\u2003\u2003y end\u00a0",
    "\ufeffhello soft\u00adhyphen",
    "x\x01\x02y \x01a a\x7fb\x1fc",
    "[INST]not a special token[/INST]",
    "<s>also not bos</s>",
    "[TOOL_CALLS]name[ARGS]{\"a\": 1}",
    "[THINK]reasoning[/THINK]answer",
    "one two three four five six seven eight nine ten",
    "The quick brown fox jumps over the lazy dog. 0123456789 abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "\u00abguillemets\u00bb \u00bfqu\u00e9? \u00a1s\u00ed! \u201cquoted\u201d",
    "alpha beta\ngamma delta\r\nepsilon",
]


def tokenizer_lines(tk) -> list[str]:
    lines = [
        "# input (C escapes: \\\\ \\t \\n \\r \\xHH), a tab, comma separated token ids; made by",
        "# gguf-tools/gen_mistral5_golden.py from the n4-v6 tekken.json vocab; ids are",
        "# Tekkenizer.encode(text, bos=False, eos=False)",
    ]
    for case in TOKENIZER_CASES:
        ids = tk.encode(case, bos=False, eos=False)
        lines.append(f"{escape(case)}\t{','.join(str(x) for x in ids)}")
    return lines


def make_environment(template: str):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(Exception(message))
    return env.from_string(template)


SPECIALS = None
SPECIAL_RE = None


def prepare_specials(tekken: dict) -> None:
    global SPECIALS, SPECIAL_RE
    SPECIALS = {t["token_str"]: t["rank"] for t in tekken["special_tokens"]}
    words = sorted(SPECIALS, key=len, reverse=True)
    SPECIAL_RE = re.compile("|".join(re.escape(w) for w in words))


def encode_rendered(tk, text: str) -> list[int]:
    ids = []
    at = 0
    for m in SPECIAL_RE.finditer(text):
        if m.start() > at:
            ids.extend(tk.encode(text[at:m.start()], bos=False, eos=False))
        ids.append(SPECIALS[m.group()])
        at = m.end()
    if at < len(text):
        ids.extend(tk.encode(text[at:], bos=False, eos=False))
    return ids


def chat_cases(tk, template: str):
    tpl = make_environment(template)
    lines = [
        "# chat prompt goldens made by gguf-tools/gen_mistral5_golden.py; prompt:",
        "#   prompt<TAB>effort<TAB>system<TAB>user<TAB>ids",
        "#   conversation<TAB>effort<TAB>escaped records separated by \\x1e<TAB>ids",
        "#   rendered<TAB>escaped text<TAB>ids",
        "#   sysrendered<TAB>effort<TAB>escaped rendered<TAB>ids",
    ]
    system = ""
    prompt = "Hello"
    expected = encode_rendered(tk, tpl.render(
        messages=[{"role": "user", "content": prompt}], bos_token="<s>", eos_token="</s>",
        reasoning_effort="high"))
    lines.append(f"prompt\t{escape('high')}\t{escape(system)}\t{escape(prompt)}\t{','.join(map(str, expected))}")

    system = "Be helpful."
    prompt = "Hi"
    expected = encode_rendered(tk, tpl.render(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        bos_token="<s>", eos_token="</s>", reasoning_effort="low"))
    lines.append(f"prompt\t{escape('low')}\t{escape(system)}\t{escape(prompt)}\t{','.join(map(str, expected))}")

    system = "\u0422\u044b \u2014 \u043f\u043e\u043b\u0435\u0437\u043d\u044b\u0439 \u0430\u0441\u0441\u0438\u0441\u0442\u0435\u043d\u0442."
    prompt = "2+2 = ?\nR\u00e9ponse en fran\u00e7ais, s'il te pla\u00eet."
    expected = encode_rendered(tk, tpl.render(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        bos_token="<s>", eos_token="</s>", reasoning_effort="max"))
    lines.append(f"prompt\t{escape('max')}\t{escape(system)}\t{escape(prompt)}\t{','.join(map(str, expected))}")

    def add_conversation(name: str, effort: str, messages: list) -> None:
        rendered = tpl.render(messages=messages, bos_token="<s>", eos_token="</s>",
                              reasoning_effort=effort)
        records = []
        for m in messages:
            content = m["content"]
            if isinstance(content, list):
                parts = []
                for block in content:
                    if block["type"] == "thinking":
                        parts.append("[THINK]" + block["thinking"] + "[/THINK]")
                    else:
                        parts.append(block["text"])
                content = "".join(parts)
            records.append(m["role"] + "\t" + content)
        spec = "\x1e".join(records)
        ids = encode_rendered(tk, rendered)
        lines.append(
            f"conversation\t{escape(effort)}\t{escape(spec)}\t{','.join(map(str, ids))}")

    add_conversation("thinking", "high", [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "2+2 = 4"},
            {"type": "text", "text": "The answer is 4."},
        ]},
        {"role": "user", "content": "And 3+3?"},
    ])
    add_conversation("closed", "high", [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Bye"},
    ])
    add_conversation("system-multi", "low", [
        {"role": "system", "content": "Be terse."},
        {"role": "system", "content": "Answer in English."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "Next"},
    ])
    add_conversation("tools", "max", [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"},
        {"role": "tool", "content": "sunny"},
        {"role": "user", "content": "Thanks"},
    ])

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    rendered = tpl.render(
        messages=[
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"},
            {"role": "tool", "content": "sunny"},
            {"role": "user", "content": "Thanks"},
        ],
        tools=tools, bos_token="<s>", eos_token="</s>", reasoning_effort="high")
    ids = encode_rendered(tk, rendered)
    lines.append(f"rendered\t{escape(rendered)}\t{','.join(map(str, ids))}")

    rendered = "You are a coding agent with a read tool."
    expected = encode_rendered(tk, tpl.render(
        messages=[{"role": "system", "content": rendered}, {"role": "user", "content": "Hi"}],
        bos_token="<s>", eos_token="</s>", reasoning_effort="high"))
    lines.append(f"sysrendered\t{escape('high')}\t{escape(rendered)}\t{','.join(map(str, expected))}")
    return lines


def validate_mistral_common(t: MistralTokenizer, tk, template: str) -> None:
    tpl = make_environment(template)
    cases = [
        ("high", [{"role": "user", "content": "Hello"}],
         [UserMessage(content="Hello")]),
        ("low", [{"role": "system", "content": "Be helpful."},
                 {"role": "user", "content": "Hi"}],
         [SystemMessage(content="Be helpful."), UserMessage(content="Hi")]),
        ("high", [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "2+2 = 4"},
                {"type": "text", "text": "The answer is 4."},
            ]},
            {"role": "user", "content": "And 3+3?"},
        ], [
            UserMessage(content="What is 2+2?"),
            AssistantMessage(content=[ThinkChunk(thinking="2+2 = 4"),
                                      TextChunk(text="The answer is 4.")]),
            UserMessage(content="And 3+3?"),
        ]),
        ("high", [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Bye"},
        ], [
            UserMessage(content="Hi"),
            AssistantMessage(content="Hello!"),
            UserMessage(content="Bye"),
        ]),
        ("max", [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"},
            {"role": "tool", "content": "sunny"},
            {"role": "user", "content": "Thanks"},
        ], [
            UserMessage(content="Weather in Paris?"),
            AssistantMessage(tool_calls=[ToolCall(
                id="123456789",
                function=FunctionCall(name="get_weather", arguments='{"city": "Paris"}'))]),
            ToolMessage(content="sunny", tool_call_id="123456789"),
            UserMessage(content="Thanks"),
        ]),
    ]
    for effort, messages, structured in cases:
        req = ChatCompletionRequest(
            messages=structured, reasoning_effort=getattr(ReasoningEffort, effort))
        want = list(t.encode_chat_completion(req).tokens)
        text = tpl.render(messages=messages, bos_token="<s>", eos_token="</s>",
                          reasoning_effort=effort)
        got = encode_rendered(tk, text)
        if want != got:
            raise SystemExit(f"mistral-common and the template disagree for {messages!r}")
    thinking_req = ChatCompletionRequest(
        messages=cases[2][2], reasoning_effort=getattr(ReasoningEffort, cases[2][0]))
    thinking = t.instruct_tokenizer.tokenizer.decode(
        t.encode_chat_completion(thinking_req).tokens,
        special_token_policy=SpecialTokenPolicy.KEEP)
    if thinking != (
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
            "[INST]What is 2+2?[/INST][THINK]2+2 = 4[/THINK]The answer is 4.</s>"
            "[INST]And 3+3?[/INST]"):
        raise SystemExit("mistral-common thinking conversation text drifted")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tekken", required=True)
    parser.add_argument("--template", default=str(Path(__file__).with_name("mistral5_chat_template.jinja")))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "tests"))
    args = parser.parse_args()

    with open(args.tekken, encoding="utf-8") as f:
        tekken = json.load(f)
    t = MistralTokenizer.from_file(args.tekken)
    tk = t.instruct_tokenizer.tokenizer
    prepare_specials(tekken)
    template = Path(args.template).read_text(encoding="utf-8")
    validate_mistral_common(t, tk, template)
    out = Path(args.out_dir)

    (out / "mistral5_pretokenizer_cases.txt").write_text(
        "\n".join(pretokenizer_lines(tk)) + "\n", encoding="utf-8")
    (out / "mistral5_tokenizer_cases.txt").write_text(
        "\n".join(tokenizer_lines(tk)) + "\n", encoding="utf-8")
    chat = chat_cases(tk, template)
    (out / "mistral5_chat_cases.txt").write_text("\n".join(chat) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

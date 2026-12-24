#!/usr/bin/env python3
import argparse
import bisect
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

QWEN_ADDED = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
    "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
    "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
    "<think>", "</think>",
]

QWEN_CORPUS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "def add(a, b):\n    return a + b\n",
    "import numpy as np\nx = np.arange(10)\n",
    "Qwen3.5 is a language model.",
    "I'm here; don't worry. We've been there.",
    "3.14159 * 2 = 6.28318",
    "na\u00efve caf\u00e9 \u2014 r\u00e9sum\u00e9",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u4f60\u597d\uff0c\u4e16\u754c",
    "\u4eca\u65e5\u7684\u5929\u6c14\u771f\u597d\u554a\uff0c\u6211\u4eec\u51fa\u53bb\u6563\u6b65\u5427\u3002",
    "a\tb\tc\n\n\nend",
    "  leading spaces and  interior   spaces  ",
    "x = 'a,b,c'; print(x)",
    "one\ttwo\tthree",
    "A\u0301 combining mark test",
    "caf\u00e9 au lait \u2014 d\u00e9j\u00e0 vu",
]

QWEN_RENDERED = [
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are helpful<|im_end|>\n",
    "<tool_call>\n<function=add>\n</function>\n</tool_call>",
    "<|im_start|>assistant\n<think>thinking<|im_end|>\n",
]

HY4_TAG = ":6124c78e"
HY4_HF_TAG = ":opensource"

HY4_CORPUS = [
    "7 42 123 1234 12345 3.14159 -0.5e10 1,000,000",
    "2026\u5e7411\u670821\u65e5 \u5171 365 \u5929",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01\u4eca\u5929\u5929\u6c14\u600e\u4e48\u6837\uff1f",
    "\u300c\u6625\u7720\u4e0d\u89c9\u6653\u300d\uff1a\u5904\u5904\u95fb\u557c\u9e1f\u3002\uff08\u5b5f\u6d69\u7136\uff09",
    "\u8fd9\u662f\u4e00\u4e2a\u4f8b\u5b50\uff1b\u90a3\u662f\u53e6\u4e00\u4e2a\u3001\u8fd8\u6709\u7b2c\u4e09\u4e2a\u2026\u2026",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3001\u30ab\u30bf\u30ab\u30ca\u3068\u3072\u3089\u304c\u306a\u3002",
    "abc\u4f60\u597ddef\u4e16\u754c x\u4e2d\u6587y a  \u4f60\u597d",
    "\uff12\uff10\uff12\uff16\u5e74\uff11\uff11\u6708\uff12\uff11\u65e5\uff0c\uff21\uff22\uff23\u6587\u5b57",
    "I'm here; don't worry. We've been there, they'll see, you'd know, it's 'quoted'.",
    "  leading spaces and  interior   spaces  ",
    "a\tb\t\tc\n\n\nend\r\n\r\nline\n \n\t\n",
    "    indented\n\tTabbed\n        deeper",
    "Hello, world!!! ... ??? (a) [b] {c} <d> @#$%^&*_+=|\\/~`",
    "\u00a9 \u00ae \u2122 \u20ac100 \u00a5200 \u00a33 \u2192 \u2264 \u2265 \u00b1 \u221e \U0001f600 \U0001f680",
    "na\u00efve caf\u00e9 \u2014 r\u00e9sum\u00e9, \u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440, \u0645\u0631\u062d\u0628\u0627, \u05e9\u05dc\u05d5\u05dd",
    "HY4\u6a21\u578b supports English\u548c\u4e2d\u6587\u6df7\u5408 text\uff0cversion 2.0\u7248\u672c\u3002",
    "\ud55c\uad6d\uc5b4 \u0939\u093f\u0928\u094d\u0926\u0940 \u0e44\u0e17\u0e22 \u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac mixed\u6df7\u5408\u30c6\u30b9\u30c8",
    "https://huggingface.co/tencent/Hy4-flash/resolve/main/tokenizer.json?download=true#L12",
    "mailto:dev@example.com and ftp://files.example.org:21/pub/a_b-c.tar.gz",
    "def add(a, b):\n    return a + b\n",
    "for (int i = 0; i < n; ++i) { sum += v[i] * 2; }",
    "const re = /^[a-z]+$/gi; if (x !== null && y >= 3) return `${x}`;",
    "A\u0301 combining mark test",
]

HY4_RENDERED = [
    "<\uff5chy_start" + HY4_TAG + "\uff5c>system<\uff5chy_middle" + HY4_TAG + "\uff5c>Be terse."
    "<\uff5creasoning_mode" + HY4_TAG + "\uff5c>reasoning_effort:high<\uff5chy_end" + HY4_TAG + "\uff5c>"
    "<\uff5chy_start" + HY4_TAG + "\uff5c>user<\uff5chy_middle" + HY4_TAG + "\uff5c>\u4f60\u597d\uff01<\uff5chy_end" + HY4_TAG + "\uff5c>"
    "<\uff5chy_start" + HY4_TAG + "\uff5c>assistant<\uff5chy_middle" + HY4_TAG + "\uff5c><think" + HY4_TAG + ">",
    "<think" + HY4_TAG + ">plan it</think" + HY4_TAG + ">Hello<\uff5chy_end" + HY4_TAG + "\uff5c><\uff5chy_EOT\uff5c>",
    "<tool_calls" + HY4_TAG + "><tool_call" + HY4_TAG + ">add<arg_key" + HY4_TAG + ">a</arg_key" + HY4_TAG + ">"
    "<arg_value" + HY4_TAG + ">1</arg_value" + HY4_TAG + "></tool_call" + HY4_TAG + "></tool_calls" + HY4_TAG + ">",
    "<tool_response" + HY4_TAG + ">{\"sum\": 3}</tool_response" + HY4_TAG + ">",
    "see <\uff5chy_image\u2581start" + HY4_TAG + "\uff5c><\uff5chy_image\u2581pad" + HY4_TAG + "\uff5c>"
    "<\uff5chy_image\u2581pad" + HY4_TAG + "\uff5c><\uff5chy_image\u2581newline" + HY4_TAG + "\uff5c>"
    "<\uff5chy_image\u2581end" + HY4_TAG + "\uff5c> here",
    "<\uff5chy_video\u2581start" + HY4_TAG + "\uff5c><\uff5chy_video\u2581pad" + HY4_TAG + "\uff5c><\uff5chy_video\u2581end" + HY4_TAG + "\uff5c>",
    "<\uff5chy_fim\u2581begin\uff5c>a<\uff5chy_fim\u2581hole\uff5c>b<\uff5chy_fim\u2581end\uff5c><\uff5chy_pad" + HY4_TAG + "\uff5c>",
    "<\uff5chy_start" + HY4_TAG + "\uff5c>",
    "<think" + HY4_TAG + ">",
    "<tool_calls" + HY4_TAG + ">",
    "<\uff5chy_image\u2581pad" + HY4_TAG + "\uff5c>",
    "<\uff5chy_start:6124c78f\uff5c> <\uff5chy_start" + HY4_HF_TAG + "\uff5c> <|hy_start" + HY4_TAG + "|>",
    "<think" + HY4_TAG + " <think:6124c78> < think" + HY4_TAG + "> <THINK" + HY4_TAG + "> <think" + HY4_HF_TAG + ">",
    "<tool_call" + HY4_TAG + "s> <tool_calls" + HY4_TAG + "\uff1e <tool_callz" + HY4_TAG + ">",
    "<\uff5chy_image start" + HY4_TAG + "\uff5c> <\uff5chy_image\u2581pad" + HY4_TAG + "|> \uff5chy_image\u2581pad" + HY4_TAG + "\uff5c>",
    "<\uff5chy_place\u2581holder\u2581no\u2581799\uff5c>a<\uff5chy_place\u2581holder\u2581no\u2581120006\uff5c>"
    "b<\uff5chy_place\u2581holder\u2581no\u2581814\uff5c>c",
]


def qwen_reference(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def hy4_reference(path):
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    spec = json.loads(path.read_text(encoding="utf-8"))
    for added in spec["added_tokens"]:
        added["content"] = added["content"].replace(HY4_HF_TAG, HY4_TAG)
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(spec)))


def hy4_added(tok):
    vocab = tok.get_added_vocab()
    added = sorted(vocab, key=vocab.get)
    fixture = (ROOT / "tests" / "hy4_marker_texts.txt").read_text(encoding="utf-8").splitlines()
    if fixture != added:
        print("FAIL: tests/hy4_marker_texts.txt is not the reference's added tokens in id order")
        sys.exit(1)
    return added


CASES = {
    "qwen": {
        "model": "gguf/Qwen3.5-0.8B-Q4_K_M.gguf",
        "reference": "gguf-tools/data/qwen35-08b",
        "load": qwen_reference,
        "added": lambda tok: QWEN_ADDED,
        "corpus": QWEN_CORPUS,
        "rendered": QWEN_RENDERED,
        "snap_offsets": False,
    },
    "hy4": {
        "model": None,
        "reference": None,
        "load": hy4_reference,
        "added": hy4_added,
        "corpus": HY4_CORPUS,
        "rendered": HY4_RENDERED,
        "snap_offsets": True,
    },
}


def char_to_byte_map(s):
    m = [0] * (len(s) + 1)
    b = 0
    for i, ch in enumerate(s):
        m[i] = b
        b += len(ch.encode("utf-8"))
    m[len(s)] = b
    return m


def check(tok, bin_path, model, text, rendered, snap_offsets):
    text = unicodedata.normalize("NFC", text)
    hf = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    hf_ids = [int(i) for i in hf["input_ids"]]
    cm = char_to_byte_map(text)
    hf_off = [(cm[a], cm[b]) for a, b in hf["offset_mapping"]]
    hf_text = text

    cmd = [str(bin_path), str(model)]
    if rendered:
        cmd.append("--rendered")
    cmd.append(text)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"FAIL (native crashed): {text!r}\n{proc.stderr}", file=sys.stderr)
        return False
    native = json.loads(proc.stdout)
    nat_ids = native["ids"]
    nat_off = list(zip(native["starts"], native["ends"]))
    nat_decoded = native["decoded"]

    ok_ids = nat_ids == hf_ids
    if snap_offsets:
        nat_off_chars = [(cm[bisect.bisect_right(cm, a) - 1], cm[bisect.bisect_left(cm, b)]) for a, b in nat_off]
    else:
        nat_off_chars = nat_off
    ok_off = nat_off_chars == hf_off
    ok_rt = nat_decoded == hf_text
    ok_contig = all(nat_off[i][0] == nat_off[i - 1][1] for i in range(1, len(nat_off))) \
        and nat_off[0][0] == 0 and nat_off[-1][1] == len(hf_text.encode("utf-8"))
    ok = ok_ids and ok_off and ok_rt and ok_contig
    if not ok:
        print(f"FAIL: {text!r}")
        if not ok_ids:
            print(f"  ids   hf={hf_ids}\n        nat={nat_ids}")
        if not ok_off:
            print(f"  off   hf={hf_off}\n        nat={nat_off}")
        if not ok_rt:
            print(f"  roundtrip hf={hf_text!r}\n        nat={nat_decoded!r}")
        if not ok_contig:
            print(f"  contiguity violation: {nat_off} vs len {len(hf_text.encode('utf-8'))}")
    else:
        print(f"ok: {text[:40]!r}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES), default="qwen")
    ap.add_argument("model", nargs="?")
    ap.add_argument("reference", nargs="?")
    args = ap.parse_args()

    case = CASES[args.case]
    model_arg = args.model or case["model"]
    ref_arg = args.reference or case["reference"]
    if not model_arg or not ref_arg:
        print(f"ERROR: --case {args.case} needs the model and the reference tokenizer paths", file=sys.stderr)
        return 2
    model = ROOT / Path(model_arg).expanduser()
    ref = ROOT / Path(ref_arg).expanduser()

    tok = case["load"](ref)
    if getattr(tok, "_tokenizer", None) is None:
        print("ERROR: reference has no fast tokenizer", file=sys.stderr)
        return 2
    added = case["added"](tok)

    bin_path = ROOT / "tests" / "test_qwen_tokenizer"
    if not bin_path.exists():
        print("ERROR: build tests/test_qwen_tokenizer first", file=sys.stderr)
        return 2

    failures = 0
    total = 0
    for text in case["corpus"]:
        total += 1
        if not check(tok, bin_path, model, text, any(a in text for a in added), case["snap_offsets"]):
            failures += 1
    for text in case["rendered"]:
        total += 1
        if not check(tok, bin_path, model, text, True, case["snap_offsets"]):
            failures += 1

    print(f"\n{'PASS' if failures == 0 else 'FAIL'} ({total - failures}/{total})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

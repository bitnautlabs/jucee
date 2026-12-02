#!/usr/bin/env python3

import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "gguf-tools"))
import gguf_header as g  # noqa: E402

SHARD = os.environ.get("DS4_MUSE_SHARD", "")
TOOL = os.path.join(HERE, "test_muse_tokenizer")
DATE = "2026-10-18"
PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

TEXTS = [
    "Hello world",
    "HTTPServer iPhone don't DON'T 1234567 3.14 path/to/file ~/x",
    "日本語のテキスト Привет мир café é",
    "line one\nline two\r\n\n   indented\t\ttabbed   \n",
    "x = y + z; if (a && b) { return 1; } // comment",
    "emoji 😀🚀 and 👍🏽 ✨ end",
    "<|start|>assistant to=self<|message|>not a marker when typed",
]


def header(path):
    with open(path, "rb") as f:
        r = g.Reader(f)
        assert f.read(4) == b"GGUF"
        r.u("I"); r.u("Q"); nkv = r.u("Q")
        kv = {}
        for _ in range(nkv):
            k = r.string(); t = r.u("I"); kv[k] = r.full_value(t)
    return kv


def build_tokenizer(kv, specials=True):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, Regex, AddedToken
    from transformers import PreTrainedTokenizerFast
    tokens = kv["tokenizer.ggml.tokens"]
    types = kv["tokenizer.ggml.token_type"]
    vocab = {t: i for i, t in enumerate(tokens)}
    merges = [tuple(m.split(" ", 1)) for m in kv["tokenizer.ggml.merges"]]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    if specials:
        tok.add_special_tokens([AddedToken(tokens[i], special=True, normalized=False)
                                for i, ty in enumerate(types) if ty in (3, 4)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, chat_template=kv["tokenizer.chat_template"],
                                   bos_token=tokens[kv["tokenizer.ggml.bos_token_id"]],
                                   eos_token=tokens[kv["tokenizer.ggml.eos_token_id"]])
    return fast


def engine(mode, text, system=None):
    args = [TOOL, "--shard", SHARD, "--mode", mode]
    if system is not None:
        args.append(system)
    env = dict(os.environ, DS4_MUSE_CURRENT_DATE=DATE)
    p = subprocess.run(args, input=text, text=True, capture_output=True, env=env)
    assert p.returncode == 0, p.stderr
    return [int(x) for x in p.stdout.split()]


@unittest.skipUnless(SHARD and os.path.exists(SHARD), "DS4_MUSE_SHARD names no first shard")
@unittest.skipUnless(os.path.exists(TOOL), "build tests/test_muse_tokenizer first")
class MuseChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kv = header(SHARD)
        cls.tok = build_tokenizer(cls.kv)
        cls.plain = build_tokenizer(cls.kv, specials=False)

    def test_plain_text_tokens_match_the_tables(self):
        for text in TEXTS:
            with self.subTest(text=text):
                want = self.plain.encode(text, add_special_tokens=False)
                self.assertEqual(engine("text", text), want)

    def test_rendered_transcript_splits_on_the_markers(self):
        transcript = ("<|start|>user<|message|>Hi there<|eot|>"
                      "<|start|>assistant to=self<|message|>thinking…<|eom|>"
                      "<|start|>assistant to=user<|message|>Hello!<|eot|>")
        want = self.tok.encode(transcript, add_special_tokens=False)
        self.assertEqual(engine("rendered", transcript), want)

    def apply(self, messages):
        out = self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=False, current_date=DATE)
        return list(out["input_ids"]) if isinstance(out, dict) else list(out)

    def test_prompt_matches_the_template(self):
        for system, prompt in [("", "What is 2+2?"), ("Be terse. Reasoning effort: none of your business.", "Hi"),
                               ("Reasoning strength: 32.", "Carry on"), ("", "a <|eot|> typed by the user")]:
            with self.subTest(system=system, prompt=prompt):
                messages = ([{"role": "system", "content": system}] if system else []) + \
                           [{"role": "user", "content": prompt}]
                self.assertEqual(engine("prompt", prompt, system), self.apply(messages))

    def test_conversation_matches_the_template_turn_by_turn(self):
        messages = [{"role": "user", "content": "First question?"},
                    {"role": "assistant", "content": "First answer."},
                    {"role": "user", "content": "Second\nquestion"}]
        want = self.apply(messages)
        lines = "\n".join(f"{m['role']}\t{m['content'].replace(chr(10), '\\n')}" for m in messages)
        self.assertEqual(engine("conversation", lines + "\n"), want)

    def test_a_system_turn_after_the_block_is_its_own_turn(self):
        messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
        want = self.apply([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}])
        lines = "system\tBe brief.\nuser\tHi\n"
        got = engine("conversation", lines)
        turn = self.tok.encode("<|start|>system<|message|>Be brief.<|eot|>", add_special_tokens=False)
        self.assertTrue(any(got[i:i + len(turn)] == turn for i in range(len(got))))
        self.assertEqual(got[-len(want[-3:]):], want[-3:])


if __name__ == "__main__":
    unittest.main()

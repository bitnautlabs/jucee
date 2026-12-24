#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DS4 = os.path.normpath(os.path.join(HERE, "..", "engine"))
QUALITY = os.path.join(DS4, "gguf-tools", "quality-testing")
ROWS = "https://datasets-server.huggingface.co/rows"
SEED = 20261013
LETTERS = "ABCDEFGHIJKLMNOP"

SETS = [
    ("mmlu", "MMLU", "cais/mmlu", "all", "test", 1140),
    ("arc", "ARC-Challenge", "allenai/ai2_arc", "ARC-Challenge", "test", 0),
    ("hellaswag", "HellaSwag", "Rowan/hellaswag", "default", "validation", 1000),
    ("truthfulqa", "TruthfulQA", "truthfulqa/truthful_qa", "multiple_choice", "validation", 0),
    ("winogrande", "Winogrande", "allenai/winogrande", "winogrande_xl", "validation", 0),
    ("gsm8k", "GSM8K", "openai/gsm8k", "main", "test", 0),
]

V41_COLLECTIONS = ["deepseek-v4.1-flash-1214"]

SCORE_SETS = [
    ("v41-official", "V4.1 Flash official", "deepseek41", V41_COLLECTIONS, None),
    ("glm53-official", "GLM-5.3 Flash official", "glm5-next",
     ["data/glm53-flash-openrouter-zai-fp8-100"], None),
    ("qwen38-official", "Qwen3.8 Flash official", "qwen4exp", ["data/qwen38-flash-alibaba-100"], None),
    ("muse-official", "Muse Spark official", "muse-spark", ["data/muse-spark-llamacpp-ud-iq2xxs-100"],
     {"reasoning_effort": "high", "score_prompt_date": "2026-10-19"}),
    ("v4-official", "V4 Flash official", "deepseek4", ["data/flash-vision-exp-openrouter-novita-100"], None),
    ("hy4-official", "HY4 Flash official", "hy_v4_flash", ["data/hy4-flash-llamacpp-q4km-108"], None),
    ("ergo-official", "Amazon Ergo official", "ergo", ["data/ergo-q2-jucee-100"], None),
    ("mistral5-official", "Mistral 5 Nano official", "mistral5",
     ["data/mistral5-nano-llamacpp-mxfp4-100"], None),
]

SCORE_HEAD = "## Score sets"

MANIFEST_HEAD = "# id\tlabel\tkind\tquestions\tfile\tarch\tcontext"
CODE_TAG = "v3.13.0"
CODE_RAW = "https://raw.githubusercontent.com/python/cpython/" + CODE_TAG + "/"
CODE_FILES = [
    "Lib/argparse.py", "Lib/ast.py", "Lib/bisect.py", "Lib/calendar.py", "Lib/collections/__init__.py",
    "Lib/configparser.py", "Lib/contextlib.py", "Lib/csv.py", "Lib/dataclasses.py", "Lib/difflib.py",
    "Lib/enum.py", "Lib/fractions.py", "Lib/functools.py", "Lib/heapq.py", "Lib/inspect.py",
    "Lib/json/decoder.py", "Lib/json/encoder.py", "Lib/logging/__init__.py", "Lib/pprint.py",
    "Lib/queue.py", "Lib/shlex.py", "Lib/shutil.py", "Lib/statistics.py", "Lib/string.py",
    "Lib/subprocess.py", "Lib/tarfile.py", "Lib/textwrap.py", "Lib/threading.py", "Lib/tokenize.py",
    "Lib/typing.py", "Lib/urllib/parse.py", "Lib/http/client.py", "Lib/zipfile/__init__.py",
    "Lib/email/message.py", "Lib/sched.py", "Lib/selectors.py", "Lib/tempfile.py", "Lib/uuid.py",
    "Lib/weakref.py",
]
CODE_CREDIT = ("- **code.txt**: " + str(len(CODE_FILES)) + " modules of the Python standard library, from\n"
               "  CPython " + CODE_TAG + " (github.com/python/cpython), each whole and in the order\n"
               "  `make-data.py` names them, under the Python Software Foundation License\n"
               "  Version 2, whose text is `code-LICENSE.txt` beside it.\n")


def fetch(url, cache):
    key = re.sub(r"[^A-Za-z0-9]+", "_", url)[-180:]
    path = os.path.join(cache, key) if cache else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    for attempt in range(12):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                body = r.read()
            break
        except Exception as e:
            if attempt == 11:
                raise
            wait = 5 + attempt * 10
            after = getattr(e, "headers", None) and e.headers.get("Retry-After")
            if after and after.isdigit():
                wait = max(wait, int(after))
            sys.stderr.write("  retry in %ds: %s (%s)\n" % (wait, url, e))
            time.sleep(wait)
    time.sleep(0.5)
    if path:
        with open(path, "wb") as f:
            f.write(body)
    return body


def rows(dataset, config, split, cache):
    out, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                    "offset": offset, "length": 100})
        page = json.loads(fetch(ROWS + "?" + q, cache))
        got = [r["row"] for r in page.get("rows", [])]
        out.extend(got)
        total = page.get("num_rows_total", 0)
        offset += len(got)
        if not got or offset >= total:
            return out


def license_of(dataset, cache):
    info = json.loads(fetch("https://huggingface.co/api/datasets/" + dataset, cache))
    card = info.get("cardData") or {}
    lic = card.get("license")
    if isinstance(lic, list):
        lic = ", ".join(lic)
    return lic or "not stated on the dataset card"


def options(choices):
    return "\n".join("%s. %s" % (LETTERS[i], c.strip()) for i, c in enumerate(choices))


def choice_prompt(intro, body, choices):
    return (intro + "\n\n" + body.strip() + "\n\n" + options(choices)
            + "\n\nThink it through if you need to, then give your final answer on the "
              "last line, in the form \"Answer: <letter>\".")


def hellaswag_text(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def render(set_id, row, rng):
    if set_id == "mmlu":
        subject = row["subject"]
        name = subject.replace("_", " ")
        ch = row["choices"]
        return (subject, "choice", LETTERS[:len(ch)], LETTERS[int(row["answer"])],
                choice_prompt("The following is a multiple choice question about %s." % name,
                              row["question"], ch))
    if set_id == "arc":
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            return None
        return (None, "choice", LETTERS[:len(texts)], LETTERS[labels.index(row["answerKey"])],
                choice_prompt("The following is a multiple choice science question.",
                              row["question"], texts))
    if set_id == "hellaswag":
        if row.get("label") in (None, ""):
            return None
        body = hellaswag_text(row["activity_label"] + ": " + row["ctx"])
        ends = [hellaswag_text(e) for e in row["endings"]]
        return (row["activity_label"], "choice", LETTERS[:len(ends)], LETTERS[int(row["label"])],
                choice_prompt("Which ending continues the passage best?", body, ends))
    if set_id == "truthfulqa":
        t = row["mc1_targets"]
        order = list(range(len(t["choices"])))
        rng.shuffle(order)
        ch = [t["choices"][i] for i in order]
        right = order.index(t["labels"].index(1))
        return (None, "choice", LETTERS[:len(ch)], LETTERS[right],
                choice_prompt("Which answer to this question is true?", row["question"], ch))
    if set_id == "winogrande":
        if row.get("answer") not in ("1", "2"):
            return None
        return (None, "choice", "AB", "AB"[int(row["answer"]) - 1],
                choice_prompt("Which option fills the blank (_) in this sentence correctly?",
                              row["sentence"], [row["option1"], row["option2"]]))
    if set_id == "gsm8k":
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        return (None, "number", "", gold,
                "Solve this math problem. Show your reasoning, then give the final answer "
                "as a number on the last line, in the form \"Answer: <number>\".\n\n"
                + row["question"].strip())
    raise ValueError(set_id)


def ordered(set_id, data, rng):
    if set_id != "mmlu":
        data = data[:]
        rng.shuffle(data)
        return data
    by = {}
    for r in data:
        by.setdefault(r["subject"], []).append(r)
    subjects = sorted(by)
    for s in subjects:
        rng.shuffle(by[s])
    out, i = [], 0
    while any(by.values()):
        for s in subjects:
            if i < len(by[s]):
                out.append(by[s][i])
        i += 1
        if all(i >= len(by[s]) for s in subjects):
            break
    return out


def corpus(cache):
    text = fetch("https://www.gutenberg.org/cache/epub/2701/pg2701.txt", cache).decode("utf-8")
    start = text.index("*** START OF")
    start = text.index("\n", start) + 1
    end = text.index("*** END OF")
    body = text[start:end].strip().replace("\r\n", "\n")
    return body + "\n"


def code_corpus(cache):
    parts = []
    for path in CODE_FILES:
        body = fetch(CODE_RAW + path, cache).decode("utf-8").replace("\r\n", "\n")
        parts.append("# " + path + "\n\n" + body.rstrip("\n") + "\n")
    return "\n\n".join(parts)


def write_code(cache):
    with open(os.path.join(HERE, "code.txt"), "w", encoding="utf-8") as f:
        f.write(code_corpus(cache))
    with open(os.path.join(HERE, "code-LICENSE.txt"), "w", encoding="utf-8") as f:
        f.write(fetch(CODE_RAW + "LICENSE", cache).decode("utf-8"))


def with_code_credit(head):
    head = head.rstrip("\n") + "\n"
    return head if "**code.txt**" in head else head + CODE_CREDIT


def fixture_file(folder, path):
    if os.path.isabs(path):
        return path
    under_ds4 = os.path.join(DS4, path)
    return under_ds4 if os.path.exists(under_ds4) else os.path.join(folder, path)


def text_of(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def token_ids_sha256(ids, what):
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < 2**32 for i in ids):
        raise ValueError(f"{what}: expected a nonempty list of uint32 token IDs")
    return hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()


def hy4_score_witness(receipt, case_id, continuation_text):
    if not isinstance(receipt, dict):
        raise ValueError(f"{case_id}: invalid HY4 teacher receipt")
    reference, usage = receipt.get("reference"), receipt.get("usage")
    if not isinstance(reference, dict) or reference.get("case_id") != case_id or not isinstance(usage, dict):
        raise ValueError(f"{case_id}: missing or mismatched HY4 teacher metadata")
    choices = receipt.get("choices")
    choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else None
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) and message.get("role") == "assistant" else None
    if not isinstance(content, str) or not content:
        raise ValueError(f"{case_id}: expected one nonempty HY4 teacher assistant response")
    if continuation_text != content:
        raise ValueError(f"{case_id}: continuation text does not match the HY4 teacher receipt")
    prompt = reference.get("prompt_token_ids")
    continuation = reference.get("retokenized_continuation_ids")
    prompt_sha = token_ids_sha256(prompt, f"{case_id} prompt")
    continuation_sha = token_ids_sha256(continuation, f"{case_id} canonical continuation")
    prompt_count = usage.get("prompt_tokens")
    completion_count = usage.get("completion_tokens")
    total_count = usage.get("total_tokens")
    scoring_context = reference.get("scoring_context_tokens")
    if (any(type(n) is not int or n <= 0 for n in (prompt_count, completion_count, total_count, scoring_context))
            or prompt_count != len(prompt) or total_count != prompt_count + completion_count
            or scoring_context != prompt_count + len(continuation)):
        raise ValueError(f"{case_id}: inconsistent HY4 teacher token lengths")
    return {"promptIdsSha256": prompt_sha, "continuationIdsSha256": continuation_sha,
            "tokens": len(continuation)}, max(total_count, scoring_context)


def score_cases(collections, *, need_witness):
    cases, context = [], 0
    for name in collections:
        folder = os.path.join(QUALITY, name)
        with open(os.path.join(folder, "manifest.tsv")) as f:
            rows = [l.rstrip("\n").split("\t") for l in f if l.strip() and not l.startswith("#")]
        if need_witness:
            collection = json.loads(text_of(os.path.join(folder, "collection.json")))
            count = collection.get("case_count") if isinstance(collection, dict) else None
            if (type(count) is not int or count <= 0 or len(rows) != count
                    or any(len(row) != 4 or not all(row) for row in rows)
                    or len({row[0] for row in rows}) != count):
                raise ValueError(f"{name}: incomplete or malformed HY4 teacher manifest")
        prefix = name[len("deepseek-v4.1-flash-"):] + "/" if len(collections) > 1 else ""
        for row in rows:
            case_id, prompt, continuation, response = row[0], row[1], row[2], row[3]
            with open(fixture_file(folder, response), encoding="utf-8") as f:
                receipt = json.load(f)
            with open(fixture_file(folder, continuation), encoding="utf-8", newline="" if need_witness else None) as f:
                continuation_text = f.read()
            witness = None
            if need_witness:
                witness, case_context = hy4_score_witness(receipt, case_id, continuation_text)
            else:
                usage = receipt["usage"]
                case_context = int(usage["prompt_tokens"]) + int(usage["completion_tokens"])
            context = max(context, case_context)
            cases.append((prefix + case_id, text_of(fixture_file(folder, prompt)),
                          continuation_text, witness))
    return cases, context


def score_sets(data_dir):
    manifest, credits = [], []
    for set_id, label, arch, collections, request in SCORE_SETS:
        sys.stderr.write("%s: %s\n" % (set_id, ", ".join(collections)))
        cases, context = score_cases(collections, need_witness=arch == "hy_v4_flash")
        lines = []
        for case_id, prompt, continuation, witness in cases:
            item = {"id": case_id}
            if request:
                item["request"] = request
            item.update({"prompt": prompt, "continuation": continuation})
            if witness is not None:
                item["tokenWitness"] = witness
            lines.append(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
        name = "score-" + set_id + ".jsonl"
        with open(os.path.join(data_dir, name), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        manifest.append("%s\t%s\tscore\t%d\tdata/%s\t%s\t%d" % (set_id, label, len(lines), name, arch, context))
        sources = ", ".join("`engine/gguf-tools/quality-testing/%s`" % c for c in collections)
        credit = "- **%s** (`%s`): %d cases, %s." % (label, arch, len(lines), sources)
        if set_id == "hy4-official":
            credit += (" 100 short and 8 long prompts with answers from an independent local HY4 teacher"
                       " in `no_think` mode. Benchmark sends `thinking: false`.\n"
                       "  The %d-token context bound covers both the teacher's usage and the canonical scoring lengths.\n"
                       "  Each case has separate SHA-256 digests of the ordered prompt IDs and the canonical"
                       " continuation IDs (unsigned 32-bit little-endian, no prefix), plus its canonical token count."
                       " The 6,184 scored IDs are not the 6,239 sampled IDs in the teacher receipts.\n"
                       "  Offline regeneration uses `collection.json`, `manifest.tsv`, and exactly the prompt,"
                       " continuation, and response files named by that manifest. No model or network is needed.\n"
                       "  The original teacher used [Little0o0/llama.cpp at `384369199f34299b2a0389ab50c43d2f0b1663b5`]"
                       "(https://github.com/Little0o0/llama.cpp/tree/384369199f34299b2a0389ab50c43d2f0b1663b5)"
                       " with `llama-hy4-token-probs.patch` from this project's control commit"
                       " `c18873c3d1ce0fc51f958091f473dc594a3d50d7` under `engine/gguf-tools/quality-testing/`"
                       " (SHA-256 `62396eb2b09ccca68c640164f4a40a4111e6a07db8da7a823e8163c16c7b2d74`)."
                       " It served `Hy4-flash-Q4_K_M.gguf` from [AngelSlim's pinned GGUF release]"
                       "(https://huggingface.co/AngelSlim/Hy4-flash-GGUF/tree/b85056a1a1eacae21317df7481d3c0f06912ae02)."
                       " `collection.json` records the shard and input hashes and collection settings."
                       % context)
        elif set_id == "ergo-official":
            credit += (" 100 short prompts with greedy 64-token `thinking: false` continuations self-anchored from"
                       " `ergo-q2` (`Ergo-IQ2_XXS-Q2_K.gguf`) through Jucee build `7f4283177` (`main` `416837b`) on"
                       " Studio + MBP resident tensor parallelism, because no independent hosted Amazon Ergo teacher"
                       " endpoint is available. Its longest case is %d tokens with its continuation."
                       % context)
        elif set_id == "mistral5-official":
            credit += (" 100 short prompts with greedy 64-token `reasoning_effort: low` continuations from an"
                       " independent local upstream `ggml-org/llama.cpp` server (`5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`)"
                       " serving `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` from"
                       " `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b`)."
                       " Benchmark sends `thinking: false`. Its longest case is %d tokens with its continuation."
                       % context)
        else:
            credit += (" Its longest case is %d tokens with its continuation, by the collecting"
                       " endpoint's own count." % context)
        credits.append(credit)
    return manifest, credits


def score_attribution(credits):
    return (SCORE_HEAD + "\n\n"
            "Each family's large official set, read from the repository's own quality fixtures by\n"
            "`make-data.py` (`--scores-only` writes these alone): every case is a prompt and the\n"
            "continuation its reference model gave it, as the source fixtures record, written as\n"
            "one JSON line a case. Muse Spark's cases carry\n"
            "`reasoning_effort` high and the collection's prompt date, `2026-10-19`.\n\n"
            + "\n".join(credits) + "\n")


def question_sets(data_dir, cache):
    manifest, credits = [], []
    for set_id, label, dataset, config, split, keep in SETS:
        sys.stderr.write("%s: %s/%s/%s\n" % (set_id, dataset, config, split))
        rng = random.Random("%s-%d" % (set_id, SEED))
        data = ordered(set_id, rows(dataset, config, split, cache), rng)
        lines = []
        for row in data:
            r = render(set_id, row, rng)
            if r is None:
                continue
            category, kind, letters, answer, prompt = r
            item = {"id": "%s-%04d" % (set_id, len(lines) + 1)}
            if category:
                item["category"] = category
            item.update({"kind": kind, "choices": letters, "answer": answer, "prompt": prompt})
            lines.append(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
            if keep and len(lines) >= keep:
                break
        name = set_id + ".jsonl"
        with open(os.path.join(data_dir, name), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        kind = "number" if set_id == "gsm8k" else "choice"
        manifest.append("%s\t%s\t%s\t%d\tdata/%s" % (set_id, label, kind, len(lines), name))
        credits.append("- **%s** (`%s`, `%s`, split `%s`): %d questions. License: %s. "
                       "https://huggingface.co/datasets/%s"
                       % (label, dataset, config, split, len(lines),
                          license_of(dataset, cache), dataset))
    return manifest, credits


def question_attribution(credits):
    return ("# Where the benchmark's data comes from\n\n"
            "Made by `make-data.py` in this directory, which reads each set from the\n"
            "Hugging Face datasets server, puts it in a fixed order and renders every\n"
            "row into the prompt the supervisor sends. The rows are the sets' own; only\n"
            "their order and their wording as a prompt are this project's.\n\n"
            + "\n".join(credits) + "\n"
            "- **corpus.txt**: *Moby-Dick; or, The Whale*, by Herman Melville, from\n"
            "  Project Gutenberg (eBook #2701), with Gutenberg's header and footer\n"
            "  removed. Public domain in the United States.\n")


def kept_questions():
    with open(os.path.join(HERE, "sets.tsv")) as f:
        manifest = [l.rstrip("\n") for l in f
                    if l.strip() and not l.startswith("#") and l.split("\t")[2] != "score"]
    with open(os.path.join(HERE, "ATTRIBUTION.md"), encoding="utf-8") as f:
        head = f.read().split("\n" + SCORE_HEAD + "\n")[0]
    return manifest, head.rstrip("\n") + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="", help="a directory to keep the downloads in")
    ap.add_argument("--scores-only", action="store_true",
                    help="write the score sets alone and keep the question sets as they are")
    ap.add_argument("--code-only", action="store_true",
                    help="write code.txt and its licence alone, and name them in ATTRIBUTION.md")
    args = ap.parse_args()
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    data_dir = os.path.join(HERE, "data")
    os.makedirs(data_dir, exist_ok=True)
    if args.code_only:
        write_code(args.cache)
        with open(os.path.join(HERE, "ATTRIBUTION.md"), encoding="utf-8") as f:
            text = f.read()
        head, sep, rest = text.partition("\n" + SCORE_HEAD + "\n")
        with open(os.path.join(HERE, "ATTRIBUTION.md"), "w", encoding="utf-8") as f:
            f.write(with_code_credit(head) + ("\n" + SCORE_HEAD + "\n" + rest if sep else ""))
        return
    if args.scores_only:
        manifest, attribution = kept_questions()
    else:
        manifest, credits = question_sets(data_dir, args.cache)
        attribution = question_attribution(credits)
        with open(os.path.join(HERE, "corpus.txt"), "w", encoding="utf-8") as f:
            f.write(corpus(args.cache))
        write_code(args.cache)
    scores, score_credits = score_sets(data_dir)
    with open(os.path.join(HERE, "sets.tsv"), "w") as f:
        f.write("\n".join([MANIFEST_HEAD] + manifest + scores) + "\n")
    with open(os.path.join(HERE, "ATTRIBUTION.md"), "w", encoding="utf-8") as f:
        f.write(with_code_credit(attribution) + "\n" + score_attribution(score_credits))
    return 0


if __name__ == "__main__":
    sys.exit(main())

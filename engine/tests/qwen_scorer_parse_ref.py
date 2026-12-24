#!/usr/bin/env python3
import os
import re
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCORER = os.path.join(_THIS_DIR, "..", "probes", "sp_scorer.py")
_DS4_H = os.path.join(_THIS_DIR, "..", "ds4.h")

_src = open(_SCORER, encoding="utf-8").read()
_src = re.sub(r"^import mlx[^\n]*\n", "", _src, flags=re.M)
_src = re.sub(r"^from mlx_lm[^\n]*\n", "", _src, flags=re.M)

_start = _src.index("_BOS = ")
_end = _src.index("def main(")
_body = _src[_start:_end]

_ref = {}
exec(compile("import re\n" + _body, "<scorer-parser-ref>", "exec"), _ref)
globals().update({k: v for k, v in _ref.items() if not k.startswith("__")})

ref = _ref

_HY4_TK = re.search(r'#define DS4_HY4_TK "([^"]+)"',
                    open(_DS4_H, encoding="utf-8").read()).group(1)


def _hy4_role(role):
    return f"<｜hy_start{_HY4_TK}｜>{role}<｜hy_middle{_HY4_TK}｜>"


_HY4_SYSTEM = _hy4_role("system")
_HY4_USER = _hy4_role("user")
_HY4_TOOL = _hy4_role("tool")
_HY4_ASSISTANT = _hy4_role("assistant")
_HY4_END = f"<｜hy_end{_HY4_TK}｜>"
_HY4_REASONING_MODE = f"<｜reasoning_mode{_HY4_TK}｜>"
_HY4_TOOL_RESPONSE_OPEN = f"<tool_response{_HY4_TK}>"
_HY4_TOOL_RESPONSE_CLOSE = f"</tool_response{_HY4_TK}>"


def _hy4_tool_turn_end(prompt, content_start):
    if not prompt.startswith(_HY4_TOOL_RESPONSE_OPEN, content_start):
        raise TargetPromptStructureError(
            f"HY4 tool turn at character {content_start} has no tool response"
        )
    pos = content_start
    while prompt.startswith(_HY4_TOOL_RESPONSE_OPEN, pos):
        payload_start = pos + len(_HY4_TOOL_RESPONSE_OPEN)
        payload_end = prompt.find(_HY4_TOOL_RESPONSE_CLOSE, payload_start)
        if payload_end < 0:
            raise TargetPromptStructureError(
                f"HY4 tool response at character {pos} has no closing wrapper"
            )
        pos = payload_end + len(_HY4_TOOL_RESPONSE_CLOSE)
    if not prompt.startswith(_HY4_END, pos):
        raise TargetPromptStructureError(
            f"unexpected data after HY4 tool response at character {pos}"
        )
    return pos


def _parse_hy4_prompt(prompt):
    if not (prompt.startswith(_HY4_SYSTEM) and _HY4_ASSISTANT in prompt):
        raise TargetPromptStructureError("invalid HY4 chat envelope")

    system_parts = []
    messages = []
    pos = 0
    saw_dynamic = False
    while pos < len(prompt):
        if prompt.startswith(_HY4_SYSTEM, pos):
            content_start = pos + len(_HY4_SYSTEM)
            content_end = prompt.find(_HY4_END, content_start)
            if content_end < 0:
                raise TargetPromptStructureError("HY4 system turn has no end")
            if saw_dynamic:
                messages.append({
                    "role": "system",
                    "content": prompt[content_start:content_end],
                    "target_start": content_start, "target_end": content_end,
                    "pinned": True,
                })
            else:
                text_end = content_end
                if pos == 0:
                    mode = prompt.rfind(_HY4_REASONING_MODE, content_start,
                                        content_end)
                    if mode >= 0:
                        text_end = mode
                system_parts.append(prompt[content_start:text_end])
            pos = content_end + len(_HY4_END)
            continue

        if prompt.startswith(_HY4_USER, pos) or prompt.startswith(_HY4_TOOL, pos):
            saw_dynamic = True
            tool = prompt.startswith(_HY4_TOOL, pos)
            content_start = pos + len(_HY4_TOOL if tool else _HY4_USER)
            if tool:
                content_end = _hy4_tool_turn_end(prompt, content_start)
            else:
                content_end = prompt.find(_HY4_END, content_start)
                if content_end < 0:
                    raise TargetPromptStructureError("HY4 user turn has no end")
            messages.append({
                "role": "user", "content": prompt[content_start:content_end],
                "target_start": content_start, "target_end": content_end,
            })
            pos = content_end + len(_HY4_END)
            continue

        if prompt.startswith(_HY4_ASSISTANT, pos):
            saw_dynamic = True
            content_start = pos + len(_HY4_ASSISTANT)
            content_end = prompt.find(_HY4_END, content_start)
            if content_end < 0:
                pos = len(prompt)
                break
            messages.append({
                "role": "assistant",
                "content": prompt[content_start:content_end],
                "target_start": content_start, "target_end": content_end,
            })
            pos = content_end + len(_HY4_END)
            continue

        raise TargetPromptStructureError(
            f"unrecognized HY4 transcript structure at character {pos}"
        )

    if not messages:
        raise TargetPromptStructureError(
            "HY4 transcript contains no completed message content"
        )
    return "\n\n".join(system_parts), messages, "hy4"


_base_parse_target_prompt = _parse_target_prompt
_base_draft_tokens_and_offsets = _draft_tokens_and_offsets


def _parse_target_prompt(prompt, plain_system=None, target_syntax="auto"):
    if target_syntax == "hy4" or (
            target_syntax == "auto" and prompt.startswith(_HY4_SYSTEM)):
        return _parse_hy4_prompt(prompt)
    return _base_parse_target_prompt(prompt, plain_system, target_syntax)


def _draft_tokens_and_offsets(tokenizer, system, target_messages,
                              target_prompt, prompt_format,
                              force_serialized=False):
    single_user = not force_serialized and (
        len(target_messages) == 1 and target_messages[0]["role"] == "user"
    )
    if prompt_format != "hy4" or single_user:
        return _base_draft_tokens_and_offsets(
            tokenizer, system, target_messages, target_prompt, prompt_format,
            force_serialized)

    starts = [
        at for at in (target_prompt.find(_HY4_USER),
                      target_prompt.find(_HY4_TOOL))
        if at >= 0
    ]
    if not starts:
        raise RuntimeError("could not locate serialized hy4 transcript")
    serialized_start = min(starts)
    serialized = target_prompt[serialized_start:]
    draft_messages = [{"role": "system", "content": system}] if system else []
    draft_messages.append({"role": "user", "content": serialized})
    rendered = tokenizer.apply_chat_template(
        draft_messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=True,
    )

    mapped_serialized = serialized.rstrip()
    at = rendered.find(mapped_serialized)
    if (not mapped_serialized or at < 0 or
            rendered.count(mapped_serialized) != 1):
        raise RuntimeError("could not uniquely locate serialized transcript in draft template")
    for message in target_messages:
        message["draft_start"] = at + (message["target_start"] - serialized_start)
        message["draft_end"] = at + (message["target_end"] - serialized_start)

    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not getattr(backend, "is_fast", False):
        raise RuntimeError("draft tokenizer must be a fast tokenizer with offset mappings")
    encoded = backend(rendered, add_special_tokens=False,
                      return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    for message in target_messages:
        lo, hi = message["draft_start"], message["draft_end"]
        message["draft_token_indices"] = [
            i for i, (start, end) in enumerate(offsets)
            if end > lo and start < hi
        ]
        indices = message["draft_token_indices"]
        if indices and indices != list(range(indices[0], indices[-1] + 1)):
            raise RuntimeError("message token mapping is not contiguous")
    stable_tokens = 0
    final_assistant = target_prompt.rfind(_HY4_ASSISTANT)
    if final_assistant >= serialized_start:
        stable_char = at + final_assistant - serialized_start
        stable_tokens = sum(1 for _, end in offsets if end <= stable_char)
    return ids, offsets, rendered, stable_tokens


class FastBackend:

    def __init__(self, tok):
        self.tok = tok
        self.real = getattr(tok, "_tokenizer", None)
        self.is_fast = True

    def __getattr__(self, name):
        return getattr(self.real, name)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        enc = self.tok(text, add_special_tokens=add_special_tokens,
                       return_offsets_mapping=return_offsets_mapping)
        return {"input_ids": enc["input_ids"], "offset_mapping": enc["offset_mapping"]}


def make_draft_tokenizer(tok):
    tok._tokenizer = FastBackend(tok)
    return tok


def _hy4_template_renderer(template, conversation):
    from transformers.utils.chat_template_utils import render_jinja_template
    kwargs = dict(conversation.get("template_kwargs", {}))

    def render(messages, add_generation_prompt):
        return render_jinja_template(
            conversations=[messages], tools=conversation.get("tools"),
            chat_template=template, add_generation_prompt=add_generation_prompt,
            **kwargs)[0][0]
    return render, kwargs.get("reasoning_effort", "high")


def hy4_template_spans(template, conversation):
    render, effort = _hy4_template_renderer(template, conversation)
    messages = conversation["messages"]
    if not messages or messages[0]["role"] != "system":
        raise AssertionError("an HY4 template case starts with its system message")
    system_parts, spans = [], []
    prev, dynamic = "", False
    for k, message in enumerate(messages):
        role = message["role"]
        cur = render(messages[:k + 1], False)
        opener = _hy4_role(role)
        if not cur.startswith(prev) or not cur.startswith(opener, len(prev)) or not cur.endswith(_HY4_END):
            raise AssertionError(f"message {k} ({role}) does not render as one turn after the ones before it")
        start, end = len(prev) + len(opener), len(cur) - len(_HY4_END)
        if role == "system" and not dynamic:
            text = cur[start:end]
            if k == 0:
                tail = _HY4_REASONING_MODE + "reasoning_effort:" + effort
                if not text.endswith(tail):
                    raise AssertionError("the leading system turn does not end with its reasoning mode")
                text = text[:-len(tail)]
            system_parts.append(text)
        else:
            dynamic = True
            span = {"role": "user" if role == "tool" else role, "content": cur[start:end],
                    "target_start": start, "target_end": end}
            if role == "system":
                span["pinned"] = True
            spans.append(span)
        prev = cur
    full = render(messages, conversation.get("add_generation_prompt", True))
    if not full.startswith(prev):
        raise AssertionError("the generation prompt does not follow the last turn")
    return full, "\n\n".join(system_parts), spans


def check_hy4_case(template, case, prompt):
    full, want_system, want = hy4_template_spans(template, case["conversation"])
    if full != prompt:
        at = next((i for i, (a, b) in enumerate(zip(full, prompt)) if a != b), min(len(full), len(prompt)))
        raise AssertionError(f"the fixture is not the template's render; first difference at character {at}: "
                             f"template {full[at:at + 60]!r}, fixture {prompt[at:at + 60]!r}")
    system, messages, fmt = _parse_hy4_prompt(prompt)
    if fmt != "hy4":
        raise AssertionError(f"the parser named the format {fmt}")
    if system != want_system:
        raise AssertionError(f"system context {system!r}, the template's {want_system!r}")
    got = [{k: m[k] for k in ("role", "content", "target_start", "target_end", "pinned") if k in m}
           for m in messages]
    if got != want:
        raise AssertionError(f"messages {got!r}, the template's {want!r}")
    return len(want)


def _hy4_template_main(argv):
    import json
    template = open(argv[0], encoding="utf-8").read()
    failures = 0
    for path in argv[1:]:
        case = json.load(open(path, encoding="utf-8"))
        if "prompt" in case:
            prompt = case["prompt"]
        else:
            with open(os.path.join(os.path.dirname(path), case["fixture"]), encoding="utf-8", newline="") as f:
                prompt = f.read()
        try:
            n = check_hy4_case(template, case, prompt)
            print(f"ok: {case['name']}: Tencent's template renders the fixture and the parser's "
                  f"{n} message spans are the template's turns")
        except (AssertionError, TargetPromptStructureError) as exc:
            failures += 1
            print(f"FAIL: {case['name']}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--hy4-template":
        sys.exit(_hy4_template_main(sys.argv[2:]))
    print(f"usage: {sys.argv[0]} --hy4-template TEMPLATE CASE.json...", file=sys.stderr)
    sys.exit(2)

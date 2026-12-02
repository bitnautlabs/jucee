#!/usr/bin/env python3
import argparse, copy, json, os, re, sys, time, traceback
import mlx.core as mx
from mlx_lm import load as load_model
from mlx_lm.models.cache import make_prompt_cache

import mlx_lm.models.qwen3 as _q3
import mlx_lm.models.qwen3_next as _qn


_persistent_model = None
_persistent_model_dir = None
_persistent_tokenizer = None
_persistent_prompt = None


def _mlx_memory_text():
    gib = 1024.0 ** 3
    return (
        f"mlx_active={mx.get_active_memory() / gib:.2f} GiB "
        f"mlx_peak={mx.get_peak_memory() / gib:.2f} GiB "
        f"mlx_cache={mx.get_cache_memory() / gib:.2f} GiB"
    )


def _attention_module(model):
    if model.model_type == "qwen3":
        return _q3
    if model.model_type in {"qwen3_5", "qwen3_next"}:
        return _qn
    raise ValueError(
        f"unsupported draft architecture {model.model_type!r}; "
        "expected Qwen3 or Qwen3.5/Next"
    )


def _text_backbone(model):
    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        return language_model.model
    return model.model


def _configured_context_limit(model_dir):
    try:
        with open(os.path.join(model_dir, "config.json"), "r") as f:
            config = json.load(f)
    except (OSError, ValueError, TypeError):
        return None
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        config = text_config
    limit = config.get("max_position_embeddings")
    return limit if isinstance(limit, int) and limit > 0 else None


def _project_last(model, hidden):
    last = hidden[:, -1:, :]
    if hasattr(model, "lm_head"):
        logits = model.lm_head(last)
    elif hasattr(model, "language_model") and hasattr(model.language_model,
                                                       "lm_head"):
        logits = model.language_model.lm_head(last)
    else:
        logits = _text_backbone(model).embed_tokens.as_linear(last)
    return logits[:, -1, :]


def _make_scorer(original_sdpa, prompt_tokens, layer_scores):
    def _sdpa(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None):
        out = original_sdpa(queries, keys, values, cache=cache, scale=scale,
                            mask=mask, sinks=sinks)
        try:
            q = queries[:, :, -1:, :]
            k = keys
            if q.shape[1] != k.shape[1]:
                rep = q.shape[1] // k.shape[1]
                k = mx.repeat(k, rep, axis=1)
            s = mx.matmul(q, k.transpose(0, 1, 3, 2)) * scale
            s = mx.softmax(s, axis=-1, precise=True)
            prompt_s = s[0, :, 0, :prompt_tokens]
            layer_scores.append(mx.max(prompt_s, axis=0))
        except Exception as e:
            print(f"[sp] score capture failed: {e}", file=sys.stderr)
        return out
    return _sdpa


_BOS = "<｜begin▁of▁sentence｜>"
_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_EOS = "<｜end▁of▁sentence｜>"
_TOOL_RESULT_OPEN = "<tool_result>"
_TOOL_RESULT_CLOSE = "</tool_result>"
_GLM_PREFIX = "[gMASK]<sop>"
_GLM_SYSTEM = "<|system|>"
_GLM_USER = "<|user|>"
_GLM_ASSISTANT = "<|assistant|>"
_GLM_OBSERVATION = "<|observation|>"
_GLM_TOOL_RESPONSE_OPEN = "<tool_response>"
_GLM_TOOL_RESPONSE_CLOSE = "</tool_response>"
_GLM_ROLES = (_GLM_SYSTEM, _GLM_USER, _GLM_ASSISTANT, _GLM_OBSERVATION)
_STRUCTURAL_TAG = re.compile(
    r"<｜DSML｜[^>]*>|</｜DSML｜[^>]*>|"
    r"<\|(?:system|user|assistant|observation)\|>|"
    r"</?(?:think|tool_result|tool_response|tool_call|arg_key|arg_value)>"
)
_GLM_TOOL_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


class TargetPromptStructureError(RuntimeError):
    pass


def _next_role(prompt, start, markers):
    found = [(prompt.find(marker, start), marker) for marker in markers]
    found = [(at, marker) for at, marker in found if at >= 0]
    return min(found, default=(-1, None), key=lambda item: item[0])


def _next_glm_role(prompt, start, markers):
    found = []
    for marker in markers:
        at = prompt.find(marker, start)
        while at >= 0:
            payload = at + len(marker)
            if marker == _GLM_OBSERVATION:
                credible = prompt.startswith(_GLM_TOOL_RESPONSE_OPEN, payload)
            elif marker == _GLM_ASSISTANT:
                credible = prompt.startswith("<think>", payload)
            else:
                credible = True
            if credible:
                found.append((at, marker))
                break
            at = prompt.find(marker, at + len(marker))
    return min(found, default=(-1, None), key=lambda item: item[0])


def _tool_result_user_end(prompt, content_start):
    if not prompt.startswith(_TOOL_RESULT_OPEN, content_start):
        return None

    pos = content_start
    while prompt.startswith(_TOOL_RESULT_OPEN, pos):
        payload_start = pos + len(_TOOL_RESULT_OPEN)
        payload_end = prompt.find(_TOOL_RESULT_CLOSE, payload_start)
        if payload_end < 0:
            raise TargetPromptStructureError(
                f"DeepSeek tool result at character {pos} has no closing wrapper"
            )
        pos = payload_end + len(_TOOL_RESULT_CLOSE)

    if not (prompt.startswith(_ASSISTANT, pos) or
            prompt.startswith(_USER, pos)):
        raise TargetPromptStructureError(
            f"unexpected data after DeepSeek tool result at character {pos}"
        )
    return pos


def _parse_deepseek_prompt(prompt):
    if not (prompt.startswith(_BOS) and _USER in prompt and _ASSISTANT in prompt):
        raise TargetPromptStructureError("invalid DeepSeek chat envelope")

    first_user = prompt.find(_USER)
    system = prompt[len(_BOS):first_user]
    messages = []
    pos = first_user
    while pos < len(prompt):
        if prompt.startswith(_EOS, pos):
            pos += len(_EOS)
            continue
        if prompt.startswith(_USER, pos):
            content_start = pos + len(_USER)
            content_end = _tool_result_user_end(prompt, content_start)
            if content_end is None:
                content_end, _ = _next_role(
                    prompt, content_start, (_USER, _ASSISTANT)
                )
            if content_end < 0:
                raise TargetPromptStructureError(
                    "DeepSeek user turn has no following role boundary"
                )
            messages.append({
                "role": "user",
                "content": prompt[content_start:content_end],
                "target_start": content_start,
                "target_end": content_end,
            })
            pos = content_end
            continue
        if prompt.startswith(_ASSISTANT, pos):
            content_start = pos + len(_ASSISTANT)
            content_end = prompt.find(_EOS, content_start)
            if content_end < 0:
                pos = len(prompt)
                break
            messages.append({
                "role": "assistant",
                "content": prompt[content_start:content_end],
                "target_start": content_start,
                "target_end": content_end,
            })
            pos = content_end + len(_EOS)
            continue

        next_user = prompt.find(_USER, pos)
        if next_user < 0:
            raise TargetPromptStructureError(
                f"unrecognized DeepSeek transcript structure at character {pos}"
            )
        reminder = prompt[pos:next_user]
        if reminder:
            messages.append({
                "role": "system", "content": reminder,
                "target_start": pos, "target_end": next_user,
                "pinned": True,
            })
        pos = next_user

    if not messages:
        raise TargetPromptStructureError(
            "DeepSeek transcript contains no completed message content"
        )
    return system, messages, "deepseek"


def _glm_observation_end(prompt, content_start):
    if not prompt.startswith(_GLM_TOOL_RESPONSE_OPEN, content_start):
        raise TargetPromptStructureError(
            f"GLM observation at character {content_start} has no tool response"
        )
    pos = content_start
    while prompt.startswith(_GLM_TOOL_RESPONSE_OPEN, pos):
        payload_start = pos + len(_GLM_TOOL_RESPONSE_OPEN)
        payload_end = prompt.find(_GLM_TOOL_RESPONSE_CLOSE, payload_start)
        if payload_end < 0:
            raise TargetPromptStructureError(
                f"GLM tool response at character {pos} has no closing wrapper"
            )
        pos = payload_end + len(_GLM_TOOL_RESPONSE_CLOSE)
    if not (prompt.startswith(_GLM_ASSISTANT, pos) or
            prompt.startswith(_GLM_USER, pos)):
        raise TargetPromptStructureError(
            f"unexpected data after GLM observation at character {pos}"
        )
    return pos


def _parse_glm_prompt(prompt):
    if not (prompt.startswith(_GLM_PREFIX) and _GLM_ASSISTANT in prompt):
        raise TargetPromptStructureError("invalid GLM chat envelope")

    system_parts = []
    messages = []
    pos = len(_GLM_PREFIX)
    saw_dynamic = False
    while pos < len(prompt):
        if prompt.startswith(_GLM_SYSTEM, pos):
            content_start = pos + len(_GLM_SYSTEM)
            content_end, _ = _next_glm_role(prompt, content_start, _GLM_ROLES)
            if content_end < 0:
                raise TargetPromptStructureError(
                    "GLM system turn has no following role boundary"
                )
            content = prompt[content_start:content_end]
            if saw_dynamic:
                messages.append({
                    "role": "system", "content": content,
                    "target_start": content_start, "target_end": content_end,
                    "pinned": True,
                })
            else:
                system_parts.append(content)
            pos = content_end
            continue

        if prompt.startswith(_GLM_USER, pos):
            saw_dynamic = True
            content_start = pos + len(_GLM_USER)
            content_end, _ = _next_glm_role(
                prompt, content_start, (_GLM_USER, _GLM_ASSISTANT)
            )
            if content_end < 0:
                raise TargetPromptStructureError(
                    "GLM user turn has no following role boundary"
                )
            messages.append({
                "role": "user", "content": prompt[content_start:content_end],
                "target_start": content_start, "target_end": content_end,
            })
            pos = content_end
            continue

        if prompt.startswith(_GLM_OBSERVATION, pos):
            saw_dynamic = True
            content_start = pos + len(_GLM_OBSERVATION)
            content_end = _glm_observation_end(prompt, content_start)
            messages.append({
                "role": "user", "content": prompt[content_start:content_end],
                "target_start": content_start, "target_end": content_end,
            })
            pos = content_end
            continue

        if prompt.startswith(_GLM_ASSISTANT, pos):
            saw_dynamic = True
            content_start = pos + len(_GLM_ASSISTANT)
            content_end, _ = _next_glm_role(prompt, content_start, _GLM_ROLES)
            if content_end < 0:
                pos = len(prompt)
                break
            messages.append({
                "role": "assistant",
                "content": prompt[content_start:content_end],
                "target_start": content_start, "target_end": content_end,
            })
            pos = content_end
            continue

        raise TargetPromptStructureError(
            f"unrecognized GLM transcript structure at character {pos}"
        )

    if not messages:
        raise TargetPromptStructureError(
            "GLM transcript contains no completed message content"
        )
    return "\n\n".join(system_parts), messages, "glm"


def _parse_target_prompt(prompt, plain_system=None, target_syntax="auto"):
    if target_syntax == "deepseek" or (
            target_syntax == "auto" and prompt.startswith(_BOS)):
        return _parse_deepseek_prompt(prompt)
    if target_syntax == "glm" or (
            target_syntax == "auto" and prompt.startswith(_GLM_PREFIX)):
        return _parse_glm_prompt(prompt)
    if target_syntax != "auto":
        raise TargetPromptStructureError(
            f"prompt does not match requested {target_syntax} syntax"
        )
    return plain_system or "", [{
        "role": "user", "content": prompt,
        "target_start": 0, "target_end": len(prompt),
    }], "plain"


def _write_unchanged_prompt(prompt, out_path):
    if out_path:
        with open(out_path, "w") as f:
            f.write(prompt)
    else:
        print(prompt)


def _message_structural_spans(message, prompt_format,
                              target_start, target_end):
    spans = [
        (message["target_start"] + match.start(),
         message["target_start"] + match.end())
        for match in _STRUCTURAL_TAG.finditer(message["content"])
    ]
    if prompt_format == "glm":
        spans.extend(
            (message["target_start"] + match.start(),
             message["target_start"] + match.end())
            for match in _GLM_TOOL_CALL.finditer(message["content"])
        )
    return [
        (start, end) for start, end in spans
        if end > target_start and start < target_end
    ]


def _selectable_target_bytes(prompt, messages, prompt_format):
    total = 0
    for message in messages:
        if not message.get("eligible"):
            continue
        target_start = message["select_start"]
        target_end = message["select_end"]
        cursor = target_start
        structural = sorted(_message_structural_spans(
            message, prompt_format, target_start, target_end
        ))
        for start, end in structural:
            start = max(start, target_start)
            end = min(end, target_end)
            if start > cursor:
                total += len(prompt[cursor:start].encode("utf-8"))
            cursor = max(cursor, end)
        if cursor < target_end:
            total += len(prompt[cursor:target_end].encode("utf-8"))
    return total


def _draft_tokens_and_offsets(tokenizer, system, target_messages,
                              target_prompt, prompt_format,
                              force_serialized=False):
    draft_messages = []
    if system:
        draft_messages.append({"role": "system", "content": system})

    serialized_start = None
    serialized = None
    single_user = not force_serialized and (
        prompt_format == "plain" or
        (len(target_messages) == 1 and target_messages[0]["role"] == "user")
    )
    if single_user:
        draft_messages.append({
            "role": "user", "content": target_messages[0]["content"]
        })
    else:
        if prompt_format == "glm":
            starts = [
                at for at in (target_prompt.find(_GLM_USER),
                              target_prompt.find(_GLM_OBSERVATION))
                if at >= 0
            ]
            serialized_start = min(starts) if starts else -1
        else:
            serialized_start = target_prompt.find(_USER)
        if serialized_start < 0:
            raise RuntimeError(
                f"could not locate serialized {prompt_format} transcript"
            )
        serialized = target_prompt[serialized_start:]
        draft_messages.append({"role": "user", "content": serialized})
    rendered = tokenizer.apply_chat_template(
        draft_messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=True,
    )

    if serialized is not None:
        mapped_serialized = serialized.rstrip()
        at = rendered.find(mapped_serialized)
        if (not mapped_serialized or at < 0 or
                rendered.count(mapped_serialized) != 1):
            raise RuntimeError("could not uniquely locate serialized transcript in draft template")
        for message in target_messages:
            message["draft_start"] = at + (
                message["target_start"] - serialized_start
            )
            message["draft_end"] = at + (
                message["target_end"] - serialized_start
            )
    else:
        content = target_messages[0]["content"]
        mapped_content = content.rstrip()
        at = rendered.find(mapped_content)
        if (not mapped_content or at < 0 or
                rendered.count(mapped_content) != 1):
            raise RuntimeError("could not uniquely locate user content in draft template")
        target_messages[0]["draft_start"] = at
        target_messages[0]["draft_end"] = at + len(mapped_content)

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
    if serialized is not None:
        assistant_marker = (
            _GLM_ASSISTANT if prompt_format == "glm" else _ASSISTANT
        )
        final_assistant = target_prompt.rfind(assistant_marker)
        if final_assistant >= serialized_start:
            stable_char = at + final_assistant - serialized_start
            stable_tokens = sum(1 for _, end in offsets if end <= stable_char)
    return ids, offsets, rendered, stable_tokens

def main(argv=None, persistent=False):
    total_started = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--system", default=None,
                    help="system message for an unrendered/plain prompt")
    ap.add_argument("--last-message-only", action="store_true",
                    help="score the full transcript but compress only its last message")
    ap.add_argument("--exclude-system-from-draft", action="store_true",
                    help="preserve target system text but omit it from Qwen context")
    ap.add_argument("--protect-prefix-bytes", type=int, default=0,
                    help="never alter this UTF-8 byte prefix of the target prompt")
    ap.add_argument("--min-source-bytes", type=int, default=0,
                    help="skip before draft inference when parsed selectable "
                         "content is smaller than this")
    ap.add_argument("--target-syntax", choices=("auto", "deepseek", "glm"),
                    default="auto",
                    help="rendered target transcript grammar")
    ap.add_argument("--model", default=None,
                    help="Qwen draft model directory")
    ap.add_argument("--keep", type=float, default=0.25, help="fraction of chunks to keep")
    ap.add_argument("--chunk", type=int, default=32, help="chunk size (tokens)")
    ap.add_argument("--lookahead", type=int, default=8,
                    help="new tokens to greedily decode for scoring")
    ap.add_argument("--pool", type=int, default=13,
                    help="odd-width average-pooling kernel before chunk selection")
    ap.add_argument("--prefill-chunk", type=int, default=2048,
                    help="tokens per streaming model pass; 0 processes the prompt at once")
    ap.add_argument("--draft-context-limit", type=int, default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--delimiter", default="[...]",
                    help="text inserted between non-contiguous selected spans")
    ap.add_argument("--out", default=None, help="write compressed prompt text here")
    ap.add_argument("--scores", default=None, help="write importance scores (JSON) here")
    args = ap.parse_args(argv)

    model_dir = args.model or os.path.expanduser(
        "~/.omlx/models/mlx-community/Qwen3.5-0.8B-MLX-4bit"
    )
    with open(args.prompt_file, "r") as f:
        prompt = f.read()

    if args.lookahead < 1:
        ap.error("--lookahead must be at least 1")
    if args.chunk < 1:
        ap.error("--chunk must be at least 1")
    if not 0 < args.keep <= 1:
        ap.error("--keep must be in (0, 1]")
    if args.pool < 1 or args.pool % 2 == 0:
        ap.error("--pool must be a positive odd number")
    if args.prefill_chunk < 0:
        ap.error("--prefill-chunk must be nonnegative")
    if args.protect_prefix_bytes < 0:
        ap.error("--protect-prefix-bytes must be nonnegative")
    if args.min_source_bytes < 0:
        ap.error("--min-source-bytes must be nonnegative")
    if args.draft_context_limit is not None and args.draft_context_limit < 1:
        ap.error("--draft-context-limit must be positive")

    prompt_bytes = prompt.encode("utf-8")
    if args.protect_prefix_bytes > len(prompt_bytes):
        ap.error("--protect-prefix-bytes exceeds the target prompt length")
    try:
        protect_prefix_chars = len(
            prompt_bytes[:args.protect_prefix_bytes].decode("utf-8")
        )
    except UnicodeDecodeError:
        ap.error("--protect-prefix-bytes splits a UTF-8 character")

    try:
        system, messages, prompt_format = _parse_target_prompt(
            prompt, args.system, args.target_syntax
        )
    except TargetPromptStructureError as exc:
        print(
            f"[sp] skipped: unsupported {args.target_syntax} transcript "
            f"structure: {exc}; "
            "target prompt unchanged",
            file=sys.stderr,
        )
        _write_unchanged_prompt(prompt, args.out)
        return

    eligible = [m for m in messages if not m.get("pinned")]
    if args.last_message_only and eligible:
        eligible = eligible[-1:]
    eligible_ids = {id(m) for m in eligible}
    for message in messages:
        message["select_start"] = max(
            message["target_start"], protect_prefix_chars
        )
        message["select_end"] = message["target_end"]
        message["eligible"] = (
            id(message) in eligible_ids and
            message["select_start"] < message["select_end"]
        )

    selectable_bytes = _selectable_target_bytes(
        prompt, messages, prompt_format
    )
    if selectable_bytes < args.min_source_bytes:
        removable_bytes = int(selectable_bytes * (1.0 - args.keep))
        removable_share = (
            removable_bytes / len(prompt_bytes) if prompt_bytes else 0.0
        )
        print(
            f"[sp] skipped: {selectable_bytes}/{len(prompt_bytes)} target "
            f"bytes selectable; keep={args.keep:.3f} can remove at most "
            f"{removable_bytes} bytes ({removable_share:.1%} of prompt), "
            f"below min-source-bytes={args.min_source_bytes}; "
            "target prompt unchanged",
            file=sys.stderr,
        )
        _write_unchanged_prompt(prompt, args.out)
        return

    global _persistent_model, _persistent_model_dir, _persistent_tokenizer
    global _persistent_prompt
    load_started = time.perf_counter()
    model_reused = persistent and _persistent_model_dir == model_dir
    if model_reused:
        model, tokenizer = _persistent_model, _persistent_tokenizer
    else:
        model, tokenizer = load_model(model_dir)
        if persistent:
            _persistent_model = model
            _persistent_model_dir = model_dir
            _persistent_tokenizer = tokenizer
            _persistent_prompt = None
    load_seconds = time.perf_counter() - load_started
    if model_reused:
        print("[sp] draft model: resident Qwen reused", file=sys.stderr)
    attn_module = _attention_module(model)
    original_sdpa = attn_module.scaled_dot_product_attention
    tokenize_started = time.perf_counter()
    draft_system = "" if args.exclude_system_from_draft else system
    if args.exclude_system_from_draft and system:
        print(
            "[sp] draft context: target system omitted; it remains byte-exact "
            "in target output",
            file=sys.stderr,
        )
    ids, offsets, rendered, stable_tokens = _draft_tokens_and_offsets(
        tokenizer, draft_system, messages, prompt, prompt_format
    )
    for message in messages:
        if message["eligible"]:
            draft_select_start = message["draft_start"] + (
                message["select_start"] - message["target_start"]
            )
            draft_select_end = message["draft_start"] + (
                message["select_end"] - message["target_start"]
            )
            message["select_token_indices"] = [
                i for i in message["draft_token_indices"]
                if offsets[i][1] > draft_select_start and
                   offsets[i][0] < draft_select_end
            ]
        else:
            message["select_token_indices"] = []
    tokenize_seconds = time.perf_counter() - tokenize_started
    S = len(ids)
    source_tokens = sum(len(m["select_token_indices"]) for m in messages)
    if source_tokens == 0:
        raise RuntimeError("compressible message content produced no draft tokens")
    draft_context_limit = (
        args.draft_context_limit or _configured_context_limit(model_dir)
    )
    if (draft_context_limit is not None and
            S + args.lookahead > draft_context_limit):
        print(
            f"[sp] skipped: draft prompt {S} + lookahead {args.lookahead} "
            f"exceeds Qwen context {draft_context_limit}; target prompt unchanged",
            file=sys.stderr,
        )
        _write_unchanged_prompt(prompt, args.out)
        return
    print(
        f"[sp] draft prompt: {S} tokens total | {source_tokens} source tokens | "
        f"format {prompt_format} | scope "
        f"{'last-message' if args.last_message_only else 'all-content'}",
        file=sys.stderr,
    )
    print(
        f"[sp] selection config: keep={args.keep:.3f} chunk={args.chunk} "
        f"lookahead={args.lookahead} pool={args.pool} "
        f"draft_ctx={draft_context_limit or 'unbounded'} "
        f"delimiter={args.delimiter!r}",
        file=sys.stderr,
    )

    prefill_chunk = args.prefill_chunk or S
    cached_tokens = 0
    cache = None
    stable_cache = None
    commit_seconds = 0.0
    if persistent and _persistent_prompt is not None:
        prior_ids = _persistent_prompt["ids"]
        if (len(prior_ids) <= stable_tokens and
                ids[:len(prior_ids)] == prior_ids):
            cache = copy.deepcopy(_persistent_prompt["cache"])
            cached_tokens = len(prior_ids)
    if cache is None:
        cache = make_prompt_cache(model)
    elif cached_tokens == stable_tokens and stable_tokens > 0:
        commit_started = time.perf_counter()
        stable_cache = copy.deepcopy(cache)
        commit_seconds += time.perf_counter() - commit_started
    new_tokens = S - cached_tokens
    print(
        f"[sp] draft KV cache: {'hit' if cached_tokens else 'miss'} | "
        f"cached={cached_tokens} new={new_tokens} total={S} "
        f"reuse={100.0 * cached_tokens / S:.1f}%",
        file=sys.stderr,
    )
    print(f"[sp] streaming prefill in chunks of {prefill_chunk}", file=sys.stderr)
    prefill_started = time.perf_counter()
    next_logits = None
    boundaries = list(range(cached_tokens + prefill_chunk, S, prefill_chunk))
    if cached_tokens < stable_tokens < S:
        boundaries.append(stable_tokens)
    boundaries.append(S)
    boundaries = sorted(set(boundaries))
    start = cached_tokens
    for end in boundaries:
        if end <= start:
            continue
        chunk_started = time.perf_counter()
        x = mx.array([ids[start:end]])
        hidden = _text_backbone(model)(x, cache=cache)
        if end == S:
            next_logits = _project_last(model, hidden)
            mx.eval(hidden, next_logits)
        else:
            mx.eval(hidden)
        del hidden, x
        mx.clear_cache()
        chunk_seconds = time.perf_counter() - chunk_started
        cumulative_seconds = time.perf_counter() - prefill_started
        chunk_tokens = end - start
        processed_tokens = end - cached_tokens
        print(
            f"[sp] draft prefill chunk {end}/{S} ({100.0 * end / S:.1f}%) "
            f"chunk={chunk_tokens / chunk_seconds:.1f} tok/s "
            f"avg={processed_tokens / cumulative_seconds:.1f} tok/s "
            f"elapsed={cumulative_seconds:.2f}s | {_mlx_memory_text()}",
            file=sys.stderr,
        )
        start = end
        if persistent and end == stable_tokens and stable_tokens > 0:
            commit_started = time.perf_counter()
            stable_cache = copy.deepcopy(cache)
            commit_seconds += time.perf_counter() - commit_started
    draft_prefill_seconds = time.perf_counter() - prefill_started

    next_token = int(mx.argmax(next_logits).item())
    eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        eos_ids.add(eos_id)

    lookahead_ids = []
    lookahead_scores = []
    layer_scores = []
    scorer_sdpa = _make_scorer(original_sdpa, S, layer_scores)
    attn_module.scaled_dot_product_attention = scorer_sdpa
    score_started = time.perf_counter()
    print(
        f"[sp] lookahead scoring started: 0/{args.lookahead} | "
        f"{_mlx_memory_text()}",
        file=sys.stderr,
    )
    try:
        for _ in range(args.lookahead):
            if next_token in eos_ids:
                break
            step_started = time.perf_counter()
            scored_token = next_token
            layer_scores.clear()
            x = mx.array([[next_token]])
            hidden = _text_backbone(model)(x, cache=cache)
            next_logits = _project_last(model, hidden)
            mx.eval(hidden, next_logits, *layer_scores)
            if not layer_scores:
                raise RuntimeError("no full-attention layers were captured")

            step_score = layer_scores[0]
            for layer_score in layer_scores[1:]:
                step_score = mx.maximum(step_score, layer_score)
            mx.eval(step_score)
            lookahead_scores.append(step_score)
            lookahead_ids.append(next_token)
            next_token = int(mx.argmax(next_logits).item())
            del hidden, x, next_logits
            mx.clear_cache()
            step_seconds = time.perf_counter() - step_started
            score_elapsed = time.perf_counter() - score_started
            print(
                f"[sp] lookahead scoring step "
                f"{len(lookahead_ids)}/{args.lookahead} token={scored_token} "
                f"step={step_seconds:.2f}s elapsed={score_elapsed:.2f}s | "
                f"{_mlx_memory_text()}",
                file=sys.stderr,
            )
    except Exception as exc:
        print(
            f"[sp] lookahead scoring failed after "
            f"{len(lookahead_ids)}/{args.lookahead} steps: {exc}",
            file=sys.stderr,
        )
        raise
    finally:
        attn_module.scaled_dot_product_attention = original_sdpa
    score_seconds = time.perf_counter() - score_started

    if not lookahead_scores:
        raise RuntimeError("draft produced EOS before any valid lookahead token")

    lookahead_text = tokenizer.decode(lookahead_ids)
    print(
        f"[sp] lookahead: {len(lookahead_ids)}/{args.lookahead} tokens "
        f"{lookahead_ids} -> {lookahead_text!r} | "
        "sampling=greedy (temperature=0; draft scoring only)",
        file=sys.stderr,
    )

    selection_started = time.perf_counter()
    print(
        f"[sp] selection/compression started | {_mlx_memory_text()}",
        file=sys.stderr,
    )
    imp = mx.mean(mx.stack(lookahead_scores), axis=0)

    import numpy as np
    imp_np = np.array(imp.astype(mx.float32)).reshape(-1)

    pad = args.pool // 2
    kernel = np.full(args.pool, 1.0 / args.pool, dtype=np.float32)
    chunks = []
    structural_spans = []
    for message_index, message in enumerate(messages):
        if not message["eligible"]:
            continue
        indices = message["select_token_indices"]
        if not indices:
            continue
        local_scores = imp_np[indices]
        smoothed = np.convolve(
            np.pad(local_scores, (pad, pad)), kernel, mode="valid"
        )
        target_start = message["select_start"]
        target_end = message["select_end"]
        draft_start = message["draft_start"]
        message_structural = _message_structural_spans(
            message, prompt_format, target_start, target_end
        )
        structural_spans.extend(message_structural)

        for local_start in range(0, len(indices), args.chunk):
            local_end = min(local_start + args.chunk, len(indices))
            token_index = indices[local_start]
            if local_start == 0:
                char_start = target_start
            else:
                char_start = message["target_start"] + max(
                    0, offsets[token_index][0] - draft_start
                )
            if local_end == len(indices):
                char_end = target_end
            else:
                next_token = indices[local_end]
                char_end = message["target_start"] + max(
                    0, offsets[next_token][0] - draft_start
                )
            char_start = min(max(char_start, target_start), target_end)
            char_end = min(max(char_end, char_start), target_end)
            forced = any(
                char_end > struct_start and char_start < struct_end
                for struct_start, struct_end in message_structural
            )
            chunks.append({
                "message": message_index,
                "token_start": token_index,
                "token_end": indices[local_end - 1] + 1,
                "text_start": char_start,
                "text_end": char_end,
                "score": float(np.mean(smoothed[local_start:local_end])),
                "forced": forced,
            })

    candidates = [i for i, chunk in enumerate(chunks) if not chunk["forced"]]
    forced = [i for i, chunk in enumerate(chunks) if chunk["forced"]]
    keep_n = max(1, int(round(args.keep * len(candidates)))) if candidates else 0
    selected = sorted(
        candidates, key=lambda i: chunks[i]["score"], reverse=True
    )[:keep_n]
    kept = sorted(forced + selected,
                  key=lambda i: chunks[i]["text_start"])
    print(
        f"[sp] keeping {len(selected)}/{len(candidates)} selectable chunks "
        f"({args.keep:.0%} requested) + {len(forced)} structural chunks",
        file=sys.stderr,
    )

    eligible_ranges = sorted(
        (m["select_start"], m["select_end"])
        for m in messages if m["eligible"]
    )
    keep_ranges = []
    cursor = 0
    for start, end in eligible_ranges:
        if cursor < start:
            keep_ranges.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < len(prompt):
        keep_ranges.append((cursor, len(prompt)))
    keep_ranges.extend(structural_spans)
    keep_ranges.extend(
        (chunks[i]["text_start"], chunks[i]["text_end"])
        for i in kept
    )
    keep_ranges = sorted((lo, hi) for lo, hi in keep_ranges if hi > lo)
    merged_ranges = []
    for lo, hi in keep_ranges:
        if merged_ranges and lo <= merged_ranges[-1][1]:
            merged_ranges[-1] = (merged_ranges[-1][0],
                                  max(merged_ranges[-1][1], hi))
        else:
            merged_ranges.append((lo, hi))
    compressed = f" {args.delimiter} ".join(
        prompt[lo:hi] for lo, hi in merged_ranges
    )
    selection_seconds = time.perf_counter() - selection_started
    del cache, imp, lookahead_scores, layer_scores
    mx.clear_cache()

    committed_cached = 0
    committed_new = 0
    if persistent and prompt_format in {"deepseek", "glm"}:
        if stable_tokens <= 0:
            _persistent_prompt = None
            print(
                "[sp] draft KV commit: skipped; no reusable logical-prefix "
                "boundary",
                file=sys.stderr,
            )
        else:
            if stable_cache is None:
                raise RuntimeError("draft stable-prefix cache was not captured")
            committed_cached = min(cached_tokens, stable_tokens)
            committed_new = stable_tokens - committed_cached
            _persistent_prompt = {
                "ids": ids[:stable_tokens],
                "cache": stable_cache,
            }
            print(
                f"[sp] draft KV commit: cached={committed_cached} "
                f"new={committed_new} total={stable_tokens} "
                "source=logical-prefix",
                file=sys.stderr,
            )
        mx.clear_cache()

    write_started = time.perf_counter()
    if args.out:
        with open(args.out, "w") as f:
            f.write(compressed)
    if args.scores:
        with open(args.scores, "w") as f:
            json.dump({
                "model": model_dir,
                "draft_prompt_tokens": S,
                "source_tokens": source_tokens,
                "prompt_format": prompt_format,
                "scope": "last-message" if args.last_message_only else "all-content",
                "exclude_system_from_draft": args.exclude_system_from_draft,
                "protect_prefix_bytes": args.protect_prefix_bytes,
                "lookahead_ids": lookahead_ids,
                "lookahead_text": lookahead_text,
                "pool": args.pool,
                "chunk_size": args.chunk,
                "chunks": len(chunks),
                "selected_chunks": selected,
                "forced_chunks": forced,
                "chunks_detail": chunks,
                "structural_spans": structural_spans,
                "output_spans": merged_ranges,
            }, f)
    selection_seconds += time.perf_counter() - write_started
    total_seconds = time.perf_counter() - total_started
    print(f"[sp] compressed length: {len(compressed)} chars", file=sys.stderr)
    print(
        f"[sp] selection/compression finished in {selection_seconds:.2f}s | "
        f"{_mlx_memory_text()}",
        file=sys.stderr,
    )
    print(
        f"[sp] timing: load {load_seconds:.2f}s | tokenize {tokenize_seconds:.2f}s | "
        f"draft prefill {draft_prefill_seconds:.2f}s "
        f"({new_tokens / draft_prefill_seconds:.1f} new draft tok/s; "
        f"{cached_tokens} cached) | "
        f"lookahead score {score_seconds:.2f}s "
        f"({len(lookahead_ids) / score_seconds:.1f} tok/s) | "
        f"draft KV commit {commit_seconds:.2f}s "
        f"({committed_new} new; {committed_cached} cached) | "
        f"select+write {selection_seconds:.2f}s | "
        f"total {total_seconds:.2f}s",
        file=sys.stderr,
    )
    if not args.out:
        print(compressed)


def worker_main():
    global _persistent_prompt
    base_argv = sys.argv[2:]
    response_fd = int(os.environ.get("DS4_SPEC_WORKER_RESPONSE_FD", "1"))
    response = os.fdopen(response_fd, "w", buffering=1, closefd=False)
    print("[sp] persistent draft worker started", file=sys.stderr)
    for line in sys.stdin:
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 5:
            print("[sp] invalid persistent-worker request", file=sys.stderr)
            response.write("ERR\n")
            continue
        prompt_file, out_file, protect, system_file, min_source_bytes = fields
        request_argv = base_argv + [
            "--prompt-file", prompt_file,
            "--out", out_file,
            "--protect-prefix-bytes", protect,
            "--min-source-bytes", min_source_bytes,
        ]
        if system_file != "-":
            with open(system_file, "r") as f:
                request_argv += ["--system", f.read()]
        try:
            main(request_argv, persistent=True)
        except BaseException:
            traceback.print_exc(file=sys.stderr)
            _persistent_prompt = None
            response.write("ERR\n")
        else:
            response.write("OK\n")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker_main()
    else:
        main()

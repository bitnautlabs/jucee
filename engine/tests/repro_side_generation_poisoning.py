#!/usr/bin/env python3
import json, sys, urllib.request

PORT = sys.argv[1] if len(sys.argv) > 1 else "8000"
BASE = f"http://127.0.0.1:{PORT}/v1/chat/completions"
MODEL = "qwen3.8-flash-next-chat"

BIG = ("static analysis report line {n}: the allocator reuses the arena only "
       "after the fence pointer is cleared; see the note about the deferred "
       "reclaim path in the scheduler. " * 4)

def chat(messages, max_tokens=64, tag=""):
    body = json.dumps({"model": MODEL, "messages": messages,
                       "max_tokens": max_tokens, "stream": False}).encode()
    req = urllib.request.Request(BASE, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.load(r)
    usage = out.get("usage", {})
    print(f"[{tag}] completion_tokens={usage.get('completion_tokens')} "
          f"prompt_tokens={usage.get('prompt_tokens')}")
    return out["choices"][0]["message"]["content"]

blob = "\n".join(BIG.format(n=i) for i in range(60))

conv = [{"role": "system", "content": "You are a terse coding assistant."},
        {"role": "user", "content": f"Here is the report:\n{blob}\n\nSummarize the allocator issue in one sentence."}]

reply_a = chat(conv, tag="A real turn")
conv += [{"role": "assistant", "content": reply_a}]

side = conv + [{"role": "user", "content":
                "Generate a five-word title for this conversation. Reply with the title only."}]
chat(side, max_tokens=12, tag="B side generation")

turn_c = conv + [{"role": "user", "content": "Which line numbers mention the fence pointer?"}]
chat(turn_c, tag="C next real turn")

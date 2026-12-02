#!/usr/bin/env python3
"""Exercise sampled Qwen decode while another resident slot prefills.

Uses the running test server; does not launch or stop models. This is an
error/transition smoke check, not a quality or throughput qualification.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

from metal_generation_bench import context_prefix, post_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    barrier = threading.Barrier(2)
    corpus = Path(__file__).with_name("promessi_sposi.txt").read_text()

    def run(index):
        payload = {
            "model": "qwen3.8-flash-next",
            "messages": [{"role": "user", "content":
                context_prefix(corpus, 1024 if index == 0 else 4096) +
                "Write a detailed implementation guide for a C hash table, "
                "including collision handling, resizing, and example tests."}],
            "max_tokens": 256, "temperature": 0.7, "top_k": 40,
            "top_p": 0.9, "min_p": 0.0, "seed": 1234 + index,
            "stream": True, "stream_options": {"include_usage": True},
        }
        barrier.wait(timeout=30)
        result = post_stream(args.base_url.rstrip("/") + "/v1/chat/completions",
                             payload, 1800, "")
        result["request"] = index
        return result

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, range(2)))
    document = {"elapsed_s": time.monotonic() - started, "runs": results,
                "temperature": 0.7, "top_k": 40,
                "purpose": "concurrent sampled decode/prefill smoke only"}
    Path(args.output).write_text(json.dumps(document, indent=2) + "\n")
    for result in results:
        print(f"request={result['request']} prompt={result['prompt_tokens']} "
              f"generated={result['completion_tokens']} finish={result['finish_reason']} "
              f"wall_decode_tps={result['decode_tokens_per_second']:.2f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check target output identity and execute the narrowly validated FNV function.

This is a regression test for this coding case, not a general quality score.
Only the expected straight-line FNV loop is admitted before compiling model code.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile


def function(output):
    start = output.rfind('uint64_t fnv1a(')
    if start < 0:
        raise ValueError('No emitted FNV function')
    opening = output.index('{', start)
    depth = 0
    for end in range(opening, len(output)):
        depth += (output[end] == '{') - (output[end] == '}')
        if depth == 0:
            code = output[start:end + 1]
            break
    else:
        raise ValueError('Unclosed function')
    pattern = (r'uint64_t fnv1a\(const unsigned char \*p, size_t n\)\s*\{\s*'
               r'uint64_t (\w+)\s*=\s*(?:0x[\da-fA-F]+|\d+)[uUlL]*;\s*'
               r'for\s*\(size_t (\w+)\s*=\s*0;\s*\2\s*<\s*n;\s*\2\+\+\)\s*\{\s*'
               r'\1\s*\^=\s*p\[\2\];\s*'
               r'\1\s*\*=\s*(?:0x[\da-fA-F]+|\d+)[uUlL]*;\s*\}\s*'
               r'return\s+\1;\s*\}')
    if not re.fullmatch(pattern, code):
        raise ValueError('Function outside the admitted FNV grammar; inspect manually')
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('corrected', type=Path)
    args = parser.parse_args()
    target, corrected = [json.loads(p.read_text()) for p in (args.target, args.corrected)]
    keyed = lambda doc: {(r['case'], r['context_target_tokens'], r['repeat'], r['seed']): r
                         for r in doc['runs']}
    left, right = keyed(target), keyed(corrected)
    if left.keys() != right.keys():
        raise ValueError('Unmatched benchmark cells')
    results = []
    for key in left:
        a, b = left[key], right[key]
        same = (a['prompt_tokens'] == b['prompt_tokens'] and a['output'] == b['output']
                and a['completion_tokens'] == b['completion_tokens'])
        code = function(b['output'])
        data = [(i * 73 + 19) % 256 for i in range(257)]
        expected = []
        value = 0xcbf29ce484222325
        for n in range(258):
            expected.append(value)
            if n < len(data):
                value = ((value ^ data[n]) * 0x100000001b3) & ((1 << 64) - 1)
        harness = ('#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\n' + code
                   + '\nint main(void) { unsigned char p[] = {' + ','.join(map(str, data))
                   + '}; for(size_t n=0;n<=sizeof(p);n++) '
                     'printf("%llu\\n",(unsigned long long)fnv1a(p,n)); return 0; }\n')
        with tempfile.TemporaryDirectory(prefix='ds4-fnv-correction-') as temporary:
            root = Path(temporary)
            source, binary = root / 'fnv.c', root / 'fnv'
            source.write_text(harness)
            subprocess.run(['cc', '-std=c99', '-O2', '-Wall', '-Wextra', '-Werror',
                            str(source), '-o', str(binary)], check=True, timeout=30)
            actual = list(map(int, subprocess.check_output([str(binary)], text=True, timeout=5).splitlines()))
        results.append({'prompt_tokens': b['prompt_tokens'], 'target_output_identical': same,
                        'executed_fnv_cases': len(expected), 'fnv_all_pass': actual == expected,
                        'decode_tokens_per_second': b['decode_tokens_per_second'],
                        'decode_s': b['decode_s'], 'ttft_s': b['ttft_s']})
    print(json.dumps({'scope': 'matched greedy outputs and executed FNV coding regression only',
                      'results': results}, indent=2))
    return 0 if all(r['target_output_identical'] and r['fnv_all_pass'] for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())

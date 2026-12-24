#!/usr/bin/env python3
"""Serial paired compression-policy screening; never execute unrestricted model code."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.request

from check_dspark_correction import function


def post(url, payload):
    req = urllib.request.Request(url + '/v1/chat/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as response:
        result = json.load(response)
    return result, time.monotonic() - start


def check_code(code, offset=0xcbf29ce484222325, multiplier=0x100000001b3):
    code = re.sub(r'\(uint64_t\)\s*p\[', 'p[', code)
    try:
        admitted = function(code)
    except (ValueError, IndexError) as error:
        return {'qualified': False, 'reason': str(error)}
    data = [(i * 73 + 19) % 256 for i in range(257)]
    expected, value = [], offset
    for n in range(258):
        expected.append(value)
        if n < len(data):
            value = ((value ^ data[n]) * multiplier) & ((1 << 64) - 1)
    harness = ('#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\n'
        + admitted + '\nint main(void){unsigned char p[]={' + ','.join(map(str, data))
        + '};for(size_t n=0;n<=sizeof(p);n++)printf("%llu\\n",'
          '(unsigned long long)fnv1a(p,n));return 0;}\n')
    with tempfile.TemporaryDirectory(prefix='ds4-prefill-fnv-') as tmp:
        source, binary = Path(tmp) / 'fnv.c', Path(tmp) / 'fnv'
        source.write_text(harness)
        subprocess.run(['cc', '-std=c99', '-O2', str(source), '-o', str(binary)],
                       check=True, timeout=30, capture_output=True)
        actual = list(map(int, subprocess.check_output([str(binary)],
                         text=True, timeout=5).splitlines()))
    return {'qualified': True, 'passed': actual == expected, 'tests': len(expected)}


def payload(model, context, corpus, coding=False):
    filler = (corpus * (context * 4 // len(corpus) + 1))[:context * 4]
    result = ('File: fnv.c\nRequired offset basis: 14695981039346656037\n'
        'The following is an unrelated source listing; do not copy it.\n'
        + filler + '\nEND UNRELATED LISTING\n'
        'Required multiplier: 1099511628211\n'
        'Broken code: uint64_t fnv1a(const unsigned char *p, size_t n) { return 0; }\n'
        'Repair it using XOR then unsigned multiplication for every byte.\n'
        'Use a size_t index initialized to 0 and incremented with i++.\n')
    if coding:
        middle = len(filler)//2
        result = (filler[:middle] + '\nFile: fnv.c\n```c\n'
            'uint64_t fnv1a(const unsigned char *p, size_t n) {\n'
            '    uint64_t state = 15172269451513225073ULL;\n'
            '    for (size_t i = 0; i < n; i++) {\n'
            '        state += p[i];\n'
            '        state *= 1099511627791ULL;\n'
            '    }\n    return state;\n}\n```\n'
            'Error: fnv1a uses addition; required operation is XOR before multiplication.\n'
            'Preserve both project-specific constants exactly.\n' + filler[middle:])
    messages = [
        {'role': 'system', 'content': 'You are repairing C code. Use submit_fix to submit '
         'one complete function, not prose. Preserve the exact requested signature. '
         'Read constants from the tool result. Use uint64_t state and a braced for loop.'},
        {'role': 'user', 'content': 'Read fnv.c and repair fnv1a. Submit the complete '
         'uint64_t fnv1a(const unsigned char *p, size_t n) function.' +
         (' Change addition to XOR; preserve both project-specific constants exactly.' if coding else '')},
        {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'call_read_fixture',
         'type': 'function', 'function': {'name': 'read', 'arguments': '{"path":"fnv.c"}'}}]},
        {'role': 'tool', 'tool_call_id': 'call_read_fixture', 'content': result}]
    tools = [{'type': 'function', 'function': {'name': name, 'description': description,
             'parameters': {'type': 'object', 'properties': {field: {'type': 'string'}},
                            'required': [field], 'additionalProperties': False}}}
             for name, field, description in (
                 ('read', 'path', 'Read a source file.'),
                 ('submit_fix', 'replacement', 'Submit the complete repaired C function.'))]
    return {'model': model, 'messages': messages, 'tools': tools, 'stream': False,
            'temperature': 0, 'top_k': 0, 'seed': 42, 'think': False, 'max_tokens': 512}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--models-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--models', default='glm,deepseek')
    p.add_argument('--contexts', default='32768,65536,100000')
    p.add_argument('--port', type=int, default=18946)
    p.add_argument('--coding-context', action='store_true')
    a = p.parse_args()
    if subprocess.run(['pgrep', '-x', 'jucee-engine'], capture_output=True).returncode == 0:
        raise RuntimeError('Another local jucee-engine is running')
    try:
        with urllib.request.urlopen('http://127.0.0.1:8000/instance', timeout=2) as r:
            if json.load(r)['state'] not in ('off', 'failed'):
                raise RuntimeError('Jucee is not idle')
    except OSError:
        pass
    a.output.mkdir(parents=True, exist_ok=True)
    corpus = (Path(__file__).parent.parent /
              ('rax.c' if a.coding_context else 'ds4_spec_prefill.c')).read_text()
    targets = {'glm': a.models_dir / 'GLM-5.3-Flash-Q2.gguf',
               'deepseek': next(a.models_dir.glob('DeepSeek-V4-Flash-Layers*.gguf'))}
    url = f'http://127.0.0.1:{a.port}'
    roots = {'baseline': a.baseline.resolve(), 'candidate': a.candidate.resolve()}
    manifest = {'started': time.time(), 'builds': {}, 'runs': [],
                'scope': 'synthetic long source/tool-result FNV repair, greedy, cold and follow-up; not general coding quality'}
    offset = 15172269451513225073 if a.coding_context else 0xcbf29ce484222325
    multiplier = 1099511627791 if a.coding_context else 0x100000001b3
    manifest['quality_constants'] = {'offset': offset, 'multiplier': multiplier}
    manifest['coding_context'] = a.coding_context
    for label, root in roots.items():
        manifest['builds'][label] = {'commit': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
            'binary_sha256': hashlib.sha256((root / 'jucee-engine').read_bytes()).hexdigest()}
    def save():
        (a.output / 'results.json').write_text(json.dumps(manifest, indent=2) + '\n')
    save()
    for model in a.models.split(','):
        for ci, context in enumerate(map(int, a.contexts.split(','))):
            request = payload(model, context, corpus, a.coding_context)
            (a.output / f'{model}-{context}-request.json').write_text(json.dumps(request, indent=2))
            order = ('baseline', 'candidate') if ci % 2 == 0 else ('candidate', 'baseline')
            for variant in order:
                label = f'{model}-{context}-{variant}'
                argv = [str(roots[variant] / 'jucee-engine'), '--model', str(targets[model]),
                        '--ctx', '131072', '--host', '127.0.0.1', '--port', str(a.port),
                        '--spec-prefill', '--spec-prefill-model',
                        str(a.models_dir / 'Qwen3.5-0.8B-Q4_K_M.gguf'),
                        '--spec-prefill-draft-ctx', '131072', '--spec-prefill-min-bytes', '8192']
                record = {'label': label, 'model': model, 'context_target': context,
                          'variant': variant, 'argv': argv, 'status': 'running', 'turns': []}
                manifest['runs'].append(record)
                save()
                print('START ' + label, flush=True)
                logpath = a.output / f'{label}.log'
                with logpath.open('w') as log:
                    process = subprocess.Popen(argv, cwd=roots[variant], stdout=log, stderr=log)
                    try:
                        deadline = time.monotonic() + 420
                        while True:
                            if process.poll() is not None:
                                raise RuntimeError('Server exited before ready')
                            try:
                                with urllib.request.urlopen(url + '/v1/models', timeout=2) as r:
                                    json.load(r)
                                break
                            except OSError:
                                if time.monotonic() > deadline:
                                    raise RuntimeError('Readiness timeout')
                                time.sleep(1)
                        for turn in ('cold', 'followup'):
                            response, elapsed = post(url, request)
                            (a.output / f'{label}-{turn}.json').write_text(json.dumps(response, indent=2))
                            choice = response['choices'][0]
                            message = choice['message']
                            calls = message.get('tool_calls', [])
                            valid = (choice['finish_reason'] == 'tool_calls' and len(calls) == 1
                                     and calls[0]['function']['name'] == 'submit_fix')
                            quality = {'qualified': False, 'reason': 'Expected one submit_fix call'}
                            if valid:
                                arguments = json.loads(calls[0]['function']['arguments'])
                                quality = check_code(arguments.get('replacement', ''), offset, multiplier)
                            text = logpath.read_text(errors='replace')
                            ttft = re.findall(r'TTFT\(first generated token\)=([\d.]+)s', text)
                            decode = re.findall(r'decoding chunk=[\d.]+ t/s avg=([\d.]+) t/s', text)
                            compression = re.findall(r'tokens=(\d+)->(\d+) reduction=([\d.]+)%', text)
                            item = {'turn': turn, 'elapsed_s': elapsed, 'usage': response.get('usage'),
                                    'finish': choice['finish_reason'], 'valid_tool': valid, 'quality': quality,
                                    'server_ttft_s': float(ttft[-1]) if ttft else None,
                                    'server_decode_tps': float(decode[-1]) if decode else None,
                                    'compression': compression[-1] if compression else None}
                            record['turns'].append(item)
                            save()
                            print('RESULT ' + label + ' ' + json.dumps(item), flush=True)
                            if not valid:
                                break
                            request = dict(request, messages=request['messages'] + [message,
                                {'role': 'tool', 'tool_call_id': calls[0]['id'],
                                 'content': 'Validation finished. Submit the same complete function once more.'}])
                        record['status'] = 'complete'
                    except Exception as error:
                        record['status'] = 'failed'
                        record['error'] = str(error)
                        raise
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait(timeout=10)
                        record['exit_code'] = process.returncode
                        save()
                request = payload(model, context, corpus, a.coding_context)
    manifest['ended'] = time.time()
    save()


if __name__ == '__main__':
    main()

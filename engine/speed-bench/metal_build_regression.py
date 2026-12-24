#!/usr/bin/env python3
"""Serial, model-matched baseline/candidate server regression screening.

One large model at a time. Retain outputs, stderr, hashes and complete argv.
Separate-process screening is directional, not a statistical speed claim.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def app_port():
    try:
        return int(Path.home().joinpath('.jucee', 'port').read_text().strip())
    except (OSError, ValueError):
        return 8000 if any(Path.home().joinpath(d, 'models.ini').exists() for d in ('.jucee', '.ds4')) else 47291


def app_idle():
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{app_port()}/instance', timeout=2) as response:
            state = json.load(response).get('state')
        if state not in ('off', 'failed'):
            raise RuntimeError(f'Jucee model state is {state}; refusing another large model')
    except OSError:
        pass


def report(output):
    rows = ['# GLM / DeepSeek build regression screening', '',
            'Decode is client-observed tokens/s after the first streamed token. '
            'TTFT includes prefill. Temperature 0; one short warmup per process. '
            'These separate-process measurements do not control thermal/run-order drift.', '',
            '| Model | Mode | Actual prompt tokens | Baseline decode | Candidate decode | Change | Output identical | TTFT baseline / candidate (s) |',
            '| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |']
    for model in ('glm', 'deepseek'):
        for mode in ('serial', 'spec'):
            paths = [output / f'{model}-{build}-{mode}.json' for build in ('baseline', 'candidate')]
            if not all(path.exists() for path in paths):
                continue
            documents = [json.loads(path.read_text()) for path in paths]
            def keyed(document):
                return {(r['case'], r['context_target_tokens'], r['repeat'], r['seed']): r for r in document['runs']}
            left, right = map(keyed, documents)
            if left.keys() != right.keys():
                raise RuntimeError('Comparison cells differ')
            for key in sorted(left):
                a, b = left[key], right[key]
                same_prompt = a['prompt_tokens'] == b['prompt_tokens']
                same_output = a['output'] == b['output'] and a['completion_tokens'] == b['completion_tokens']
                x, y = a['decode_tokens_per_second'], b['decode_tokens_per_second']
                context = str(a['prompt_tokens']) if same_prompt else f"{a['prompt_tokens']} / {b['prompt_tokens']} (DIFFER)"
                rows.append(f"| {model} | {mode} | {context} | {x:.2f} | {y:.2f} | {100*(y/x-1):+.2f}% | {'yes' if same_output else 'NO'} | {a['ttft_s']:.2f} / {b['ttft_s']:.2f} |")
    rows += ['', 'Changed output is not evidence of equal quality. Small or drifting '
             'speed differences require a counterbalanced confirmation before attribution.', '']
    (output / 'comparison.md').write_text('\n'.join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--glm', type=Path, required=True)
    parser.add_argument('--deepseek', type=Path, required=True)
    parser.add_argument('--support', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', default='glm,deepseek')
    parser.add_argument('--contexts', default='32768,65536')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--port', type=int, default=18942)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--mode', choices=('both', 'serial', 'spec'), default='both')
    parser.add_argument('--reverse-order', action='store_true')
    args = parser.parse_args()
    if args.report_only:
        report(args.output)
        return
    if subprocess.run(['pgrep', '-x', 'jucee-engine'], capture_output=True).returncode == 0:
        raise RuntimeError('Another jucee-engine exists; stop it explicitly before benchmarking')
    args.output.mkdir(parents=True, exist_ok=True)
    roots = {'baseline': args.baseline.resolve(), 'candidate': args.candidate.resolve()}
    client = Path(__file__).with_name('metal_generation_bench.py').resolve()
    corpus = Path(__file__).with_name('promessi_sposi.txt').resolve()
    manifest = {'started_unix': time.time(), 'builds': {}, 'runs': []}
    for name, root in roots.items():
        manifest['builds'][name] = {
            'source': str(root),
            'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
            'tracked_status': subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=root, text=True),
            'server_sha256': digest(root / 'jucee-engine'),
        }
    def save():
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    save()
    for model_name in args.models.split(','):
        if model_name not in ('glm', 'deepseek'):
            raise ValueError(f'Unknown model {model_name}')
        model = getattr(args, model_name).resolve()
        variants = ([('baseline', False), ('baseline', True), ('candidate', True), ('candidate', False)]
                    if model_name == 'glm' else
                    [('candidate', False), ('candidate', True), ('baseline', True), ('baseline', False)])
        if args.mode != 'both':
            variants = [(build, spec) for build, spec in variants if spec == (args.mode == 'spec')]
        if args.reverse_order:
            variants.reverse()
        for build, speculation in variants:
            app_idle()
            if subprocess.run(['pgrep', '-x', 'jucee-engine'], capture_output=True).returncode == 0:
                raise RuntimeError('A competing model process appeared')
            label = f'{model_name}-{build}-{"spec" if speculation else "serial"}'
            root = roots[build]
            command = [str(root / 'jucee-engine'), '--model', str(model), '--ctx', '262144',
                       '--host', '127.0.0.1', '--port', str(args.port)]
            if model_name == 'deepseek':
                command += ['--prefill-chunk', '2048']
            if speculation:
                command += ['--mtp'] if model_name == 'glm' else ['--dspark', '--mtp-model', str(args.support.resolve())]
            record = {'label': label, 'command': command, 'started_unix': time.time(), 'status': 'starting'}
            manifest['runs'].append(record)
            save()
            print(f'START {label}', flush=True)
            with (args.output / f'{label}-server.log').open('w') as server_log:
                process = subprocess.Popen(command, cwd=root, stdout=server_log, stderr=subprocess.STDOUT)
                try:
                    deadline = time.monotonic() + 420
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError(f'{label} server exited {process.returncode}')
                        try:
                            with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/v1/models', timeout=2) as response:
                                json.load(response)
                            break
                        except OSError:
                            if time.monotonic() > deadline:
                                raise RuntimeError(f'{label} readiness timeout')
                            time.sleep(1)
                    common = [sys.executable, str(client), '--base-url', f'http://127.0.0.1:{args.port}',
                              '--model', model_name, '--cases', 'code', '--corpus', str(corpus),
                              '--warmup', '0', '--temperature', '0', '--top-k', '0']
                    with (args.output / f'{label}-bench.log').open('w') as bench_log:
                        subprocess.run(common + ['--label', label + '-warmup', '--contexts', '0', '--max-tokens', '32',
                                                '--repeats', '1', '--output', str(args.output / f'{label}-warmup.json')],
                                       cwd=root, stdout=bench_log, stderr=subprocess.STDOUT, check=True)
                        subprocess.run(common + ['--label', label, '--contexts', args.contexts, '--max-tokens', '256',
                                                '--repeats', str(args.repeats), '--output', str(args.output / f'{label}.json')],
                                       cwd=root, stdout=bench_log, stderr=subprocess.STDOUT, check=True)
                    result = json.loads((args.output / f'{label}.json').read_text())
                    for cell in result['summary']:
                        print(f"RESULT {label} prompt={cell['prompt_tokens_median']} decode={cell['decode_tokens_per_second_median']:.2f} TTFT_ms={cell['ttft_ms_median']:.0f}", flush=True)
                    record['status'] = 'complete'
                    report(args.output)
                except Exception as error:
                    record['status'] = 'failed'
                    record['error'] = str(error)
                    raise
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=10)
                    record['server_exit'] = process.returncode
                    record['ended_unix'] = time.time()
                    save()
    manifest['ended_unix'] = time.time()
    save()
    report(args.output)


if __name__ == '__main__':
    main()

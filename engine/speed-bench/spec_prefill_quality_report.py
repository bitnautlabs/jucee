#!/usr/bin/env python3
import json
from pathlib import Path
import sys

from spec_prefill_quality_bench import check_code


def main():
    root = Path(sys.argv[1])
    data = json.loads((root / 'results.json').read_text())
    checks = []
    cells = {}
    for run in data['runs']:
        if run['status'] != 'complete':
            continue
        for turn in run['turns']:
            path = root / f"{run['label']}-{turn['turn']}.json"
            response = json.loads(path.read_text())
            calls = response['choices'][0]['message'].get('tool_calls', [])
            quality = {'qualified': False, 'reason': 'No unique submit_fix call'}
            if len(calls) == 1 and calls[0]['function']['name'] == 'submit_fix':
                arguments = json.loads(calls[0]['function']['arguments'])
                quality = check_code(arguments.get('replacement', ''),
                    **data.get('quality_constants', {}))
            item = dict(turn, quality=quality, label=run['label'])
            checks.append(item)
            cells.setdefault((run['model'], run['context_target'], turn['turn']), {})[
                run['variant']] = item
    (root / 'quality-rechecked.json').write_text(json.dumps(checks, indent=2) + '\n')
    rows = ['# Speculative-prefill recent-context screening', '',
            'Same target/draft GGUF, keep=0.25, greedy sampling, no MTP/DSpark. '
            'One serial run per cell; baseline-first when only one context is tested. '
            'Separate-process timing includes uncontrolled thermal/residency drift; '
            'this is not a statistically qualified speed claim.', '',
            'Quality is a synthetic long-source/tool-result FNV repair and one continued '
            'tool turn, not general agent quality. Each admitted function is compiled '
            'and checked for 258 input lengths. A harmless unsigned-byte-to-uint64_t '
            'cast is normalized before the narrow safety grammar is applied. '
            'The coding-context fixture uses custom (nonstandard) constants in a complete '
            'middle-of-message function; memorized standard FNV cannot pass. '
            'For the earlier byte-window fixture only, this report supersedes runtime '
            'checks that did not yet admit that cast.', '',
            '| Model | Raw cold tokens | Turn | Cold evaluated base/new | TTFT base/new (s) | Change | Decode base/new (tok/s) | FNV base/new |',
            '| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |']
    for (model, context, turn), pair in sorted(cells.items()):
        if set(pair) != {'baseline', 'candidate'}:
            continue
        a, b = pair['baseline'], pair['candidate']
        ta, tb = a['server_ttft_s'], b['server_ttft_s']
        if turn == 'cold' and a['usage']['prompt_tokens'] != b['usage']['prompt_tokens']:
            raise ValueError('Cold prompt token mismatch')
        raw = cells[(model, context, 'cold')]['baseline']['usage']['prompt_tokens']
        cold = cells[(model, context, 'cold')]
        evaluated = ' / '.join(cold[v]['compression'][1] for v in ('baseline', 'candidate'))
        quality = lambda x: ('WRONG TOOL' if not x['valid_tool'] else
                             '258/258' if x['quality'].get('passed') else
                             'FAIL' if x['quality'].get('qualified') else 'unqualified')
        rows.append(f"| {model} | {raw} | {turn} | {evaluated} | {ta:.3f} / {tb:.3f} | "
                    f"{100*(tb/ta-1):+.1f}% | {a['server_decode_tps']:.2f} / "
                    f"{b['server_decode_tps']:.2f} | {quality(a)} / {quality(b)} |")
    rows += ['', 'Follow-up client histories include each build’s actual preceding '
             'response, so they may differ in token count; they are not byte-identical '
             'prompt comparisons. Cached-prefix usage is retained in results.json. '
             'Compression tuples there describe the latest compression event, which '
             'may be the cold turn; consult server logs for follow-up evaluated counts.', '']
    text = '\n'.join(rows)
    (root / 'comparison.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()

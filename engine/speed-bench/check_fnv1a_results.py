#!/usr/bin/env python3
"""Check constants in the retained FNV-1a coding case, without executing code.

This is a narrow task-quality check, not a general model evaluation.
"""
import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    rows = []
    for build in ('baseline', 'candidate'):
        for mode in ('serial', 'spec'):
            document = json.loads((args.results / f'deepseek-{build}-{mode}.json').read_text())
            for run in document['runs']:
                code = run['output'].rsplit('uint64_t fnv1a', 1)[-1]
                initializers = re.findall(r'uint64_t\s+\w+\s*=\s*(0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*\s*;', code)
                multipliers = re.findall(r'\w+\s*\*=\s*(0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*\s*;', code)
                offset = int(initializers[0], 0) if initializers else None
                prime = int(multipliers[0], 0) if multipliers else None
                rows.append({'build': build, 'mode': mode,
                             'prompt_tokens': run['prompt_tokens'],
                             'offset_basis': offset, 'prime': prime,
                             'expected_offset_basis': 0xcbf29ce484222325,
                             'expected_prime': 0x100000001b3,
                             'constants_match': offset == 0xcbf29ce484222325 and prime == 0x100000001b3})
    print(json.dumps({'method': 'static constants only; generated code is not executed',
                      'checks': rows}, indent=2))


if __name__ == '__main__':
    main()

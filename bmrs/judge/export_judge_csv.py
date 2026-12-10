#!/usr/bin/env python3
"""Export task -> answer-ID -> judgment JSON to the july/llm_data.csv schema.

Uses judge verdicts, not human evaluation labels. Keeps unresolved results as
UNKNOWN/ERROR/MISSING unless --binary-only is selected. `run` preserves the
source answer ID; `prompt` preserves prompt_id. No model/strategy aggregation.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


MODEL_NAMES = [
    'LLaVA-v1.5 7B', 'LLaVA-v1.5 13B', 'LLaVA-v1.6 7B',
    'LLaVA-v1.6 34B', 'InternVL-3.5', 'Qwen-3-VL', 'GeoChat',
    'EarthDial', 'TeoChat', 'SkySenseGPT', 'LHRS-Bot', 'VHM',
    'RS-LLaVA', 'RS-EoT',
]
MODEL_ALIASES = {name.casefold(): name for name in MODEL_NAMES}
MODEL_ALIASES.update({
    'lhrs': 'LHRS-Bot', 'skysense': 'SkySenseGPT',
    'qwen3vl': 'Qwen-3-VL',
})
FIELDS = ['', 'model', 'strategy', 'prompt', 'run', 'task', 'correctness']


def convert_rows(data, binary_only=False):
    rows = []
    counts = Counter()
    for task, answers in data.items():
        for uid, answer in answers.items():
            raw_model = answer['modelname'].strip()
            # Preserve new/shuffled model names instead of rejecting valid runs.
            model = MODEL_ALIASES.get(raw_model.casefold(), raw_model)
            judgment = answer.get('jev_evaluation') or {}
            status = judgment.get('status')
            verdict = judgment.get('verdict')
            if not judgment:
                correctness = 'MISSING'
            elif status != 'ok':
                correctness = 'ERROR'
            elif verdict in ('CORRECT', 'INCORRECT', 'UNKNOWN'):
                correctness = {'CORRECT': 'True', 'INCORRECT': 'False',
                               'UNKNOWN': 'UNKNOWN'}[verdict]
            else:
                raise ValueError(f'Unexpected verdict {verdict!r}: {task}/{uid}')
            counts[correctness] += 1
            if binary_only and correctness not in ('True', 'False'):
                continue
            rows.append({
                '': len(rows), 'model': model, 'strategy': answer['strategy'],
                'prompt': answer.get('prompt_id', 'null'), 'run': uid,
                'task': Path(task).stem, 'correctness': correctness,
            })
    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, help='Default: input path with .csv suffix')
    parser.add_argument('--binary-only', action='store_true',
                        help='Exclude UNKNOWN, ERROR and missing judgments; report counts')
    args = parser.parse_args()
    output = args.output or args.input.with_suffix('.csv')
    if output.resolve() == args.input.resolve():
        parser.error('Output must differ from input')
    with args.input.open(encoding='utf-8') as source:
        rows, counts = convert_rows(json.load(source), args.binary_only)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of existing exports.
    with output.open('x', newline='', encoding='utf-8') as dest:
        writer = csv.DictWriter(dest, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {output}')
    print('Source correctness counts: ' + json.dumps(dict(counts), sort_keys=True))
    print(f'Excluded rows: {sum(counts.values()) - len(rows)}')


if __name__ == '__main__':
    main()

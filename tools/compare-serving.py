#!/usr/bin/env python3
"""Compare paired `bench-serving.py high --timings` logs, never client conversations."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


# Historical single-stream High logs, 2026-12-21. Two consecutive 160-token
# samples per prompt (columns); engine logs round to the nearest millisecond.
# Never substitute these for the same-GGUF A/B controls.
IQ3_DECODE_MS = ((2466, 2567), (2548, 2726), (2676, 2692),
                 (2144, 2190), (2500, 2739), (2567, 2574))
IQ3_PROMPT_TOKENS = (84, 79, 78, 82, 71, 77)


def read(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    meta = [s for s in lines if s.startswith('model: ')]
    if (len(meta) != 1 or not meta[0].endswith('workload: high')
            or not any(s.startswith('960 tokens;') for s in lines)
            or not any(s.startswith('Decode range ') for s in lines)
            or any('failed:' in s.lower() for s in lines)):
        raise ValueError(f'{path}: expected one complete High run')
    rows = [json.loads(s[7:]) for s in lines if s.startswith('SAMPLE ')]
    if not all(isinstance(r, dict) and type(r.get('case')) is int for r in rows) or \
            [r['case'] for r in rows] != list(range(1, 7)):
        raise ValueError(f'{path}: missing or duplicate sample')
    times = []
    for r in rows:
        if r['output_tokens'] != 160 or type(r['prompt_tokens']) is not int or r['prompt_tokens'] <= 0:
            raise ValueError(f'{path}: invalid token count')
        t = (r['first_engine_token_s'], r['prompt_ms'], r['decode_ms'], r['wall_s'])
        if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in t):
            raise ValueError(f'{path}: missing or invalid timing')
        times.append(t)
    return (meta[0], tuple(r['prompt_tokens'] for r in rows)), times


def historical(candidate):
    """Compare separately with the prior model. Times, not rates, are additive."""
    failures = []
    print('High decode tok/s: historical IQ3_S -> candidate (same prompt order, different weights)')
    for i, (ref, samples) in enumerate(zip(IQ3_DECODE_MS, zip(*candidate)), 1):
        ms = [s[2] for s in samples]
        baseline, current = median(ref), median(ms)
        print(f'{i:4}  {160000/baseline:7.2f} -> {160000/current:7.2f}  '
              f'{baseline/current-1:+7.2%}   slowest {160000/max(ms):.2f}')
        if current > baseline or max(ms) > max(ref):
            failures.append(i)
    decode = 960000 * len(candidate) / sum(s[2] for run in candidate for s in run)
    wall = 960 * len(candidate) / sum(s[3] for run in candidate for s in run)
    print(f'Aggregate vs IQ3_S: 63.18 -> {decode:.3f} decode, ~52.0 -> {wall:.2f} end-to-end')
    if decode < 63.18 or wall < 52.0:
        failures.append('aggregate')
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before', type=Path, nargs='+', required=True)
    p.add_argument('--after', type=Path, nargs='+', required=True)
    p.add_argument('--min-sample', type=float, help='also fail if any individual candidate is slower (tok/s)')
    p.add_argument('--iq3-reference', action='store_true',
                   help='separate cross-model gate vs historical Flash-Next IQ3_S High, 256K')
    a = p.parse_args()
    if len(a.before) != len(a.after) or len(a.before) < 2:
        p.error('provide at least two runs per engine and equal run counts')
    if a.min_sample is not None and (not math.isfinite(a.min_sample) or a.min_sample <= 0):
        p.error('--min-sample must be finite and positive')
    paths = a.before + a.after
    try:
        if len({(s.st_dev, s.st_ino) for s in map(Path.stat, paths)}) != len(paths):
            p.error('do not repeat log files')
        meta, data = zip(*(read(f) for f in paths))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as e:
        p.error(str(e))
    if len(set(meta)) != 1:
        p.error('different model, context or prompt lengths')
    if a.iq3_reference and (meta[0][1] != IQ3_PROMPT_TOKENS or
                            not meta[0][0].endswith(' max_context: 262144 workload: high')):
        p.error('IQ3_S reference requires the six original High prompts at 256K')
    n = len(a.before)
    failures = []
    below = []
    print(meta[0][0])
    for tag, runs in [('before', data[:n]), ('after', data[n:])]:
        decode = 960000 * len(runs) / sum(s[2] for run in runs for s in run)
        wall = 960 * len(runs) / sum(s[3] for run in runs for s in run)
        print(f'{tag}: {decode:.3f} decode, {wall:.3f} end-to-end tok/s')
    print('case  first-token   prefill    decode      wall    (median time saved, positive is faster)')
    for case, pairs in enumerate(zip(*data), 1):
        gains = [1 - median(t[n:]) / median(t[:n]) for t in zip(*pairs)]
        slowest = 160000 / max(t[2] for t in pairs[n:])
        print(f'{case:4}', *(f'{g:+9.2%}' for g in gains), f'  min {slowest:.3f} tok/s')
        if min(gains) < 0:
            failures.append(case)
        if a.min_sample is not None and slowest < a.min_sample:
            below.append(case)
    old_misses = historical(data[n:]) if a.iq3_reference else []
    if failures or below or old_misses:
        raise SystemExit(f'Same-model regressions={failures}; below sample floor={below}; IQ3_S misses={old_misses}')
    print('PASS: no per-case median time regression on these samples')


if __name__ == '__main__':
    main()

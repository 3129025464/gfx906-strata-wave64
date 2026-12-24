#!/usr/bin/env python3
"""Check three interleaved A/B/C trials; emit only numerical request data."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import runpy
import sys

AB = runpy.run_path(str(Path(__file__).with_name('ab-report.py')))
ensure = AB['ensure']
ORDER = [a + r for r in '123' for a in 'ABC']


def dispatch(events, arm):
    """Back-stage gaps exclude the first launch and post-verdict cleanup."""
    front = {}
    wins = set()
    last = None
    gap = 0.0
    counts = dict.fromkeys(('BP', 'TC', 'TR', 'WG'), 0)
    one = 0
    for t, ev, seq, x, y in events:
        if ev == 'L0' and y == 10:
            if arm != 'A':
                ensure(seq-1 in wins, 'speculative launch ahead of back stage')
            front[seq] = t
        elif ev == 'L1':
            ensure(seq not in wins, 'back stage repeated')
            wins.add(seq)
            one += x == 1
            if last is not None:
                ensure(t >= last, 'back-stage clock reversed')
                gap += t-last
            last = None
        elif ev == 'F1':
            ensure(last is None and seq in wins, 'bad back finish')
            last = t
        elif ev in counts:
            counts[ev] += 1
            if ev == 'BP':
                ensure(seq in wins and seq+1 not in front, 'bad back-first marker')
            if ev == 'WG':
                ensure(y > x, 'rejected an equal or narrower front')
            if ev == 'TC':
                ensure(1 <= y < x <= 3, 'invalid draft cut')
            if ev == 'TR':
                ensure(y == 2, 'extra draft budget exceeded')
        elif ev == 'V':
            front.pop(seq+1, None)
    ensure(last is not None and len(wins) > 0, 'missing completed window')
    ensure(counts['BP'] == (0 if arm == 'A' else len(wins)), 'incorrect dispatch count')
    ensure(arm != 'A' or not counts['WG'], 'gate in control')
    ensure(arm == 'C' or not (counts['TC'] or counts['TR']), 'unexpected budget')
    return dict(windows=len(wins), one_row=one, back_gap_ms=round(gap, 4),
                back_first=counts['BP'], gated=counts['WG'], trimmed=counts['TC'],
                extra_proposals=counts['TR'])


def read(folder):
    ensure(folder.name in ORDER, 'unknown arm')
    rows = list(AB['boot'](folder))
    with (folder/'timeline').open(encoding='ascii') as f:
        blocks = list(itertools.islice(AB['PIPE']['requests'](f), 14))
    for i, row in enumerate(rows):
        events = blocks[i + 1 + i//6][1]
        more = dispatch(events, folder.name[0])
        ensure(more['windows'] + row['mtp_ok'] + row['suffix_ok'] == 160, 'window mismatch')
        ensure(row['bounded'] == (0 if folder.name[0] == 'A' else row['fresh']), 'wrong chain')
        yield dict(**row, **more)


def summarize(rows):
    expected = [(b, r, i) for b in ORDER for r in (1, 2) for i in range(1, 7)]
    ensure([(x['boot'], x['run'], x['case']) for x in rows] == expected, 'incomplete trial')
    for i in range(7):
        report = dict(case=i or 'all')
        groups = [[r for r in rows if (i == 0 or r['case'] == i) and r['boot'][0] == a]
                  for a in 'ABC']
        for arm, subset in zip('ABC', groups):
            m = AB['metrics'](subset)
            for key in ('windows', 'one_row', 'rollback', 'on_path', 'mtp_ok', 'mtp_n',
                        'suffix_ok', 'suffix_n', 'gated', 'trimmed', 'extra_proposals', 'back_first'):
                m[key] = sum(r[key] for r in subset)
            for key in ('rollback_overrun_ms', 'back_gap_ms'):
                m[key] = sum(r[key] for r in subset)/len(subset)
            m['wins_vs_a'] = sum(a['decode_ms'] > b['decode_ms'] for a,b in zip(groups[0], subset))
            m['change_pct'] = 100*(m['decode']/report['A']['decode']-1) if arm != 'A' else 0
            report[arm] = m
        yield report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('boots', nargs='+', type=Path)
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    ensure(len({p.name for p in args.boots}) == len(args.boots), 'duplicate boot')
    rows = [r for folder in args.boots for r in read(folder)]
    if args.summary:
        for result in summarize(rows):
            print(json.dumps(result, allow_nan=False))
        return
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    out.writeheader()
    out.writerows(rows)


if __name__ == '__main__':
    main()

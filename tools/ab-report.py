#!/usr/bin/env python3
"""Join isolated Strata High runs, engine counters and two-stage traces by request.

Input: one directory per fresh boot, with engine.log, timeline and pairs of
high{0,1}.log / high{0,1}.gpu. Output is numeric; never copy model responses.
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import re
import runpy
import sys

PIPE = runpy.run_path(str(Path(__file__).with_name('pipeline-report.py')))
LENGTHS = (84, 79, 78, 82, 71, 77)
HEADER = re.compile(r'strata serve: prompt (\d+) tokens = (\d+) reused .*?(\d+) generated in '
                    r'(\d+) ms .*?drafts accepted (\d+) of (\d+)')
HITS = re.compile(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)')
SUFFIX = re.compile(r'suffix drafts: \d+ windows, (\d+) of (\d+) drafts accepted')
RUN_HEADER = 'model: qwen3.8-flash-next-q3_k_m max_context: 262144 workload: high'


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def counters(text):
    # Server totals include suffix lookup drafts. Only the remainder is MTP.
    parts = re.split(r'strata serve: prompt (?=\d+ tokens = )', text)[1:]
    for block in parts:
        m = HEADER.match('strata serve: prompt ' + block)
        ensure(m is not None, 'unrecognized request header')
        n, reused, generated, ms, accepted, offered = map(int, m.groups())
        if generated != 160:
            continue
        hits, suffix = HITS.findall(block), SUFFIX.findall(block)
        ensure(reused == 0 and len(hits) == 1, 'prompt reuse or ambiguous cache counters')
        ensure('lookup chain:' not in block, 'separate lookup chain not supported')
        ensure(len(suffix) == block.count('suffix drafts:') <= 1, 'bad suffix counters')
        h, total = map(int, hits[0])
        sa, so = map(int, suffix[0]) if suffix else (0, 0)
        ensure(0 <= h <= total and total > 0 and 0 <= sa <= so and
               0 <= accepted - sa <= offered - so, 'counter bounds')
        yield dict(prompt=n, ms=ms, hits=h, lookups=total, mtp_ok=accepted-sa,
                   mtp_n=offered-so, suffix_ok=sa, suffix_n=so)


def timing(events, rec, p0):
    t = PIPE['analyze'](p0, events)
    offered = sum(x-1 for _, event, _, x, _ in events if event == 'L1')
    accepted = sum(x for _, event, _, x, _ in events if event == 'V')
    ensure(offered == rec['mtp_n'] + rec['suffix_n'] and
           accepted == rec['mtp_ok'] + rec['suffix_ok'], 'verdict/log mismatch')
    # Each verified back-stage window emits its base token plus the
    # accepted draft tokens. Check this independently of the log header.
    ensure(t['last_windows'] + accepted == 160, 'incomplete window accounting')
    ensure(abs(t['span_ms'] - rec['ms']) < 100, 'trace/log duration mismatch')
    # A stage with no host-visible verification in flight may still be drafting,
    # moving weights or serving CPU work. These are NOT device idle counters.
    wait0 = t['last_ms'] - t['both_ms']
    wait1 = t['first_ms'] - t['both_ms']
    return dict(span_ms=t['span_ms'], wait0_ms=wait0, wait1_ms=wait1,
                both_ms=t['both_ms'], neither_ms=t['neither_ms'],
                rollback_overrun_ms=t['rejected_overrun_ms'],
                on_path=t['next_on_path'], rollback=t['next_rolled_back'],
                fresh=t['fresh_launches'], bounded=t['bounded_launches'])


def telemetry(g):
    n, both, cards = g['n'], g['both'], g['gpu']
    ensure(type(n) is int and type(both) is int and n > 0 and 0 <= both <= n,
           'invalid GPU sample count')
    ensure(len(cards) == 2 and all(len(card) == 3 for card in cards), 'expected two GPUs')
    data = dict(samples=n, both90=both)
    for i, (busy, mem, used) in enumerate(cards):
        ensure(all(type(v) is int for v in (busy, mem, used)) and
               90*both <= busy <= 100*n and 0 <= mem <= 100*n and used >= 0,
               'invalid GPU counters')
        data[f'busy{i}_sum'] = busy
        data[f'mem_busy{i}_sum'] = mem
        data[f'vram{i}_sum'] = used
    return data


def high_run(lines):
    # Keep complete measurements below the speed floor. Never reinterpret
    # failures as a successful release or accept unrelated benchmark errors.
    ensure([s for s in lines if s.startswith('model: ')] == [RUN_HEADER], 'wrong model or context')
    ensure(sum(s.startswith('960 tokens;') for s in lines) == 1 and
           sum(s.startswith('Decode range ') for s in lines) == 1, 'incomplete High run')
    samples = [json.loads(s[7:]) for s in lines if s.startswith('SAMPLE ')]
    ensure(len(samples) == 6 and all(s['decode_ms'] > 0 and s['wall_s'] > 0 and
           s['first_engine_token_s'] > 0 and s['prompt_ms'] > 0 for s in samples), 'bad timings')
    failures = [s for s in lines if 'failed:' in s.lower()]
    if failures:
        ensure(len(failures) == 1 and re.fullmatch(
            r'Benchmark gate failed: slowest sample [\d.]+ below 60 tok/s', failures[0]) and
            max(s['decode_ms'] for s in samples)*60 > 160000, 'unexpected failure')
    return samples


def boot(folder):
    raw = (folder/'engine.log').read_text(encoding='utf-8', errors='replace')
    logs = list(itertools.islice(counters(raw), 12))
    with (folder/'timeline').open(encoding='ascii') as f:
        chunks = list(itertools.islice(PIPE['requests'](f), 14))
    ensure(len(logs) == 12 and len(chunks) == 14, 'incomplete boot')
    for r in range(2):
        lines = (folder/f'high{r}.log').read_text(encoding='utf-8').splitlines()
        samples = high_run(lines)
        gpus = json.loads((folder/f'high{r}.gpu').read_text())
        ensure(len(samples) == len(gpus) == 6 and chunks[7*r][0] == 64, 'bad run or warmup')
        for i, (sample, g, length) in enumerate(zip(samples, gpus, LENGTHS)):
            p0, events = chunks[7*r+i+1]
            rec = logs[6*r+i]
            ensure(rec['prompt'] == sample['prompt_tokens'] == p0+1 == length and
                   sample['case'] == i+1 and sample['output_tokens'] == 160, 'bad case or order')
            ms = sample['decode_ms']
            ensure(ms > 0 and abs(rec['ms'] - ms) <= 1, 'timing mismatch')
            stages = timing(events, rec, p0)
            rec.pop('ms')
            data = dict(boot=folder.name, run=r+1, case=i+1, prefill_ms=sample['prompt_ms'], decode_ms=ms,
                        tok_s=160000/ms, wall_ms=1000*sample['wall_s'],
                        ttft_ms=1000*sample['first_engine_token_s'], **rec, **stages,
                        **telemetry(g))
            for key, value in data.items():
                if isinstance(value, float):
                    ensure(math.isfinite(value) and value >= 0, 'invalid timing')
                    data[key] = round(value, 4)
            yield data


def metrics(rows):
    """Count-weighted acceptance, token-weighted time, and per-request waits."""
    def total(key):
        return sum(r[key] for r in rows)

    def pct(num, denom):
        return 100 * total(num) / total(denom) if total(denom) else None

    n = len(rows)
    samples = total('samples')
    return dict(n=n, decode=160000*n/total('decode_ms'), e2e=160000*n/total('wall_ms'),
                first_ms=total('ttft_ms')/n, minimum=160000/max(r['decode_ms'] for r in rows),
                at60=sum(160000 >= 60*r['decode_ms'] for r in rows),
                cache_pct=pct('hits', 'lookups'), mtp_pct=pct('mtp_ok', 'mtp_n'),
                wait0_ms=total('wait0_ms')/n, wait1_ms=total('wait1_ms')/n,
                overlap_pct=pct('both_ms', 'span_ms'),
                both90_pct=pct('both90', 'samples'),
                busy0=total('busy0_sum')/samples, busy1=total('busy1_sum')/samples,
                mem_busy0=total('mem_busy0_sum')/samples, mem_busy1=total('mem_busy1_sum')/samples,
                vram0_gib=total('vram0_sum')/samples/2**30, vram1_gib=total('vram1_sum')/samples/2**30)


def paired(rows):
    """Require exactly three independent A/B pairs and two runs per boot."""
    wanted = [(f'{arm}{pair}', r, case) for pair in (1, 2, 3) for arm in 'AB'
              for r in (1, 2) for case in range(1, 7)]
    ensure([(r['boot'], r['run'], r['case']) for r in rows] == wanted,
           'expected A1 B1 A2 B2 A3 B3, two complete runs per boot')
    for case in range(7):
        arms = [[r for r in rows if r['boot'][0] == arm and (not case or r['case'] == case)]
                for arm in 'AB']
        a, b = map(metrics, arms)
        wins = sum(x['decode_ms'] > y['decode_ms'] for x, y in zip(*arms))
        yield dict(case=case or 'all', A=a, B=b, paired_wins=wins,
                   decode_change_pct=100*(b['decode']/a['decode']-1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('boots', type=Path, nargs='+')
    ap.add_argument('--summary', action='store_true', help='require all 6 boots and show paired JSON')
    args = ap.parse_args()
    ensure(len({p.name for p in args.boots}) == len(args.boots), 'duplicate boot')
    rows = [r for p in args.boots for r in boot(p)]
    if args.summary:
        for line in paired(rows):
            print(json.dumps(line, allow_nan=False))
        return
    csvout = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    csvout.writeheader()
    csvout.writerows(rows)


if __name__ == '__main__':
    main()

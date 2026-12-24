#!/usr/bin/env python3
"""Summarize Strata's two-stage host trace. No token IDs, prompts or device telemetry."""
import argparse
import json
import math
from pathlib import Path
import re


# CD's probability field is truncated to thousandths. This is a reporting
# bucket only: it must not be fed back into the production launch policy.
LOW_MILLI = 400
TIME_KEYS = ('first_ms', 'last_ms', 'both_ms', 'neither_ms',
             'accepted_front_ms', 'rejected_front_ms', 'finish_to_verdict_ms',
             'rejected_tail_ms', 'accepted_overlap_ms', 'rejected_overlap_ms',
             'rejected_overrun_ms', 'low_accepted_overlap_ms', 'low_rejected_overrun_ms')
COUNT_KEYS = ('last_windows', 'next_on_path', 'next_rolled_back', 'low_on_path',
              'low_rolled_back', 'fresh_launches', 'bounded_launches', 'bounded_outputs')


def requests(lines):
    current = None
    for line in lines:
        header = re.fullmatch(r'# request p0=(\d+)', line.strip())
        if header:
            if current is not None:
                yield current
            current = (int(header[1]), [])
            continue
        if current is None:
            raise ValueError('trace before header')
        stamp, event, seq, x, y = line.split()
        t = float(stamp)
        if not math.isfinite(t) or t < 0 or (current[1] and t < current[1][-1][0]):
            raise ValueError('invalid clock')
        current[1].append((t, event, int(seq), int(x), int(y)))
    if current is not None:
        yield current


def analyze(prompt, events):
    # F0/F1 are observed by the host after pl_finish. A rejected speculative
    # launch may reuse a sequence number, so pair in time order, not by seq alone.
    active = [None, None]
    elapsed = [0., 0.]
    both = neither = 0.
    last = start = None
    correct = rejected = calls = 0
    # Only launches marked as speculative (stage zero, y=10) can be
    # attributed to their predecessor's verdict. Exclude unlaunched guesses.
    speculative = {}
    finished_last = {}
    lost_front = accepted_front = tail = rejected_tail = 0.
    last_start = None
    accepted_overlap = rejected_overlap = overrun = 0.
    low_overlap = low_overrun = 0.
    low_correct = low_rejected = 0
    confidence = {}
    fresh = bounded = outputs = 0
    pending = None
    for t, ev, seq, x, y in events:
        if ev == 'CF':
            # Patch 22 logs the width and requested steps before chain_launch.
            if pending is not None or x <= 0 or y <= 0:
                raise ValueError('invalid fresh-chain marker')
            pending = (seq, y)
        if ev == 'CL' and x == 2:
            fresh += 1
            if pending is not None:
                if pending[0] != seq:
                    raise ValueError('fresh-chain sequence mismatch')
                bounded += 1
                outputs += pending[1]
                pending = None
        if ev == 'CD' and x in (1, 2):
            # Lookup continuations (kind 3) have no MTP probability.
            confidence[seq] = y
        if ev not in ('L0', 'F0', 'L1', 'F1', 'V'):
            continue
        if start is None:
            start = last = t
        dt = t - last
        last = t
        for d in range(2):
            if active[d] is not None:
                elapsed[d] += dt
        if all(a is not None for a in active):
            both += dt
        if all(a is None for a in active):
            neither += dt
        if ev == 'V':
            if y not in (-1, 0, 1):
                raise ValueError('unknown verdict')
            if seq not in finished_last:
                raise ValueError('verdict before back-stage finish')
            back_begin, back_end = finished_last.pop(seq)
            wait = t - back_end
            low = confidence.pop(seq, LOW_MILLI) < LOW_MILLI
            tail += wait
            if y:
                if seq + 1 not in speculative:
                    raise ValueError('missing speculative stage')
                begin, end = speculative.pop(seq + 1)
                if end is None:
                    raise ValueError('not a drained Vega front window')
                overlap = max(0., min(end, back_end) - max(begin, back_begin))
                if y == 1:
                    accepted_front += end - begin
                    accepted_overlap += overlap
                    if low:
                        low_correct += 1
                        low_overlap += overlap
                else:
                    lost_front += end - begin
                    rejected_tail += wait
                    rejected_overlap += overlap
                    # Exclude time before the launch and after F0. Host
                    # observations cannot isolate hardware or undo latency.
                    exposed = max(0., end - max(begin, back_end))
                    overrun += exposed
                    if low:
                        low_rejected += 1
                        low_overrun += exposed
            correct += y == 1
            rejected += y == -1
            continue
        d = int(ev[1])
        if ev[0] == 'L':
            if active[d] is not None or (d == 0 and y not in (0, 10)):
                raise ValueError('not a two-stage trace')
            if d == 0 and y == 10:
                if seq in speculative:
                    raise ValueError('overlapping speculative launches')
                speculative[seq] = (t, None)
            active[d] = seq
            if d == 1:
                last_start = t
            calls += d
        else:
            if active[d] != seq:
                raise ValueError('unpaired finish')
            if d == 0 and seq in speculative:
                speculative[seq] = (speculative[seq][0], t)
            if d == 1:
                finished_last[seq] = (last_start, t)
            active[d] = None
    if pending is not None or bounded not in (0, fresh):
        raise ValueError('incomplete fresh-chain trace')
    if speculative or finished_last or not calls or any(a is not None for a in active) or last <= start:
        raise ValueError('empty or incomplete trace')
    span = last - start
    if not math.isclose(span, sum(elapsed) - both + neither, abs_tol=.001):
        raise ValueError('inconsistent timeline')
    return dict(p0=prompt, span_ms=span, first_ms=elapsed[0], last_ms=elapsed[1],
                both_ms=both, neither_ms=neither, last_windows=calls,
                accepted_front_ms=accepted_front, rejected_front_ms=lost_front,
                finish_to_verdict_ms=tail, rejected_tail_ms=rejected_tail,
                accepted_overlap_ms=accepted_overlap, rejected_overlap_ms=rejected_overlap,
                rejected_overrun_ms=overrun, low_accepted_overlap_ms=low_overlap,
                low_rejected_overrun_ms=low_overrun, low_on_path=low_correct,
                low_rolled_back=low_rejected, fresh_launches=fresh,
                bounded_launches=bounded, bounded_outputs=outputs,
                next_on_path=correct, next_rolled_back=rejected)


def summarize(rows):
    if not rows:
        raise ValueError('missing requests')
    span = sum(r['span_ms'] for r in rows)
    result = {k[:-3] + '_pct': round(100 * sum(r[k] for r in rows) / span, 3)
              for k in TIME_KEYS}
    for k in COUNT_KEYS:
        result[k] = sum(r[k] for r in rows)
    result.update(count=len(rows), span_ms=round(span, 3))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace', type=Path)
    ap.add_argument('--high', type=int, metavar='ROUNDS',
                    help='only first N high runs, each with one warmup then six prompts')
    a = ap.parse_args()
    with a.trace.open(encoding='ascii') as f:
        chunks = requests(f)
        if a.high is None:
            data = [analyze(*r) for r in chunks]
        else:
            if a.high < 1:
                ap.error('expected positive number of rounds')
            data = []
            for _ in range(a.high):
                warm = next(chunks, None)
                if warm is None or warm[0] != 64:
                    raise ValueError('missing warmup')
                rows = []
                for i in range(6):
                    chunk = next(chunks, None)
                    if chunk is None:
                        raise ValueError('incomplete run')
                    rows.append(analyze(*chunk))
                sizes = [r['p0'] for r in rows]
                if sizes != [83, 78, 77, 81, 70, 76]:
                    raise ValueError(f'wrong prompt order or context: {sizes}')
                data.extend(rows)
            for i in range(6):
                print(json.dumps(dict(case=i+1, **summarize(data[i::6]))))
    print(json.dumps(dict(host_only=True, **summarize(data))))


if __name__ == '__main__':
    main()

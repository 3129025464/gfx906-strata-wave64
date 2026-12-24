#!/usr/bin/env python3
"""Offline STRP-v1 placement and replay on independent, decode-only top-k traces.

Input: reference-cpu.cpp calibration only (little endian int32 [32,48,10]).
Not a throughput benchmark; no connection to the running service.
"""
import argparse
import json
import struct
from collections import Counter
from pathlib import Path

NL, NE, K, TOK = 48, 512, 10, 32
TOTAL = NL * NE
CAP = (4385, 5074)
TRAIN = (0, 12, 18, 40, 25, 7)
HOLD = (1, 13, 19, 41, 26, 8)
HEADER = struct.pack('<4s5I', b'STRP', 1, NL, NE, TOTAL, TOTAL)


def encode(order):
    if len(order) != TOTAL:
        raise ValueError('incomplete profile')
    table = [-1] * TOTAL
    pairs = bytearray()
    for i, (l, e) in enumerate(order):
        if not 0 <= l < NL or not 0 <= e < NE or table[l * NE + e] != -1:
            raise ValueError('duplicate or invalid expert')
        table[l * NE + e] = i
        pairs += struct.pack('<HH', l, e)
    return HEADER + pairs + struct.pack(f'<{TOTAL}i', *table)


def read_profile(data):
    if len(data) != len(HEADER) + 8 * TOTAL or not data.startswith(HEADER):
        raise ValueError('expected complete Flash-Next STRP v1')
    order = list(struct.iter_unpack('<HH', data[len(HEADER):len(HEADER) + 4 * TOTAL]))
    if encode(order) != data:
        raise ValueError('bad inverse table')
    return order


def traces(root):
    seen = set()
    result = {}
    for i in TRAIN + HOLD:
        data = (root / f'data{i}.routes').read_bytes()
        if len(data) != TOK * NL * K * 4 or data in seen:
            raise ValueError(f'incomplete or duplicate trace: {i}')
        seen.add(data)
        rows = list(struct.iter_unpack(f'<{K}i', data))
        if any(min(row) < 0 or max(row) >= NE or len(set(row)) != K for row in rows):
            raise ValueError(f'bad top-k record: {i}')
        result[i] = [rows[j:j+NL] for j in range(0, len(rows), NL)]
    return result


def placement(order, split=23):
    cache = [set() for _ in range(NL)]
    free = list(CAP)
    for l, e in order:
        d = int(l >= split)
        if free[d]:
            cache[l].add(e)
            free[d] -= 1
    if any(free):
        raise ValueError('infeasible split')
    return cache


def fit(order, calibration):
    # Preserve every layer position, not only total slots. A Q5_1 layer
    # consumes more bytes per expert than a Q5_0 layer. No cross-layer swaps.
    ranking = [[] for _ in range(NL)]
    cold = placement(order)
    for l, e in order:
        ranking[l].append(e)
    for l, rank in enumerate(ranking):
        samples = [Counter(e for row in prompt for e in row[l]) for prompt in calibration]
        freq = [sum(min(4, s[e]) for s in samples) for e in range(NE)]
        votes = [sum(s[e] > 0 for s in samples) for e in range(NE)]
        n = len(cold[l])
        # Near the boundary, a repeated miss matters more than one transient
        # burst. Keep half the static prefix pinned and cap changes per layer.
        incoming = sorted((e for e in rank[n:] if votes[e] >= 2),
                          key=lambda e: -(freq[e] + votes[e]))
        victims = [e for e in reversed(rank[n//2:n]) if not freq[e]]
        for a, b in list(zip(incoming, victims))[:8]:
            ia, ib = rank.index(a), rank.index(b)
            rank[ia], rank[ib] = b, a
    it = [iter(row) for row in ranking]
    return [(l, next(it[l])) for l, _ in order]


def replay(order, trace, split, width, adaptive):
    # A proxy: group consecutive *accepted* tokens. Does not replay MTP
    # rejections, overlap stalls, the prompt path, or state between requests.
    cache = placement(order, split)
    scores = [Counter() for _ in range(NL)]
    jobs = [0, 0]
    miss = [0, 0]
    last = [() for _ in range(NL)]
    swaps = offered = useful = 0
    for w, at in enumerate(range(0, TOK, width), 1):
        for l in range(NL):
            d = int(l >= split)
            routes = [e for row in trace[at:at+width] for e in row[l]]
            absent = [e for e in routes if e not in cache[l]]
            miss[d] += len(absent)
            jobs[d] += len(set(absent))
            # Only the prior window, at most one speculative host read per
            # layer. No prefetch executed. Count hits on the very next window.
            proposed = [e for e in last[l] if e not in cache[l]][:1]
            offered += len(proposed)
            useful += len(set(proposed).intersection(absent))
            last[l] = [e for e, _ in Counter(absent).most_common()]
            scores[l].update(routes)
        if not adaptive or w % 2 or at + width == TOK:
            continue
        candidates = []
        for l, s in enumerate(scores):
            ins = sorted(((-v, e) for e, v in s.items() if v >= 2 and e not in cache[l]))
            outs = sorted((s[e], e) for e in cache[l])
            for (neg, a), (value, b) in zip(ins, outs):
                gain = -neg - value
                if gain < 1.5:
                    break
                candidates.append((-gain, l, a, b))
            for e in s:
                s[e] *= .92
        # Optimistic, immediate visibility. Real device copies are fenced.
        for _, l, a, b in sorted(candidates)[:192]:
            cache[l].remove(b)
            cache[l].add(a)
            swaps += 1
    return miss + jobs + [swaps, offered, useful]


def evaluate(order, data, split=23, width=4, adaptive=False):
    rows = [replay(order, data[i], split, width, adaptive) for i in HOLD]
    m0, m1, j0, j1, swaps, offered, useful = map(sum, zip(*rows))
    return dict(hit=round(100*(1-(m0+m1)/(len(rows)*TOK*NL*K)), 4),
                misses=[m0, m1], jobs=[j0, j1], swaps=swaps, prefetch=[useful, offered],
                case_misses=[a+b for a, b, *_ in rows],
                case_jobs=[a+b for _, _, a, b, *_ in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('profile', type=Path)
    ap.add_argument('directory', type=Path)
    ap.add_argument('--out', type=Path, help='new offline STRP file only; never overwrite')
    args = ap.parse_args()
    before = read_profile(args.profile.read_bytes())
    data = traces(args.directory)
    after = fit(before, [data[i] for i in TRAIN])
    encoded = encode(after)
    if (read_profile(encoded) != after or
            any(a[0] != b[0] for a, b in zip(before, after))):
        raise ValueError('profile layout changed')
    moved = sum(len(a-b) for a, b in zip(placement(before), placement(after)))
    print('changed resident pairs:', moved)
    errors = []
    for width in (1, 2, 4):
        for adaptive in (False, True):
            a, b = [evaluate(x, data, width=width, adaptive=adaptive) for x in (before, after)]
            print(json.dumps(dict(width=width, adaptive=adaptive, stock=a, candidate=b)))
            for field in ('case_misses', 'case_jobs', 'jobs', 'misses'):
                if any(y > x for x, y in zip(a[field], b[field])):
                    errors.append((width, adaptive, field))
            if a['hit'] >= b['hit']:
                errors.append((width, adaptive, 'hit'))
    for split in (21, 22, 23, 24, 25):
        print('fixed-slot proxy', split, evaluate(after, data, split=split, adaptive=True)['jobs'])
    if errors:
        raise SystemExit(f'No export, holdout regressions: {errors}')
    if args.out:
        with args.out.open('xb') as out:
            out.write(encoded)
    print('PASS offline replay only; no online or accuracy claim')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Rebuild the opt-in Flash-Next Q3_K_M hot cache from the exact stock STRP.

Uses pairs of *rank indices*, not IDs of experts or tokens. No model loading,
network, benchmark questions, request inspection or changes to a running server.
"""
import argparse
import hashlib
from pathlib import Path

from placement import NL, encode, placement, read_profile

BASE_SHA = '8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf'
HOT_SHA = 'b7a63a82f25d64b1d628d77385714ae48d3d4336e29c835debb0e3105ccf2bc4'
RANKS = Path(__file__).resolve().parents[1]/'profiles/q3_k_m-23x25.ranks'


def read_base(data):
    if hashlib.sha256(data).hexdigest() != BASE_SHA:
        raise ValueError('expected the unmodified 23/25 Flash-Next stock profile')
    return read_profile(data)


def rank_pairs(before, after):
    """Regenerate the recipe from placement.py output for reproducibility."""
    if len(before) != len(after):
        raise ValueError('different profile sizes')
    lookup = {v: i for i, v in enumerate(before)}
    lines = [[] for _ in range(NL)]
    for i, (v, w) in enumerate(zip(before, after)):
        if v == w:
            continue
        j = lookup[w]
        if v[0] != w[0] or after[j] != v:
            raise ValueError('not a pairwise in-layer permutation')
        if i < j:
            lines[v[0]].append(f'{i}:{j}')
    return ''.join(' '.join(s) + '\n' for s in lines)


def materialize(stock, recipe):
    original = read_base(stock)
    order = original.copy()
    old_cache = placement(original)
    used = set()
    lines = recipe.splitlines()
    if len(lines) != NL:
        raise ValueError('expected one row per layer')
    for layer, line in enumerate(lines):
        if len(line.split()) != 8:
            raise ValueError('expected eight pairs per layer')
        for pair in line.split():
            a, b = map(int, pair.split(':'))
            if not 0 <= a < b < len(order) or a in used or b in used:
                raise ValueError('invalid or repeated rank')
            if order[a][0] != layer or order[b][0] != layer:
                raise ValueError('wrong layer')
            if order[a][1] not in old_cache[layer] or order[b][1] in old_cache[layer]:
                raise ValueError('expected exactly one resident expert per pair')
            used.update((a, b))
            order[a], order[b] = order[b], order[a]
    result = encode(order)
    if hashlib.sha256(result).hexdigest() != HOT_SHA or read_profile(result) != order:
        raise ValueError('unexpected result; no output')
    if rank_pairs(original, order) != recipe:
        raise ValueError('noncanonical permutation')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stock', type=Path)
    ap.add_argument('out', type=Path, help='new file in a private staging directory')
    args = ap.parse_args()
    data = materialize(args.stock.read_bytes(), RANKS.read_text(encoding='ascii'))
    with args.out.open('xb') as f:
        f.write(data)
    print('Staged 384 within-layer swaps, 4385/5074 slots, SHA256', HOT_SHA)


if __name__ == '__main__':
    main()

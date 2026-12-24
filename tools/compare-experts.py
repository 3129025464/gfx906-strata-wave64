#!/usr/bin/env python3
"""Compare v3/v4 Flash-Next expert outputs from separate OFF/ON builds, one GPU at a time."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


def run(build, device, index, shard):
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(device), HIP_MEM_POOL_USE_VM='0',
               STRATA_AMD_COMMUNITY_TUNING='0', STRATA_KQ_SPLIT='1')
    for key in ('CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HSA_OVERRIDE_GFX_VERSION'):
        env.pop(key, None)
    digest = hashlib.sha256()
    length = 0
    with tempfile.TemporaryFile() as err:
        with subprocess.Popen([build.resolve()/'expert-check', index, shard],
                              env=env, stdout=subprocess.PIPE, stderr=err) as proc:
            while block := proc.stdout.read(1024 * 1024):
                digest.update(block)
                length += len(block)
        err.seek(0)
        log = err.read().decode(errors='replace').strip()
    print(f'{build.name} GPU {device}: {log}', flush=True)
    if (proc.returncode or length != 48 * 512 * (1 + 4) * 2560 * 4 or
            'Verified 24576 experts,' not in log or
            any(tag in log.lower() for tag in ('gpu status:', 'warning:', 'error:', 'failed'))):
        raise SystemExit(f'Incomplete comparison: exit {proc.returncode}, {length} bytes')
    print(f'{length} FP32 output bytes: {digest.hexdigest()}', flush=True)
    return digest.digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'packed', 'index', 'shard'):
        parser.add_argument(name, type=Path)
    parser.add_argument('devices', type=int, nargs='+')
    parser.add_argument('--packed-k', action='store_true', help='compare Q3_K/Q5_0/Q5_1, with PACKED_IQ enabled on both builds')
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices) or min(args.devices) < 0:
        parser.error('provide distinct physical GPU ordinals')
    for build, value in [(args.reference, 'OFF'), (args.packed, 'ON')]:
        settings = (build/'CMakeCache.txt').read_text().splitlines()
        flag = 'STRATA_VEGA20_PACKED_K' if args.packed_k else 'STRATA_VEGA20_PACKED_IQ'
        if not any(s.startswith(flag + ':') and s.endswith('=' + value) for s in settings):
            parser.error(f'{build} must have {flag}={value}')
        if args.packed_k and 'STRATA_VEGA20_PACKED_IQ:BOOL=ON' not in settings:
            parser.error(f'{build} must have STRATA_VEGA20_PACKED_IQ=ON')
    if (args.reference/'expert-check').read_bytes() == (args.packed/'expert-check').read_bytes():
        parser.error('expected different compiled expert kernels')
    expected = None
    for device in args.devices:
        for build in (args.reference, args.packed):
            value = run(build, device, args.index, args.shard)
            if expected is not None and value != expected:
                raise SystemExit('Expert output mismatch across builds or GPUs')
            expected = value
    print('PASS: all expert output digests agree')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Verify the Wave64 device bundle in the linked executable, not just Clang's -S output."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

if len(sys.argv) != 2:
    raise SystemExit('usage: check-binary.py PATH/TO/strata')
binary = Path(sys.argv[1]).resolve(strict=True)
llvm = Path(os.environ.get('LLVM_BIN', Path(os.environ.get('ROCM_PATH','/opt/rocm')) / 'llvm/bin'))

def run(tool, *args):
    return subprocess.check_output([str(llvm / tool), *args], cwd=tmp, text=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

with tempfile.TemporaryDirectory() as tmp:
    tree = Path(tmp)
    shutil.copyfile(binary, tree / 'strata')
    run('llvm-objdump', '--offloading', 'strata')
    images = sorted(tree.glob('strata.*.hip-*'))
    if not images or any(not p.name.endswith('--gfx906') for p in images):
        raise SystemExit('expected a gfx906-only HIP executable')
    found = [p for p in images if b'vega20_router_w64' in p.read_bytes()]
    if len(found) != 1:
        raise SystemExit('expected exactly one Vega20 selection bundle')
    obj = found[0]
    notes = run('llvm-readobj', '--notes', str(obj))
    names = re.findall(r'\.name:\s+\S*?(vega20_\w+?_w64)', notes)
    waves = re.findall(r'\.wavefront_size:\s+(\d+)', notes)
    private = re.findall(r'\.private_segment_fixed_size:\s+(\d+)', notes)
    disasm = run('llvm-objdump', '-d', str(obj))
    moves = disasm.count('ds_bpermute_b32')
    expected = ['vega20_pinned_w64']*2 + ['vega20_router_w64']*2 + ['vega20_draft_part_w64']*2 + ['vega20_draft_merge_w64', 'vega20_greedy_w64']
    if sorted(names) != sorted(expected) or waves != ['64']*len(expected) or not moves:
        raise SystemExit(f'Wave64 verification error: {names=} {waves=} {moves=}')
    print('engine_sha256=' + sha(binary))
    print('selection_bundle_sha256=' + sha(obj))
    run('llvm-objcopy', '--dump-section', '.text=selection.text', str(obj))
    print('selection_text_sha256=' + sha(tree/'selection.text'))
    print('target=gfx906 hip_bundles=%d ds_bpermute_b32=%d' % (len(images), moves))
    print('symbols=' + ','.join(names))
    print('wavefront_size=' + ','.join(waves))
    print('private_segment_bytes=' + ','.join(private))

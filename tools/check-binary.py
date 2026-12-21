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
    taps = [p for p in images if b'vega20_taps_w64' in p.read_bytes()]
    if len(taps) != 1:
        raise SystemExit('expected exactly one Vega20 peer tap bundle')
    tap_notes = run('llvm-readobj', '--notes', str(taps[0]))
    tap_waves = re.findall(r'\.wavefront_size:\s+(\d+)', tap_notes)
    if tap_waves != ['64'] or not re.search(r'\.name:\s+\S*vega20_taps_w64', tap_notes):
        raise SystemExit(f'Unexpected tap kernel metadata: {tap_waves=}')
    q8 = [p for p in images if b'vega20_q8_w64' in p.read_bytes()]
    if len(q8) != 1:
        raise SystemExit('expected one Vega20 MMVQ code object')
    meta = run('llvm-readobj', '--notes', str(q8[0]))
    q8_waves = re.findall(r'\.wavefront_size:\s+(\d+)', meta)
    q8_private = re.findall(r'\.private_segment_fixed_size:\s+(\d+)', meta)
    if (q8_waves != ['64'] * 8 or q8_private != ['0'] * 8 or
            len(re.findall(r'\.name:\s+\S*vega20_q8_w64', meta)) != 8):
        raise SystemExit(f'Unexpected Q8 kernel metadata: {q8_waves=} {q8_private=}')
    asm = run('llvm-objdump', '-d', str(q8[0]))
    functions = re.split(r'^\s*[a-f0-9]+ <\S*vega20_q8_w64\S*>:', asm, flags=re.M)[1:]
    if len(functions) != 8 or not all('v_dot4_i32_i8' in f and 'ds_bpermute_b32' in f for f in functions):
        raise SystemExit('expected native signed dot4 and cross-half shuffle in each Q8 kernel')
    print('q8_bundle_sha256=' + sha(q8[0]))
    print('q8_wave64_kernels=8 q8_private_bytes=0 signed_dot4_instructions=%d' % asm.count('v_dot4_i32_i8'))
    print('tap_bundle_sha256=' + sha(taps[0]))
    print('tap_wavefront_size=' + tap_waves[0])
    print('engine_sha256=' + sha(binary))
    print('selection_bundle_sha256=' + sha(obj))
    run('llvm-objcopy', '--dump-section', '.text=selection.text', str(obj))
    print('selection_text_sha256=' + sha(tree/'selection.text'))
    print('target=gfx906 hip_bundles=%d ds_bpermute_b32=%d' % (len(images), moves))
    print('symbols=' + ','.join(names))
    print('wavefront_size=' + ','.join(waves))
    print('private_segment_bytes=' + ','.join(private))

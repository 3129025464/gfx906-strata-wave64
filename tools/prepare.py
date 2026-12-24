#!/usr/bin/env python3
"""Create an independent engine source directory from the pinned upstream tarball."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
REV = 'eb6613fa60b2cf8ce565bd240950988ff67baf22'
SHA = 'f24f603368fe218bbf78b1c5e893aa6900817e2e1006e5b5e39c106878941c0e'
URL = f'https://codeload.github.com/Niko1221/Strata/tar.gz/{REV}'

def prepare(out, archive=None):
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        if archive is None:
            archive = tmp/'strata.tar.gz'
            with urllib.request.urlopen(URL, timeout=120) as src, archive.open('wb') as dst:
                shutil.copyfileobj(src, dst)
        with archive.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != SHA:
                raise SystemExit('Strata archive hash mismatch; refusing to apply or build')
        prefix = f'Strata-{REV}/'
        with tarfile.open(archive, 'r:gz') as tar:
            for entry in tar:
                if not entry.name.startswith(prefix):
                    continue
                rel = entry.name[len(prefix):]
                if rel in ('LICENSE','AGENTS.md') or rel.startswith(('engine/', 'terminal/tools/hip/', 'notices/')):
                    tar.extract(entry, path=tmp, filter='data')
        work = tmp/prefix
        # This one upstream source uses CRLF; git apply needs the same context on both hosts.
        parity = work/'engine/src/prefill/qsa_nr_parity.cu'
        parity.write_bytes(parity.read_bytes().replace(b'\r\n', b'\n'))
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(tmp.resolve()))
        for name in ['01-vega20.patch', '02-native-wave64.patch', '03-pinned-fp32.patch', '04-device-width.patch',
                     '05-peer-handoff.patch', '06-dual-taps.patch', '07-event-handoff.patch',
                     '08-vega20-compute.patch', '09-vega20-schedule.patch',
                     '10-vega20-packed-iq.patch', '11-hip-status.patch',
                     '12-gfx906-diagnostics.patch', '13-qsa-fp64.patch',
                     '14-hip-mapped-alias.patch', '15-hip-peer-path.patch',
                     '16-hip-peer-launch.patch', '17-vega20-pipeline.patch',
                     '18-vega20-packed-k.patch', '19-vega20-q3-host.patch',
                     '20-vega20-expert-batch.patch',
                     '21-vega20-adapt-worker.patch', '22-vega20-fresh-chain.patch',
                     '23-vega20-back-first.patch']:
            patch = ROOT/'patches'/name
            subprocess.run(['git','-c','core.autocrlf=false','apply','--check',patch],cwd=work,env=env,check=True)
            subprocess.run(['git','-c','core.autocrlf=false','apply',patch],cwd=work,env=env,check=True)
        for src in (ROOT/'overlay').rglob('*'):
            if not src.is_file():
                continue
            dest = work/src.relative_to(ROOT/'overlay')
            if dest.exists():
                raise SystemExit(f'Upstream collision: {dest.name}')
            shutil.copyfile(src,dest)
        if 'vega20::router_enabled()' not in (work/'engine/src/kernels/cuda/router_top10.cu').read_text(encoding='utf-8'):
            raise SystemExit('Patch was not applied')
        work.rename(out)
    print(f'Prepared Strata {REV} + gfx906 Native Wave64 at {out}')

if __name__ == '__main__':
    if len(sys.argv) not in (2,3):
        raise SystemExit('usage: prepare.py NEW_DIRECTORY [upstream.tgz]')
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve() if len(sys.argv)==3 else None)

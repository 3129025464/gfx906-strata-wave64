#!/usr/bin/env python3
"""Stage a native, unsigned component, reusing an intact local gfx906 runtime and vision tower."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

FOLDER = '0.1.84-linux-x86_64-hip-local'
REV = 'eb6613fa60b2cf8ce565bd240950988ff67baf22'
SOURCE = 'gfx906-native-wave64'
BUILD_ID = 'local:gfx906'
MF = 'engine-component.json'
DOC = 'share/doc/strata/'


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256')


def tree_digest(root):
    digest = hashlib.sha256()
    files = sorted((p.relative_to(root).as_posix(), p) for p in root.rglob('*') if p.is_file())
    for name, path in files:
        digest.update(name.encode() + b'\0' + sha(path).digest())
    return len(files), digest.hexdigest()


def verify(root):
    require(root.name == FOLDER and not root.is_symlink(), 'expected local gfx906 engine folder')
    names = set()
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'component has links')
        if path.is_dir():
            continue
        require(path.is_file(), 'special file in component')
        names.add(path.relative_to(root).as_posix())
    data = json.loads((root / MF).read_bytes())
    require(data['local'] is True and data['signature'] is None and data['archs'] == ['gfx906']
            and data['backend'] == 'hip' and data['version'] == '0.1.84', 'not a compatible unsigned local runtime')
    records = {r['path']: r for r in data['files']}
    require(len(records) == len(data['files']) and set(records) == names - {MF}, 'file inventory mismatch')
    for name, r in records.items():
        path = root / name
        require(path.stat().st_size == r['bytes'] and sha(path).hexdigest() == r['sha256'], name)
    build = json.loads((root / 'BUILD.json').read_bytes())
    upstream = build.get('upstream_commit', build['source'].rsplit(' ', 1)[-1])
    require(upstream == REV and build['vision_archs'] == ['gfx906'] and
            {'strata', 'strata-vision', 'strata-vision-hip', DOC+'wave64-proof.txt', DOC+'build.txt'} <= names,
            'wrong upstream or incomplete engine')
    return data, build, records


def write_identity(dst, data, info, records):
    # Keep the upstream ABI/installation key. Do not use a release counter, date or
    # performance target as the local engine name. Provenance is stored separately.
    info.update(source=SOURCE, upstream_commit=REV)
    data['build_id'] = BUILD_ID
    path = dst / 'BUILD.json'
    path.write_text(json.dumps(info, indent=2) + '\n')
    records['BUILD.json'].update(sha256=sha(path).hexdigest(), bytes=path.stat().st_size)
    (dst / MF).write_text(json.dumps(data, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'build', 'source', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    a = p.parse_args()
    data, info, records = verify(a.base)
    output = a.output.absolute()
    require(output.name == FOLDER and not output.exists() and not output.is_symlink() and output.parent.is_dir(),
            'use a new component path under an existing staging directory')
    require(not any(output.resolve().is_relative_to(r.resolve()) for r in (a.base, a.source, a.build)), 'overlap')
    exe = a.build / 'strata'
    proof = a.build / 'wave64-proof.txt'
    require('engine_sha256=' + sha(exe).hexdigest() in proof.read_text().splitlines(), 'wrong ISA proof')
    settings = {}
    for line in (a.build / 'CMakeCache.txt').read_text().splitlines():
        if ':' in line and '=' in line and not line.startswith(('/', '#')):
            settings[line.split(':', 1)[0]] = line.split('=', 1)[1]
    wanted = dict(CMAKE_BUILD_TYPE='Release', CMAKE_CXX_FLAGS_RELEASE='-O3 -DNDEBUG', CMAKE_HIP_FLAGS_RELEASE='-O3 -DNDEBUG',
                  CMAKE_COMPILE_WARNING_AS_ERROR='ON', CMAKE_HIP_ARCHITECTURES='gfx906', GPU_TARGETS='gfx906',
                  STRATA_ENABLE_HIP='ON', STRATA_ENABLE_CUDA='OFF', STRATA_HIP_GFX906='OFF', STRATA_PORTABLE='ON',
                  STRATA_HIP_WAVE32_KERNELS='OFF', STRATA_AMD_COMMUNITY_TUNING='OFF', STRATA_GEOMETRY='flash_next',
                  STRATA_VEGA20_HIP='ON', STRATA_VEGA20_PACKED_IQ='ON')
    for key, expected in wanted.items():
        require(settings.get(key) == expected, 'unexpected build setting: ' + key)
    if 'STRATA_VEGA20_PACKED_K' in settings:
        require(settings['STRATA_VEGA20_PACKED_K'] in ('ON', 'OFF'), 'bad PACKED_K value')
        wanted['STRATA_VEGA20_PACKED_K'] = settings['STRATA_VEGA20_PACKED_K']
    count, digest = tree_digest(a.source / 'engine')
    require(count > 0, 'no engine sources')
    cfg = ''.join(f'{k}={v}\n' for k, v in sorted(wanted.items()))
    cfg += f'engine_files={count}\nengine_tree_sha256={digest}\n'
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        dst = Path(directory) / FOLDER
        shutil.copytree(a.base, dst, symlinks=True)
        verify(dst)
        shutil.copy2(exe, dst / 'strata')
        (dst / 'strata').chmod(0o755)
        helpers = {'strata-topo': Path(__file__).with_name('strata-topo'),
                   'libexec/strata-topo': a.build / 'strata-topo'}
        for name, src in helpers.items():
            target = dst / name
            target.parent.mkdir(exist_ok=True)
            if name not in records:
                records[name] = {'path': name}
                data['files'].append(records[name])
            shutil.copyfile(src, target)
            target.chmod(0o755)
        shutil.copyfile(proof, dst / DOC / 'wave64-proof.txt')
        (dst / DOC / 'build.txt').write_text(cfg)
        for name in (*helpers, 'strata', DOC+'wave64-proof.txt', DOC+'build.txt'):
            path = dst / name
            records[name].update(sha256=sha(path).hexdigest(), bytes=path.stat().st_size)
        write_identity(dst, data, info, records)
        verify(dst)
        dst.rename(output)
    print(f'Staged {len(records)} files; source {count} {digest}; engine {sha(exe).hexdigest()}')


if __name__ == '__main__':
    main()

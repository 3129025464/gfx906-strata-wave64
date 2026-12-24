# Read-only exporter. A fixture is private model data: pipe it to the checker,
# do not publish it. Pass the active Strata tools directory via PYTHONPATH.
import argparse
import pathlib
import sys

from gguf_reader import GGUFFile

def main():
    ap = argparse.ArgumentParser(description="One expert per Q3_K_M layer, without repacking the quantized blocks")
    ap.add_argument('shards', type=pathlib.Path, nargs='+')
    args = ap.parse_args()
    tensors = {}
    for i, path in enumerate(sorted(args.shards)):
        obj = GGUFFile(path)
        if obj.metadata.get('split.no') != i or obj.metadata.get('split.count') != len(args.shards):
            raise ValueError('incorrect shard sequence')
        if obj.metadata.get('general.architecture', None if not i else 'qwen4exp') != 'qwen4exp':
            raise ValueError('unexpected architecture')
        for t in obj.tensors:
            if '_exps.' not in t.name:
                continue
            if t.name in tensors:
                raise ValueError(f'duplicate tensor: {t.name}')
            tensors[t.name] = (path, obj.data_start + t.offset, t)
    for layer in range(48):
        index = (19 + 41 * layer) % 512
        rows = []
        for part in ('gate', 'up', 'down'):
            path, off, t = tensors[f'blk.{layer}.ffn_{part}_exps.weight']
            down = part == 'down'
            if t.shape != ([640, 2560, 512] if down else [2560, 640, 512]):
                raise ValueError(f'unsupported shape: {t.name}')
            if t.type_id not in ((6, 7) if down else (11,)):
                raise ValueError(f'unsupported type: {t.name}')
            block, size = {11: (256, 110), 6: (32, 22), 7: (32, 24)}[t.type_id]
            length = 640 * 2560 // block * size
            with path.open('rb') as f:
                f.seek(off + index * length)
                data = f.read(length)
            if len(data) != length:
                raise ValueError(f'short read: {t.name}')
            rows.append(data)
        sys.stdout.buffer.write(bytes([t.type_id]) + b''.join(rows))

if __name__ == '__main__':
    main()

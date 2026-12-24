#!/usr/bin/env python3
"""Small CPU-only checks with synthetic arrays, no model or service required."""
from pathlib import Path
import struct
import tempfile
import unittest

import placement as p


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.order = [(l, e) for e in range(p.NE) for l in range(p.NL)]

    def test_profile(self):
        data = p.encode(self.order)
        self.assertEqual(p.read_profile(data), self.order)
        for bad in [data[:-1], b'ABCD'+data[4:], data[:-1]+bytes([data[-1] ^ 1])]:
            with self.assertRaises(ValueError):
                p.read_profile(bad)
        for bad in (self.order[:-1], self.order[1:]+self.order[1:2], [(0, p.NE)]+self.order[1:]):
            with self.assertRaises(ValueError):
                p.encode(bad)

    def test_placement(self):
        self.assertFalse(set(p.TRAIN).intersection(p.HOLD))
        cache = p.placement(self.order)
        self.assertEqual(tuple(sum(map(len, stage)) for stage in (cache[:23], cache[23:])), p.CAP)
        with self.assertRaises(ValueError):
            p.placement(self.order, 0)
        trace = [[tuple(range(502, 512))]*p.NL for _ in range(p.TOK)]
        single = p.fit(self.order, [trace])
        self.assertEqual(single, self.order)
        fitted = p.fit(self.order, [trace, trace])
        self.assertEqual([l for l, _ in fitted], [l for l, _ in self.order])
        self.assertEqual(p.read_profile(p.encode(fitted)), fitted)
        for old, new in zip(cache, p.placement(fitted)):
            self.assertEqual(len(old), len(new))
            self.assertEqual(len(new-old), 8)
        a = p.replay(self.order, trace, 23, 4, False)
        b = p.replay(fitted, trace, 23, 4, False)
        self.assertEqual(sum(a[:2]), p.TOK*p.NL*10)
        self.assertEqual(sum(b[:2]), p.TOK*p.NL*2)
        self.assertEqual(sum(b[2:4]), p.TOK*p.NL*2//4)
        self.assertEqual(b[4], 0)
        self.assertEqual(b[5], b[6])
        self.assertGreater(p.replay(fitted, trace, 23, 4, True)[4], 0)

    def test_trace_validation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i in p.TRAIN+p.HOLD:
                row = struct.pack('<10i', *range(i, i+10))
                (root/f'data{i}.routes').write_bytes(row*p.TOK*p.NL)
            self.assertEqual(len(p.traces(root)), 12)
            f = root/'data1.routes'
            size = f.stat().st_size
            for invalid in [b'', b'\0'*size, b'\xff'*size, (root/'data0.routes').read_bytes()]:
                f.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    p.traces(root)


if __name__ == '__main__':
    unittest.main()

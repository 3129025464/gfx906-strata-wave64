#!/usr/bin/env python3
"""Back-first trace guards, including speculative rejection and seq reuse."""
from pathlib import Path
import runpy
import unittest

D = runpy.run_path(str(Path(__file__).with_name('dual-report.py')))
TRACE = [
    (0, 'L0', 0, 1, 0), (2, 'F0', 0, 1, 0), (3, 'L1', 0, 1, 0),
    (3, 'BP', 0, 1, 1), (4, 'L0', 1, 1, 10), (6, 'F0', 1, 1, 1),
    (7, 'F1', 0, 1, 0), (7, 'V', 0, 0, -1), (8, 'U', 0, 1, 0),
    (8, 'L0', 1, 2, 0), (10, 'F0', 1, 1, 0), (11, 'L1', 1, 2, 0),
    (11, 'BP', 1, 2, 0), (13, 'F1', 1, 2, 0), (14, 'V', 1, 1, 0)]


class TestDispatch(unittest.TestCase):
    def test_retry(self):
        d = D['dispatch'](TRACE, 'B')
        self.assertEqual((d['windows'], d['back_gap_ms'], d['one_row']), (2, 4, 1))

    def test_reversed(self):
        reordered = TRACE[:2] + [TRACE[4]] + TRACE[2:4] + TRACE[5:]
        with self.assertRaises(ValueError):
            D['dispatch'](reordered, 'B')
        control = [x for x in reordered if x[1] != 'BP']
        self.assertEqual(D['dispatch'](control, 'A')['back_first'], 0)

    def test_missing_marker(self):
        with self.assertRaises(ValueError):
            D['dispatch'](TRACE[:3]+TRACE[4:], 'B')

    def test_budget(self):
        e = [(0, 'TR', 0, 1, 2), (0, 'TC', 0, 3, 2), (0, 'WG', 0, 1, 2)] + TRACE
        self.assertEqual(D['dispatch'](e, 'C')['extra_proposals'], 1)
        with self.assertRaises(ValueError):
            D['dispatch'](e, 'B')
        for bad in [('TR', 0, 3), ('TC', 2, 3), ('WG', 2, 2)]:
            with self.assertRaises(ValueError):
                D['dispatch']([(0, bad[0], 0, *bad[1:])] + TRACE, 'C')

    def test_partial(self):
        with self.assertRaises(ValueError):
            list(D['summarize']([]))


if __name__ == '__main__':
    unittest.main()

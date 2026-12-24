#!/usr/bin/env python3
"""Host trace fixtures, including a rejected attempt and a restart of its sequence."""
import io
from pathlib import Path
import runpy
import unittest

REPORT = runpy.run_path(str(Path(__file__).with_name('pipeline-report.py')))
TRACE = """# request p0=83
0 L0 0 1 0
1 F0 0 1 0
2 L0 1 2 10
2 L1 0 1 0
5 F1 0 1 0
6 F0 1 1 1
6 V 0 0 -1
6 U 0 1 0
7 L0 1 2 0
9 F0 1 1 0
9 L1 1 2 0
10 F1 1 2 0
10 V 1 1 0
"""


def parse(lines):
    return [REPORT['analyze'](*r) for r in REPORT['requests'](io.StringIO(lines))]


class CheckTrace(unittest.TestCase):
    def test_reject_retry(self):
        rows = parse(TRACE)
        r = REPORT['summarize'](rows)
        self.assertEqual(r['span_ms'], 10)
        self.assertEqual(r['first_pct'], 70)
        self.assertEqual(r['last_pct'], 40)
        self.assertEqual(r['both_pct'], 30)
        self.assertEqual(r['neither_pct'], 20)
        self.assertEqual(r['next_rolled_back'], 1)
        self.assertEqual(r['next_on_path'], 0)
        self.assertEqual(r['rejected_front_pct'], 40)
        self.assertEqual(r['rejected_tail_pct'], 10)
        self.assertEqual(r['rejected_overlap_pct'], 30)
        self.assertEqual(r['rejected_overrun_pct'], 10)

    def test_hidden_rollback(self):
        # F0 finishes before F1. The gap between F1 and V is not a GPU stall.
        trace = TRACE.replace('2 L0', '1.5 CD 0 2 399\n2 L0')
        trace = trace.replace('5 F1 0 1 0\n6 F0 1 1 1', '4 F0 1 1 1\n5 F1 0 1 0')
        r = REPORT['summarize'](parse(trace))
        self.assertEqual(r['low_rolled_back'], 1)
        self.assertEqual(r['rejected_overlap_pct'], 20)
        self.assertEqual(r['low_rejected_overrun_pct'], 0)
        self.assertEqual(r['rejected_tail_pct'], 10)

    def test_confidence_boundary(self):
        for kind, milli, low in [(1, 399, True), (2, 400, False), (3, 300, False)]:
            trace = TRACE.replace('2 L0', f'1.5 CD 0 {kind} {milli}\n2 L0')
            trace = trace.replace('6 V 0 0 -1', '6 V 0 0 1')
            trace = trace.replace('6 U 0 1 0\n7 L0 1 2 0\n9 F0 1 1 0\n', '')
            r = REPORT['summarize'](parse(trace))
            self.assertEqual(r['accepted_overlap_pct'], 30)
            self.assertEqual(r['low_on_path'], int(low))
            self.assertEqual(r['low_accepted_overlap_pct'], 30 if low else 0)

    def test_fresh_chain(self):
        old = TRACE.replace('6 U', '6 CL 0 2 0\n6 U')
        new = old.replace('6 CL', '6 CF 0 3 5\n6 CL')
        r = REPORT['summarize'](parse(old + new))
        self.assertEqual(r['fresh_launches'], 2)
        self.assertEqual(r['bounded_launches'], 1)
        self.assertEqual(r['bounded_outputs'], 5)
        for bad in [new.replace('6 CL 0', '6 CL 4'), new.replace('6 CL 0 2 0\n', ''),
                    new.replace('6 CF 0 3 5', '6 CF 0 3 0')]:
            with self.assertRaises(ValueError):
                parse(bad)

    def test_accept(self):
        good = TRACE.replace('6 V 0 0 -1', '6 V 0 0 1')
        good = good.replace('6 U 0 1 0\n7 L0 1 2 0\n9 F0 1 1 0\n', '')
        r = REPORT['summarize'](parse(good + TRACE))
        self.assertEqual(r['count'], 2)
        self.assertEqual(r['next_on_path'], 1)
        self.assertEqual(r['accepted_front_pct'], 20)
        self.assertEqual(r['rejected_front_pct'], 20)
        self.assertEqual(r['finish_to_verdict_pct'], 10)
        self.assertEqual(r['rejected_tail_pct'], 5)

    def test_invalid(self):
        for bad in [TRACE.replace('1 F0 0', '1 F0 2'),
                    TRACE.replace('6 V 0', '4 V 0'),
                    TRACE.replace('2 L0', 'nan L0'),
                    TRACE.replace('2 10', '2 11'),
                    TRACE.replace('2 10', '2 0'),
                    TRACE.replace('10 V 1 1 0\n', ''),
                    TRACE.replace('1 F0 0 1 0\n', '')]:
            with self.assertRaises(ValueError):
                parse(bad)


if __name__ == '__main__':
    unittest.main()

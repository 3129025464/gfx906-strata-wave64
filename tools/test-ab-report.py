#!/usr/bin/env python3
"""Counter separation and interval conservation for the two-card A/B report."""
from pathlib import Path
import runpy
import unittest

AB = runpy.run_path(str(Path(__file__).with_name('ab-report.py')))
LOG = """strata serve: prompt 78 tokens = 0 reused + 78 read in 519 ms (150.3 tok/s), 160 generated in 2822 ms (56.7 tok/s), drafts accepted 46 of 53, 0 checkpoints
strata serve: decode expert cache hit rate: 91.0% (83474 hits / 91700 lookups)
strata serve: suffix drafts: 2 windows, 5 of 8 drafts accepted
"""


class CheckAB(unittest.TestCase):
    def test_subtract_suffix(self):
        header = 'strata serve: prompt chunk auto: 8192 tokens, a 384-slot ring\n'
        a, b = list(AB['counters'](header + LOG + LOG.split('strata serve: suffix')[0]))
        self.assertEqual((a['mtp_ok'], a['mtp_n']), (41, 45))
        self.assertEqual((b['mtp_ok'], b['mtp_n']), (46, 53))
        self.assertEqual((a['hits'], a['lookups']), (83474, 91700))

    def test_bad_log(self):
        for bad in ['5 of 70', '12 of 8', 'not available']:
            with self.assertRaises(ValueError):
                list(AB['counters'](LOG.replace('5 of 8', bad)))
        for bad in [LOG.replace('0 reused', '7 reused'), LOG.replace('91700', '1'),
                    LOG.replace('decode expert', 'missing expert'), LOG+'lookup chain:']:
            with self.assertRaises(ValueError):
                list(AB['counters'](bad))

    def test_waits(self):
        events = [(0, 'L0', 0, 2, 0), (2, 'F0', 0, 1, 0),
                  (3, 'L1', 0, 2, 0), (4, 'L0', 1, 1, 10),
                  (7, 'F0', 1, 1, 1), (9, 'F1', 0, 2, 0), (10, 'V', 0, 1, 1)]
        rec = dict(ms=10, mtp_ok=1, mtp_n=1, suffix_ok=0, suffix_n=0)
        # 80 windows x (one base token + one accepted draft) = 160.
        full = [(t + 10*i, ev, seq + 2*i, x, y) for i in range(80)
                for t, ev, seq, x, y in events]
        good = dict(rec, ms=800, mtp_ok=80, mtp_n=80)
        t = AB['timing'](full, good, 77)
        self.assertEqual((t['wait0_ms'], t['wait1_ms'], t['both_ms'], t['neither_ms']),
                         (240, 160, 240, 160))
        with self.assertRaisesRegex(ValueError, 'incomplete window accounting'):
            AB['timing'](events, rec, 77)
        with self.assertRaises(ValueError):
            AB['timing'](full, dict(good, mtp_ok=79), 77)

    def test_speed_floor_vs_failed_run(self):
        sample = 'SAMPLE {"decode_ms":3000,"wall_s":4,"first_engine_token_s":0.5,"prompt_ms":465}'
        lines = [AB['RUN_HEADER']] + [sample]*6 + ['960 tokens; summary', 'Decode range 53..54']
        gate = 'Benchmark gate failed: slowest sample 53.333333 below 60 tok/s'
        self.assertEqual(len(AB['high_run'](lines + [gate])), 6)
        for bad in [lines[1:], lines[:-1], lines + [gate+'; another failure'],
                    lines + ['request failed: missing data']]:
            with self.assertRaises(ValueError):
                AB['high_run'](bad)

    def test_gpu_records(self):
        g = dict(n=3, both=2, gpu=[[260, 30, 450], [200, 20, 400]])
        data = AB['telemetry'](g)
        self.assertEqual((data['samples'], data['both90'], data['mem_busy1_sum'],
                          data['vram0_sum']), (3, 2, 20, 450))
        for bad in [dict(n=0), dict(both=4), dict(both=3), dict(gpu=g['gpu'][:1]),
                    dict(gpu=[[260, 301, 450], [200, 20, 400]])]:
            with self.assertRaises(ValueError):
                AB['telemetry'](dict(g, **bad))

    def test_paired(self):
        rows = [dict(boot=arm+str(j), run=k, case=i, decode_ms=2000 if arm=='B' else 3000,
                     wall_ms=4000, ttft_ms=500, hits=5, lookups=10, mtp_ok=4, mtp_n=4*k,
                     samples=10*k, both90=5, busy0_sum=900*k, busy1_sum=600*k,
                     mem_busy0_sum=100*k, mem_busy1_sum=200*k,
                     vram0_sum=150*k*2**30, vram1_sum=140*k*2**30, wait0_ms=50, wait1_ms=40,
                     both_ms=2000, span_ms=2800)
                for j in range(1, 4) for arm in 'AB' for k in (1, 2) for i in range(1, 7)]
        results = list(AB['paired'](rows))
        self.assertEqual(len(results), 7)
        self.assertAlmostEqual(results[0]['A']['mtp_pct'], 100*2/3)
        self.assertAlmostEqual(results[0]['A']['both90_pct'], 100/3)
        self.assertEqual(results[0]['B']['mem_busy1'], 20)
        self.assertEqual(results[0]['B']['vram0_gib'], 15)
        self.assertEqual(results[0]['B']['at60'], 36)
        self.assertEqual(results[3]['paired_wins'], 6)
        self.assertAlmostEqual(results[3]['decode_change_pct'], 50)
        with self.assertRaises(ValueError):
            list(AB['paired'](rows[:-1]))


if __name__ == '__main__':
    unittest.main()

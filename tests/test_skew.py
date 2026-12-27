import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from hopper_sass.skew import skew


def kernel(name, ts, dur, device=0):
    return dict(cat='kernel', ph='X', name=name, ts=ts, dur=dur, args=dict(device=device))


class SkewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name) / name for name in ('a.json', 'b.json.gz')]
        self.a = [kernel('sync', 0, 2), kernel('focus', 3, 5), kernel('focus', 4, 3), kernel('sync', 12, 2)]
        self.b = [kernel('sync', 1, 1), kernel('focus', 2, 3), kernel('focus', 6, 3), kernel('sync', 10, 4)]

    def save(self, a, b, base=0):
        self.paths[0].write_text(json.dumps(dict(baseTimeNanoseconds=0, traceEvents=a)))
        with gzip.open(self.paths[1], 'wt') as f:
            json.dump(dict(baseTimeNanoseconds=base, traceEvents=b), f)

    def test_cli_union(self):
        self.save(self.a[::-1], self.b)
        cmd = [sys.executable, '-m', 'hopper_sass', 'skew', '--trace', str(self.paths[0]),
               '--trace', str(self.paths[1]), '--marker', 'sync', '--focus', 'focus', '--max-skew-us', '0']
        data = json.loads(subprocess.check_output(cmd, text=True))
        # Rank 0 takes longer but its two nested events occupy 5 us, not 8.
        self.assertEqual(data['same_rank'], 0)
        self.assertEqual(data['unique_pairs'], 1)
        self.assertEqual(data['ranks'][0]['longest_interval'], 1)
        self.assertEqual(data['ranks'][1]['most_focus_time'], 1)
        self.assertEqual(data['sum_max_minus_mean_us'], 1)
        self.assertEqual(data['median_last_two_gap_us'], 2)
        result = subprocess.run(cmd[:-1] + ['nan'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertNotIn('Traceback', result.stderr)

    def test_ties_empty_and_mismatch(self):
        tail = [kernel('sync', 20, 2), kernel('sync', 30, 2), kernel('focus', 35, 1), kernel('sync', 40, 2)]
        self.save(self.a + tail, self.b + [kernel('focus', 16, 2)] + tail)
        r = skew(self.paths, 'sync', 'focus', 0)
        self.assertEqual((r['compared'], r['tied'], r['empty'], r['unequal_counts']), (2, 1, 1, 1))
        self.assertEqual(r['unique_pairs'], 1)

    def test_reject_misalignment(self):
        for bad, reason in [(self.b[:-1], 'at least two'), (self.b + [kernel('sync', 15, 1)], 'counts'),
                            (self.b[:-1]+[kernel('sync2', 10, 4)], 'names'),
                            (self.b[:-1]+[kernel('sync', 10, 6)], 'skew'),
                            (self.b + [kernel('sync', 11, 2)], 'overlapping'),
                            (self.b + [kernel('focus', 9, 2)], 'crosses'),
                            (self.b + [kernel('focus', 7, 0)], 'interval'),
                            (self.b + [kernel('focus', 8, 1, 1)], 'single device'),
                            (self.b + [kernel('sync focus', 8, 1)], 'same event')]:
            self.save(self.a, bad)
            with self.assertRaisesRegex(ValueError, reason):
                skew(self.paths, 'sync', 'focus', 1)
        self.save(self.a, self.b, base=1)
        with self.assertRaisesRegex(ValueError, 'clock bases'):
            skew(self.paths, 'sync', 'focus', 1)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            skew([self.paths[0]] * 2, 'sync', 'focus', 1)

    def test_same_rank(self):
        self.save(self.a, self.b[:1] + [kernel('focus', 2, 2), kernel('focus', 5, 1)] + self.b[-1:])
        r = skew(self.paths, 'sync', 'focus', 0)
        self.assertEqual(r['same_rank'], 1)
        self.assertEqual(r['ranks'][0]['most_focus_time'], 1)

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'add_one.sass'


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, success=True):
        result = subprocess.run(
            [sys.executable, '-m', 'hopper_sass', *args], cwd=self.root,
            capture_output=True, text=True,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr)
            self.assertNotIn('Traceback', result.stderr)

        return result.stdout

    def test_info(self):
        self.cli('asm', EXAMPLE, '-o', 'sample.cubin')
        output = self.cli('info', 'sample.cubin')
        self.assertIn('Architecture: sm_90', output)
        self.assertIn('kernel add_one: registers=8 static_shared_bytes=0 text_bytes=128', output)
        self.cli('info', EXAMPLE, success=False)

    def freeze_example(self):
        self.cli('asm', EXAMPLE, '-o', 'original.cubin')
        self.cli('disasm', 'original.cubin', '-o', 'frozen.sass')
        return (self.root / 'frozen.sass').read_text(encoding='utf-8')

    def test_roundtrip(self):
        text = self.freeze_example()
        self.assertIn('.entry add_one', text)
        self.assertIn('.attr KPARAM_INFO', text)
        self.assertIn('BRA `(.L_70)', text)
        self.cli('asm', 'frozen.sass', '-T', 'original.cubin', '-o', 'rebuilt.cubin')
        original = (self.root / 'original.cubin').read_bytes()
        self.assertTrue(original.startswith(b'\x7fELF'))
        self.assertEqual((self.root / 'rebuilt.cubin').read_bytes(), original)
        self.cli('roundtrip', 'original.cubin')

    def test_edit_immediate(self):
        text = self.freeze_example()
        edited = text.replace('IADD3 R4, R4, 0x1, RZ', 'IADD3 R4, R4, 0x2, RZ')
        self.assertNotEqual(text, edited)
        (self.root / 'edited.sass').write_text(edited, encoding='utf-8')
        self.cli('asm', 'edited.sass', '-T', 'original.cubin', '-o', 'edited.cubin')
        self.assertNotEqual((self.root / 'original.cubin').read_bytes(),
                            (self.root / 'edited.cubin').read_bytes())
        self.cli('disasm', 'edited.cubin', '-o', 'actual.sass')
        self.assertEqual((self.root / 'actual.sass').read_text(encoding='utf-8'), edited)

        diff = self.cli('diff', 'original.cubin', 'edited.cubin')
        self.assertIn('IADD3 R4, R4, 0x2', diff)
        self.assertEqual(self.cli('diff', 'original.cubin', 'original.cubin'), '')

    def test_reports(self):
        self.cli('asm', EXAMPLE, '-o', 'a.cubin')
        def section(command, *args):
            data = json.loads(self.cli(command, 'a.cubin', '--kernel', 'add_one', *args))
            self.assertEqual(len(data['sections']), 1)
            return data['sections'][0]
        self.assertEqual(section('info', '--json')['registers'], 8)
        stats = section('stats')['stats']
        self.assertEqual(stats['categories'], {'integer': 1, 'control': 2, 'memory': 5})
        self.assertEqual(stats['instructions'], 8)
        self.assertEqual(section('occupancy', '--threads', '32')['occupancy']['warp_occupancy_upper_pct'], 50)
        self.cli('occupancy', 'a.cubin', '--threads', '1025', success=False)
        self.cli('stats', 'a.cubin', '--kernel', 'nope', success=False)
        full = section('analyze', '--threads', '128')
        review = section('review')
        self.assertNotIn('pipeline', review)
        self.assertEqual(review['review']['counts']['immediate_load_use'], 1)
        for mode in ('flow', 'schedule', 'pipeline', 'review'):
            self.assertEqual(full[mode], section(mode)[mode])
        self.assertEqual(section('schedule', '--latency', 'FMUL=3')['schedule']['latency'], {'FMUL': 3})
        self.cli('schedule', 'a.cubin', '--latency', 'FMUL=0', success=False)
        self.assertEqual(full['stats'], stats)
        self.assertEqual(full['cfg'], section('cfg')['cfg'])
        self.assertEqual(full['deps'], section('deps')['deps'])
        self.assertEqual(full['cfg']['blocks'][0]['end'], 112)

    def test_candidate_and_tamper(self):
        self.cli('asm', EXAMPLE, '-o', 'original.cubin')
        result = json.loads(self.cli('reorder', 'original.cubin', '-o', 'candidate.sass'))
        self.assertEqual(result['changed_windows'], 0)
        self.cli('verify', 'original.cubin', 'candidate.sass')
        self.cli('reorder', 'original.cubin', '-o', 'original.cubin', success=False)
        self.cli('reorder', 'original.cubin', '--latency', 'MOV=0', '-o', 'bad.sass', success=False)
        self.assertFalse((self.root / 'bad.sass').exists())
        p = self.root / 'candidate.sass'
        text = p.read_text(encoding='utf-8')
        changed = text.replace('IADD3 R4, R4, 0x1', 'IADD3 R4, R4, 0x2')
        self.assertNotEqual(text, changed)
        p.write_text(changed, encoding='utf-8')
        self.cli('verify', 'original.cubin', 'candidate.sass', success=False)

    def test_allocate_and_assemble(self):
        source = EXAMPLE.with_name('scalar.sass')
        args = ('allocate', source, '-o', 'allocated.sass')
        self.cli(*args, '--max-registers', '2', success=False)
        output = self.root / 'allocated.sass'
        self.assertFalse(output.exists())
        self.assertTrue(json.loads(self.cli(*args, '--max-registers', '16')))
        before = output.read_text(encoding='utf-8')
        self.assertNotIn('%first', before)
        self.cli(*args, success=False)
        self.assertEqual(before, output.read_text(encoding='utf-8'))
        self.cli('asm', 'allocated.sass', '-o', 'allocated.cubin')
        self.cli('roundtrip', 'allocated.cubin')

    def test_invalid_inputs(self):
        (self.root / 'bad.sass').write_text('.entry unfinished\n', encoding='utf-8')
        self.cli('asm', 'bad.sass', '-o', 'bad.cubin', success=False)
        self.assertFalse((self.root / 'bad.cubin').exists())
        self.cli('disasm', EXAMPLE, '-o', 'invalid.sass', success=False)
        self.cli('roundtrip', EXAMPLE, success=False)

    def test_hotspots(self):
        import gzip
        self.cli('asm', EXAMPLE, '-o', 'a.cubin')
        events = [dict(cat='kernel', name='demo', dur=3), dict(cat='kernel', name='other', dur=1),
                  dict(cat='cpu_op', name='demo', dur=99)]
        (self.root / 'names').write_text('{"add_one":"demo"}')
        with gzip.open(self.root / 'trace.gz', 'wt') as f:
            json.dump({'traceEvents': events}, f)
        args = ['--trace', 'trace.gz', '--trace', 'trace.gz', '--aliases', 'names']
        result = json.loads(self.cli('hotspots', 'a.cubin', *args))
        self.assertEqual(result['kernel_us'], 8)
        first, second = result['kernels']
        self.assertEqual((first['status'], first['share_pct'], first['calls']), ('unique', 75, 2))
        self.assertEqual(second['status'], 'unmatched')
        both = json.loads(self.cli('hotspots', 'a.cubin', 'a.cubin', *args))
        self.assertEqual(both['kernels'][0]['status'], 'ambiguous')
        for invalid in [[], [dict(cat='kernel', name='bad', dur=-2)]]:
            (self.root / 'bad').write_text(json.dumps(invalid))
            self.cli('hotspots', 'a.cubin', '--trace', 'bad', success=False)

    def test_hotspot_overlap(self):
        self.cli('asm', EXAMPLE, '-o', 'a.cubin')

        def event(name, start, dur, stream, device=0):
            return dict(cat='kernel', ph='X', name=name, ts=start, dur=dur, args=dict(device=device, stream=stream))

        # Two overlapping streams cover [1, 8) on the main stream, not 4 + 5 us.
        events = [event('b', 3, 5, 2), event('a', 0, 10, 0), event('c', 1, 4, 1),
                  event('nested', 0, 1, 0), event('d', 0, 10, 3, device=1), event('b', 10, 0, 1)]
        (self.root / 'events').write_text(json.dumps(events))
        (self.root / 'other').write_text(json.dumps([event('a', 1, 5, 2)]))
        args = ['hotspots', 'a.cubin', '--trace', 'events', '--trace', 'other']
        report = json.loads(self.cli(*args, '--overlap'))
        rows = {r['name']: r for r in report['kernels']}
        self.assertEqual(rows['a']['duration_us'], 15)
        self.assertEqual(rows['a']['unoverlapped_us'], 8)
        self.assertEqual(rows['a']['overlap_us'], 7)
        self.assertAlmostEqual(rows['a']['overlap_pct'], 700 / 15)
        self.assertEqual(rows['nested']['overlap_us'], 0)
        self.assertEqual(rows['b']['overlap_us'], 5)
        self.assertEqual(rows['d']['overlap_us'], 0)
        self.assertNotIn('overlap_us', json.loads(self.cli(*args))['kernels'][0])
        for invalid in [dict(ts=None), dict(ts=float('nan')), dict(args={}), dict(args=dict(device=0, stream=True))]:
            (self.root / 'events').write_text(json.dumps([dict(events[0], **invalid)]))
            self.cli(*args, '--overlap', success=False)

    def test_compare(self):
        source = EXAMPLE.read_text().replace('.regcount 8', '.regcount 160')
        (self.root / 'base.sass').write_text(source)
        self.cli('asm', 'base.sass', '-o', 'base.cubin')
        self.cli('asm', EXAMPLE, '-o', 'alt.cubin')
        args = ['compare', 'base.cubin', 'alt.cubin', '--kernel', 'add_one', '--threads', '128',
                '--dynamic-shared', '70000']
        same = json.loads(self.cli(*args))
        self.assertEqual(same['after']['limits']['blocks_per_sm_upper_bound'], 3)
        result = json.loads(self.cli(*args, '--candidate-dynamic', '56000'))
        self.assertEqual(result['candidate_at_baseline_dynamic_blocks'], 3)
        self.assertEqual(result['after']['limits']['blocks_per_sm_upper_bound'], 4)
        self.assertEqual(result['delta'], dict(registers=-152, instructions=0, local_ops=0))
        self.cli(*args, '--candidate-dynamic', '-1', success=False)
        self.cli(*args, '--kernel', 'missing', success=False)

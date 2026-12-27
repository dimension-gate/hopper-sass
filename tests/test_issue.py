import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hopper_sass.disasm import Disassembler
from hopper_sass.table_decode import load
from hopper_sass.issue import _select, constant_multiplies, data_immediates, is_copy, repeated_immediates

LOOP = '''.arch sm_90
.entry spin
    .regcount 40
    .shared 0
    [B------:R-:W-:Y:S01] MOV R4, 0x0 ;
.L_top:
{body}
    [B------:R-:W-:Y:S01] IADD3 R4, R4, 0x1, RZ ;
    [B------:R-:W-:Y:S13] ISETP.NE.AND P0, PT, R4, 0x8, PT ;
    [B------:R-:W-:Y:S05] @P0 BRA `(.L_top) ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
'''
STEP = '''    [B------:R-:W-:Y:S04] FMUL R8, R9, 2 ;
    [B------:R-:W-:Y:S04] FMUL R10, R8, R11 ;
    [B------:R-:W-:Y:S04] FFMA R12, R10, R13, R12 ;'''


class IssueTests(unittest.TestCase):
    def run_cli(self, root, *args):
        r = subprocess.run([sys.executable, '-m', 'hopper_sass', *args], cwd=root, capture_output=True, text=True)
        self.assertNotIn('Traceback', r.stderr)
        return r

    def test_chain_stops_at_a_branch_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Both multiplies are inside one FFMA window but on opposite sides of a branch.
            body = STEP + '\n' + STEP.replace('    [B------:R-:W-:Y:S04] FMUL R10',
                '    [B------:R-:W-:Y:S04] @P0 BRA `(.L_mid) ;\n.L_mid:\n    [B------:R-:W-:Y:S04] FMUL R10')
            (root / 'br.sass').write_text(LOOP.format(body=body), encoding='utf-8')
            self.assertEqual(self.run_cli(root, 'asm', 'br.sass', '-o', 'br.cubin').returncode, 0)
            result = self.run_cli(root, 'issue', 'br.cubin', '--kernel', 'spin', '--anchor', 'FFMA', '--per', '1')
            self.assertEqual(result.returncode, 0, result.stderr)
            loop, = json.loads(result.stdout)['loops']
            self.assertEqual(loop['opcodes']['FMUL'], 2)
            self.assertEqual(loop['constant_multiplies']['per_iteration'], 0)

    def test_multiple_loops_require_explicit_selection(self):
        report = {'loops': [{'first_pc': 16}, {'first_pc': 256}]}
        with self.assertRaisesRegex(ValueError, '--before-pc'):
            _select(report, None, 'before')
        self.assertEqual(_select(report, 256, 'after'), report['loops'][1])

    def test_no_representative_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Two spacings (3, 7), neither within 10% of the median.
            body = '\n'.join([STEP, STEP] + ['    [B------:R-:W-:Y:S01] NOP ;'] * 4 + [STEP])
            (root / 'uneven.sass').write_text(LOOP.format(body=body), encoding='utf-8')
            self.assertEqual(self.run_cli(root, 'asm', 'uneven.sass', '-o', 'u.cubin').returncode, 0)
            r = self.run_cli(root, 'issue', 'u.cubin', '--kernel', 'spin', '--anchor', 'FFMA', '--per', '1')
            self.assertIn('no consistent anchor windows', r.stderr)

    def test_invalid_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'spin.sass').write_text(LOOP.format(body='\n'.join([STEP] * 4)), encoding='utf-8')
            self.run_cli(root, 'asm', 'spin.sass', '-o', 'spin.cubin')
            base = ['issue', 'spin.cubin', '--kernel', 'spin', '--anchor', 'FFMA', '--per', '1']
            for extra in (['--threads', '128'], ['--blocks-per-sm', '4'], ['--threads', '128', '--blocks-per-sm', '64'],
                          ['--threads', '128', '--blocks-per-sm', '4', '--measured-cycles', '0'],
                          ['--threads', '128', '--blocks-per-sm', '4', '--measured-cycles', 'nan']):
                self.assertNotEqual(self.run_cli(root, *base, *extra).returncode, 0, extra)

    def test_issue_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'a.sass').write_text(LOOP.format(body='\n'.join([STEP] * 2)), encoding='utf-8')
            lean = STEP.replace('    [B------:R-:W-:Y:S04] FMUL R8, R9, 2 ;\n', '')
            (root / 'b.sass').write_text(LOOP.format(body='\n'.join([lean] * 2)), encoding='utf-8')
            for name in ('a', 'b'):
                self.assertEqual(self.run_cli(root, 'asm', f'{name}.sass', '-o', f'{name}.cubin').returncode, 0)
            base = ['issue-diff', 'a.cubin', 'b.cubin', '--kernel', 'spin', '--anchor', 'FFMA', '--per', '1']
            data = json.loads(self.run_cli(root, *base).stdout)
            self.assertEqual(data['delta']['instructions_per_iteration'], -1)
            self.assertEqual(data['delta']['constant_multiplies_per_iteration'], -1)
            self.assertEqual((data['before']['instructions_per_iteration'], data['after']['instructions_per_iteration']), (3, 2))
            self.assertEqual(data['delta']['opcodes'], {'FMUL': -1})
            self.assertEqual(data['delta']['repeated_immediates'], {'2': -1})
            self.assertEqual(data['delta']['instructions_pct'], -33.33)
            self.assertEqual(data['after_per_iteration'], data['per_iteration'])
            self.assertEqual(data['partially_decoded'], {'before': 0, 'after': 0})
            self.assertEqual(data['warnings'], [])
            explicit = self.run_cli(root, *base, '--before-pc', '0x10', '--after-pc', '16')
            self.assertEqual(json.loads(explicit.stdout), data)
            self.assertEqual(self.run_cli(root, *base, '--before-pc', '0xffff').returncode, 1)

    def test_different_anchors_per_iteration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, count in (('base', 3), ('lean', 2)):
                (root / f'{name}.sass').write_text(LOOP.format(body='\n'.join([STEP] * count)), encoding='utf-8')
                self.assertEqual(self.run_cli(root, 'asm', f'{name}.sass', '-o', f'{name}.cubin').returncode, 0)
            cmd = ['issue-diff', 'base.cubin', 'lean.cubin', '--kernel', 'spin', '--anchor', 'FFMA', '--per', '3']
            self.assertNotEqual(self.run_cli(root, *cmd).returncode, 0)
            data = json.loads(self.run_cli(root, *cmd, '--after-per', '2').stdout)
            self.assertEqual((data['per_iteration'], data['after_per_iteration']), (3, 2))
            self.assertEqual(data['before']['window_sizes'], [12])
            self.assertEqual(data['after']['window_sizes'], [9])
            self.assertEqual(data['delta']['opcodes'], {'FFMA': -1, 'FMUL': -2})
            self.assertEqual(data['delta']['instructions_pct'], -25)
            self.assertEqual(data['warnings'], [])
            mixed = json.loads(self.run_cli(root, *cmd, '--after-per', '1').stdout)
            self.assertIn('whole loop', mixed['warnings'][0])
            for invalid in ('0', '-1'):
                self.assertIn('must be positive', self.run_cli(root, *cmd, '--after-per', invalid).stderr)

    def test_constant_multiplies(self):
        def ops(*rows):
            return [(i * 16, row) for i, row in enumerate(rows)]
        scale, use = ('FMUL', ('R8', 'R9', '2')), ('FMUL', ('R10', 'R8', 'R11'))
        self.assertEqual(constant_multiplies(ops(scale, use)), [dict(constant=0, consumer=16)])
        # A different first reader, an overwritten value and a register operand are not candidates.
        self.assertEqual(constant_multiplies(ops(scale, ('MOV', ('R1', 'R8')), use)), [])
        self.assertEqual(constant_multiplies(ops(scale, ('MOV', ('R8', 'R1')), use)), [])
        self.assertEqual(constant_multiplies(ops(('FMUL', ('R8', 'R9', 'R7')), use)), [])

    def test_data_immediates(self):
        # Truth tables, shift amounts and byte selectors describe the operation, not data.
        for op, args, want in (('LOP3', ('R1', 'R2', '0xff00ff', 'RZ', '0xc0', '!PT'), ['0xff00ff']),
                               ('SHF', ('R1', 'RZ', '0x1f', 'R7'), []), ('PRMT', ('R1', 'R2', '0x7632', 'R3'), []),
                               ('LEA', ('R1', 'R2', '0x3f00', 'RZ', '0x1f'), ['0x3f00']),
                               ('IMAD', ('R1', 'R2', '0x80', 'RZ'), ['0x80']), ('BAR', ('0x0',), [])):
            self.assertEqual(data_immediates(op, args), want, op)

    def test_unlisted_form_of_a_known_instruction(self):
        decoder = Disassembler(load(), partial=True)
        word = 0x0003e8000912184a044000001eb47fae      # LDGSTS.E with a predicate operand
        self.assertIsNone(decoder.decoder.decode(word, full=True))
        self.assertEqual(decoder.family(word), '[B------:R1:W-:Y:S04] LDGSTS.??? ;')
        self.assertIsNone(decoder.family(0xfff))
        self.assertEqual(Disassembler(load()).families, [])

    def test_half_repacks(self):
        from hopper_sass.issue import _code, half_repacks

        def detect(*body):
            lines = [f'[B------:R-:W-:Y:S01] {line} ;' for line in body]
            details = {}
            return list(half_repacks(_code(lines, details).items(), details))

        extract = 'SHF.R.U32.HI R5, RZ, 0x10, R7.reuse'
        pack = 'PRMT R7, R5, 0x1054, R7'
        for use in (pack, 'PRMT R9, R7, 0x5410, R5.reuse'):
            self.assertEqual(detect(extract, 'MOV R8, R9', use),
                             [dict(extract_pc=0, repack_pc=32, source='R7', temporary='R5')])
        self.assertEqual(len(detect(extract, '@P0 MOV R8, R9', pack)), 1)
        self.assertEqual(len(detect(extract, '@!P4 VIADD R16, R13, 0x1', pack)), 1)
        self.assertFalse(detect(extract, 'VIADD R5, R13, 0x1', pack))
        for barrier in ('MOV R7, R9', 'MOV R5, R9', 'LDS.128 R4, [R20]', '@P0 MOV R5, R3', '@P0 MOV R7, R3', 'LDGSTS.???'):
            self.assertFalse(detect(extract, barrier, pack), barrier)
        for bad in ('@P0 ' + pack, pack.replace('1054', '5410'), pack.replace('PRMT', 'PRMT.F4E'),
                    pack.replace('R5', 'R6'), pack.replace('1054', '1055')):
            self.assertFalse(detect(extract, bad), bad)
        for bad in ('@P1 ' + extract, extract.replace('0x10', '0x8'), extract.replace('RZ', 'R8')):
            self.assertFalse(detect(bad, pack), bad)

    def test_half_repack_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = '    [B------:R-:W-:Y:S01] '
            extract = prefix + 'SHF.R.U32.HI R5, RZ, 0x10, R7 ;\n'
            pack = prefix + 'PRMT R7, R5, 0x1054, R7 ;\n'
            branch = prefix + '@P0 BRA `(.L_next) ;\n.L_next:\n'
            for name, gap in (('a', ''), ('b', branch)):
                body = STEP + '\n' + extract + gap + pack + STEP
                (root / f'{name}.sass').write_text(LOOP.format(body=body), encoding='utf-8')
                r = self.run_cli(root, 'asm', f'{name}.sass', '-o', f'{name}.cubin')
                self.assertEqual(r.returncode, 0, r.stderr)
            r = self.run_cli(root, 'issue-diff', 'a.cubin', 'b.cubin', '--kernel', 'spin', '--anchor', 'FFMA', '--per', '1')
            self.assertEqual(r.returncode, 0, r.stderr)
            data = json.loads(r.stdout)
            self.assertEqual(data['before']['half_repacks']['examples'][0]['extract_pc'], 64)
            self.assertEqual(data['after']['half_repacks']['examples'], [])
            self.assertEqual(data['delta']['half_repacks_per_iteration'], -1)

    def test_register_copies(self):
        for op, args, want in (('IMAD', ('R1', 'RZ', 'RZ', 'R2.reuse'), True), ('MOV', ('R1', 'R2'), True),
                               ('IMAD', ('R1', 'RZ', 'RZ', '0x5'), False), ('IMAD', ('R1', 'RZ', 'RZ', 'RZ'), False),
                               ('IMAD', ('R1', 'RZ', 'RZ', '-R2'), False), ('IMAD', ('R1', 'R3', '0x1', 'R2'), False),
                               ('IMAD', ('R1', 'RZ', 'RZ', 'R2', 'P0'), False), ('MOV', ('R1', 'UR2'), False)):
            self.assertEqual(is_copy(op, args), want, (op, args))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            copy = '    [B------:R-:W-:Y:S01] IMAD.MOV.U32 R14, RZ, RZ, R12 ;\n'
            for name, body in (('a', STEP), ('b', copy + STEP)):
                (root / f'{name}.sass').write_text(LOOP.format(body='\n'.join([body] * 3)), encoding='utf-8')
                self.assertEqual(self.run_cli(root, 'asm', f'{name}.sass', '-o', f'{name}.cubin').returncode, 0)
            r = self.run_cli(root, 'issue-diff', 'a.cubin', 'b.cubin', '--kernel', 'spin', '--anchor', 'FFMA', '--per', '1')
            delta = json.loads(r.stdout)['delta']
            self.assertEqual((delta['register_copies_per_iteration'], delta['opcodes']), (1, {'IMAD': 1}))

    def test_repeated_immediates_need_every_window(self):
        add = lambda pc, value: (pc, ('VIADD', ('R1', 'R1', value)))
        rows = repeated_immediates([[add(0, '0x7'), add(16, '0x9')], [add(32, '0x7'), add(48, '0x7')]])
        self.assertEqual(rows, [dict(value='0x7', per_iteration=1.5, opcodes={'VIADD': 1.5}, examples=[0, 32, 48])])

    def test_loop_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'spin.sass').write_text(LOOP.format(body='\n'.join([STEP] * 4)), encoding='utf-8')

            def cli(*args, ok=True):
                r = subprocess.run([sys.executable, '-m', 'hopper_sass', *args], cwd=root, capture_output=True, text=True)
                self.assertEqual(r.returncode == 0, ok, r.stderr)
                self.assertNotIn('Traceback', r.stderr)
                return r.stdout
            cli('asm', 'spin.sass', '-o', 'spin.cubin')
            base = ['issue', 'spin.cubin', '--kernel', 'spin', '--anchor', 'FFMA']
            data = json.loads(cli(*base, '--per', '1', '--threads', '128', '--blocks-per-sm', '4', '--measured-cycles', '24'))
            loop, = data['loops']
            self.assertEqual((loop['instructions_per_iteration'], loop['iterations_sampled']), (3, 3))
            self.assertEqual(loop['constant_multiplies']['per_iteration'], 1)
            self.assertEqual(loop['repeated_immediates'],
                             [dict(value='2', per_iteration=1, opcodes={'FMUL': 1}, examples=[64, 112, 160])])
            self.assertEqual((loop['issue_cycles_per_iteration'], loop['issue_share_pct']), (12, 50))
            self.assertNotIn('issue_cycles_per_iteration', json.loads(cli(*base, '--per', '1'))['loops'][0])
            cli(*base, '--per', '0', ok=False)
            cli(*base, '--per', '3', ok=False)          # neither the whole loop nor two iterations
            whole, = json.loads(cli(*base, '--per', '4'))['loops']
            self.assertEqual((whole['whole_loop'], whole['instructions_per_iteration']), (True, 15))
            cli('issue', 'spin.cubin', '--kernel', 'none', '--anchor', 'FFMA', '--per', '1', ok=False)


if __name__ == '__main__':
    unittest.main()

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hopper_sass.issue import constant_multiplies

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
    def test_constant_multiplies(self):
        def ops(*rows):
            return [(i * 16, row) for i, row in enumerate(rows)]
        scale, use = ('FMUL', ('R8', 'R9', '2')), ('FMUL', ('R10', 'R8', 'R11'))
        self.assertEqual(constant_multiplies(ops(scale, use)), [dict(constant=0, consumer=16)])
        # A different first reader, an overwritten value and a register operand are not candidates.
        self.assertEqual(constant_multiplies(ops(scale, ('MOV', ('R1', 'R8')), use)), [])
        self.assertEqual(constant_multiplies(ops(scale, ('MOV', ('R8', 'R1')), use)), [])
        self.assertEqual(constant_multiplies(ops(('FMUL', ('R8', 'R9', 'R7')), use)), [])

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
            self.assertEqual((loop['issue_cycles_per_iteration'], loop['issue_share_pct']), (12, 50))
            self.assertNotIn('issue_cycles_per_iteration', json.loads(cli(*base, '--per', '1'))['loops'][0])
            cli(*base, '--per', '0', ok=False)
            cli(*base, '--per', '4', ok=False)          # only one iteration in the loop body
            cli('issue', 'spin.cubin', '--kernel', 'none', '--anchor', 'FFMA', '--per', '1', ok=False)


if __name__ == '__main__':
    unittest.main()

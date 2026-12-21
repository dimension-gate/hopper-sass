import json
import unittest
from unittest.mock import patch

from hopper_sass import rewrite
from hopper_sass.asm import Assembler, sval
from hopper_sass.cubin import Cubin
from hopper_sass.disasm import Disassembler
from hopper_sass.table_decode import load


P = '[B------:R-:W-:Y:S01] '
MUL = P + 'FMUL R1, R2, R3 ;'
ADD = P + 'FADD R4, R1, R1 ;'
MOV = P + 'MOV R6, R7 ;'
MODEL = {'FMUL': 2}


def entry(*code, name='demo'):
    return [f'.entry {name}', '.regcount 8', *code, P + 'EXIT ;', '.endentry']


class RewriteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = load()
        cls.asm = Assembler(cls.table)
        cls.decoder = Disassembler(cls.table)

    def frozen(self, elf):
        return '\n'.join(self.decoder.frozen(elf)) + '\n'

    def unchanged(self, *code, latency=MODEL, reason=None):
        elf = Cubin(self.asm.standalone(entry(*code)))
        sass, report = rewrite.reorder(elf, self.table, latency)
        self.assertEqual(report['changed_windows'], 0)
        self.assertTrue(report['skipped'])
        if reason:
            self.assertIn(reason, report['skipped'])
        self.assertEqual(sass, self.frozen(elf))

    def test_exact_word_permutation_and_kernel_selection(self):
        first = entry(MUL, ADD, MOV, name='other')
        original = self.asm.standalone(first + entry(MUL, ADD, MOV))
        elf = Cubin(original)
        sass, report = rewrite.reorder(elf, self.table, MODEL, 'demo')
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertEqual(report['changed_windows'], 1)
        self.assertEqual(report['sections'][0]['changes'][0]['candidate'], [0, 32, 16])
        expected = self.asm.standalone(first + entry(MUL, MOV, ADD))
        self.assertNotEqual(expected, original)
        self.assertEqual(self.asm.rebuild(elf, sass.splitlines()), expected)
        self.assertTrue(rewrite.verify(elf, self.table, MODEL, sass, 'demo')['verified'])
        with self.assertRaises(ValueError):
            rewrite.verify(elf, self.table, MODEL, sass)
        with self.assertRaises(ValueError):
            rewrite.reorder(elf, self.table, MODEL, 'missing')

    def test_fixed_prefix_and_fences(self):
        self.unchanged(*(op.replace('S01', 'S00') for op in (MUL, ADD, MOV)))
        for field, change in [('S01', 'S02'), ('R-', 'R0'), ('W-', 'W1'), ('B------', 'B0-----'), ('Y', '-')]:
            with self.subTest(change=change):
                self.unchanged(MUL, ADD, MOV.replace(field, change))
        self.unchanged(MUL, ADD, 'split:', MOV)
        self.unchanged(MUL, ADD, P + 'LDC R6, c[0x0][0x28] ;')
        self.unchanged(MUL, ADD, MOV + ' /* hidden=0x00000000000000000000000001000000 */')
        self.unchanged(MUL, ADD, MOV.replace('R7', 'R7.reuse'))
        self.unchanged(MUL, ADD, MOV, latency={})

    def test_delays_and_external_edges(self):
        # The simulator inserts an idle slot here; the emitted text cannot.
        self.unchanged(MUL, ADD, MOV, latency={'FMUL': 3}, reason='raw_latency')
        barrier = P.replace('W-', 'W0')
        self.unchanged(barrier + 'FMUL R2, R5, R6 ;', MUL, ADD, MOV, reason='raw_latency')
        for suffix in ('MOV R5, R4 ;', 'MOV R4, R5 ;', 'MOV R1, R5 ;'):
            with self.subTest(suffix=suffix):
                self.unchanged(MUL, ADD, MOV, barrier + suffix, reason='shorter_dependency')
        self.unchanged(MUL, ADD, MOV, 'next:', P + 'MOV R5, R4 ;', reason='cross_block_or_conditional_register')

    def test_indirect_and_unresolved_control(self):
        self.unchanged(MUL, ADD, MOV, P + 'BRX R2 0x0 ;', reason='unknown_control_flow')
        attr = '.attr INDIRECT_BRANCH_TARGETS ' + sval(0x34, 48, 0, 1, 64).hex()
        self.unchanged(attr, MUL, ADD, MOV, P + 'BRX R2 0x0 ; /* BRANCH_TARGETS=out */', 'out:',
                       reason='indirect_entry')

    def test_debug_frame_is_not_an_indirect_entry(self):
        from types import SimpleNamespace
        elf = Cubin(self.asm.standalone(entry(MUL, ADD, MOV)))
        i = len(elf.sections)
        elf.sections.append(elf.sections[0]._replace(name='.debug_frame', flags=0, index=i))
        elf.relocations[i] = [SimpleNamespace(symbol=elf.primary(elf.texts[0]))]
        self.assertEqual(rewrite.reorder(elf, self.table, MODEL)[1]['changed_windows'], 1)
        elf.sections[i] = elf.sections[i]._replace(flags=2)
        self.assertEqual(rewrite.reorder(elf, self.table, MODEL)[1]['changed_windows'], 0)

    def test_tampering_and_bad_rebuild(self):
        elf = Cubin(self.asm.standalone(entry(MUL, ADD, MOV)))
        sass, _ = rewrite.reorder(elf, self.table, MODEL)
        for edited in (self.frozen(elf), sass.replace('R7', 'R3'), sass.replace('S01', 'S02', 1),
                       sass.replace('.regcount 8', '.regcount 9'), sass + '# ignored by assembler\n'):
            with self.assertRaises(ValueError):
                rewrite.verify(elf, self.table, MODEL, edited)
        with patch.object(Assembler, 'rebuild', return_value=elf.data), self.assertRaisesRegex(ValueError, 'permutation'):
            rewrite.verify(elf, self.table, MODEL, sass)

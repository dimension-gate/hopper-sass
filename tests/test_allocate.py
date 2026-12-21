import json
import unittest

from hopper_sass.allocate import allocate
from hopper_sass.asm import Assembler
from hopper_sass.cubin import Cubin
from hopper_sass.table_decode import load


ADD_TWO = """.arch sm_90
.entry add_two
    .regcount auto
    .param b8[8] value offset=0x0 size=8
    [B------:R-:W0:Y:S08] LDC R1, c[0x0][0x28] ;
    [B------:R-:W1:Y:S08] LDC.64 R2, c[0x0][0x210] ;
    [B------:R-:W2:Y:S08] ULDC.64 UR4, c[0x0][0x208] ;
    [B012---:R-:W3:Y:S08] LDG.E %value, desc[UR4][R2.64] ;
    [B---3--:R-:W-:Y:S08] IADD3 %next, %value, 0x1, RZ ;
    [B------:R-:W-:Y:S08] IADD3 %sum, %next, 0x1, RZ ;
    [B------:R-:W-:Y:S08] STG.E desc[UR4][R2.64], %sum ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""


def kernel(*instructions):
    body = ''.join(line + ' ;\n' for line in (*instructions, 'EXIT'))
    return f'.entry k\n.regcount auto\n{body}.endentry\n'


class AllocateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = load()

    def test_reuse_and_independent_entries(self):
        source = ADD_TWO + '# %value\n' + kernel('MOV %value, RZ', 'FFMA %v, -|%value|.reuse, %value, RZ')
        text, report = allocate(source, self.table, 8)
        self.assertEqual(allocate(source, self.table, 8), (text, report))
        self.assertEqual(json.loads(json.dumps(report)), report)
        first, second = report['entries']
        self.assertEqual(first['allocation'], {'%value': 'R4', '%next': 'R5', '%sum': 'R4'})
        self.assertEqual(first['intervals'][0], {'name': '%value', 'start': 48, 'end': 80})
        self.assertEqual(second['allocation'], {'%value': 'R2', '%v': 'R3'})
        self.assertIn('[B---3--:R-:W-:Y:S08] IADD3 R5, R4, 0x1, RZ ;', text)
        self.assertIn('# %value\n', text)
        self.assertIn('FFMA R3, -|R2|.reuse, R2, RZ ;', text)
        elf = Cubin(Assembler(self.table).standalone(text.splitlines()))
        counts = [elf.regcounts[elf.primary(t).index][0] for t in elf.texts]
        self.assertEqual(counts, [8, 6])
        self.assertEqual(counts, [first['regcount'], second['regcount']])

    def test_fixed_groups_reserved_even_after_last_use(self):
        source = kernel('MOV %x, RZ', 'LDG.E.128 R4, desc[UR4][R2.64]',
                        'IMAD.WIDE.U32 R8, RZ, 0x4, R10')
        text, report = allocate(source, self.table)
        self.assertIn('MOV R12, RZ ;', text)
        self.assertEqual(report['entries'][0]['regcount'], 15)

    def test_pending_reads_and_dead_writes(self):
        for access in ('[B------:R-:W0:Y:S08] LDG.E %x, [R4]',
                       'MOV %x, RZ ;\n[B------:R0:W-:Y:S08] STG.E [R4], %x',
                       'MOV %x, RZ ;\n[B------:R0:W-:Y:S08] MOV R4, %x'):
            with self.subTest(access=access):
                source = kernel(access, 'MOV %y, RZ', '[B0-----:R-:W-:Y:S08] MOV %z, RZ')
                _, report = allocate(source, self.table)
                self.assertEqual(report['entries'][0]['allocation'], {'%x': 'R2', '%y': 'R3', '%z': 'R2'})
        text, _ = allocate(kernel('MOV %x, RZ', 'STG.E [R4], %x', 'MOV %y, RZ'), self.table)
        self.assertIn('MOV R3, RZ ;', text)

    def test_declared_budget_includes_tail(self):
        source = kernel('MOV %x, RZ', 'MOV %y, %x')
        text, report = allocate(source.replace('auto', '9'), self.table, 9)
        self.assertIn('.regcount 9', text)
        self.assertEqual(report['entries'][0]['regcount'], 9)
        for bad, budget in ((source, 5), (source.replace('auto', '5'), 255),
                            (source.replace('auto', '9'), 8), (kernel('MOV R253, RZ'), 255),
                            (source, 0), (source, 256), (source, 6.5)):
            with self.subTest(source=bad, budget=budget), self.assertRaises(ValueError):
                allocate(bad, self.table, budget)
        text, _ = allocate(kernel('MOV R252, RZ'), self.table)
        self.assertIn('.regcount 255', text)

    def test_unsupported_and_invalid_operands(self):
        for code in ('MOV %a, %a', 'MOV R2, %undef', 'MOV %a, RZ ;\nMOV %a, R0',
                     '@P0 MOV %a, RZ', 'EXIT', 'EXIT P0', 'BRA 0x0', 'S2R R2, SR_TID.X',
                     'UNKNOWN %x, RZ', 'MOV %1, RZ', 'LDC.64 %ptr, c[0x0][0x210]',
                     'LDG.E.128 %data, desc[UR4][R2.64]', 'LDC.64 R254, c[0x0][0x210]',
                     'MOV %ptr, RZ ;\nLDG.E R2, [%ptr]', 'MOV %x, RZ ;\nSTG.E.64 desc[UR4][R2.64], %x',
                     'MOV %x, RZ ;\nDADD R4, %x, RZ'):
            with self.subTest(code=code), self.assertRaises(ValueError):
                allocate(kernel(code), self.table)

    def test_missing_wait(self):
        for prefix in ('', '[B------:R-:W0:Y:S08] '):
            source = kernel(prefix + 'LDC %x, c[0x0][0x210]', '[B-1----:R-:W-:Y:S08] MOV %y, %x')
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, 'wait'):
                allocate(source, self.table)

    def test_encoder_and_standalone_errors(self):
        with self.assertRaisesRegex(ValueError, 'out of range'):
            allocate(kernel('MOV %x, 0x100000000'), self.table)
        with self.assertRaisesRegex(ValueError, 'no EXIT'):
            allocate(kernel('MOV %x, RZ').replace('EXIT ;', ''), self.table)
        with self.assertRaisesRegex(ValueError, 'duplicate entry'):
            allocate(kernel() + kernel(), self.table)

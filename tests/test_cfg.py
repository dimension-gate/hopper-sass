import json
import unittest
from pathlib import Path

from hopper_sass.asm import Assembler
from hopper_sass.cfg import build
from hopper_sass.cubin import Cubin
from hopper_sass.disasm import Disassembler
from hopper_sass.table_decode import load

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'add_one.sass'


class CfgTests(unittest.TestCase):
    def test_frozen_example(self):
        table = load()
        source = EXAMPLE.read_text(encoding='utf-8').splitlines()
        elf = Cubin(Assembler(table).standalone(source))
        lines = list(Disassembler(table).block(elf, elf.texts[0]))
        graph = build(lines)
        self.assertEqual(json.loads(json.dumps(graph)), graph)
        self.assertEqual([(b['start'], b['end'], b['successors']) for b in graph['blocks']],
                         [(0, 112, []), (112, 128, [112])])
        self.assertEqual(graph['loops'], [])
        self.assertEqual(graph['unreachable'], [112])

    def test_predicates_and_loops(self):
        graph = build([
            '.func f', 'f:', 'NOP ;', '.L_10:',
            '    [B------:R-:W-:-:S00] @!P1 BRA.U `(.L_40) ;',
            'EXIT !P0 ;', 'BRA `(.L_10) ;',
            '.L_40:', '@UP2 EXIT ;', 'BRA P1, `(.L_40) ;', 'EXIT ;', '.endfunc',
        ])
        self.assertEqual([b['successors'] for b in graph['blocks']],
                         [[16], [32, 64], [48], [16], [80], [64, 96], []])
        self.assertEqual(graph['loops'], [[16, 32, 48], [64, 80]])
        self.assertEqual(graph['unreachable'], [])

    def test_live_self_loop_and_dead_indirect_jump(self):
        graph = build(['loop:', 'BRA `(loop) ;', 'BRX R0 0x0 ;', 'EXIT ;'])
        self.assertEqual(graph['loops'], [[0]])
        self.assertEqual(graph['unreachable'], [16, 32])

    def test_backward_edge_without_cycle(self):
        graph = build(['BRA `(late) ;', 'early:', 'EXIT ;', 'late:', 'BRA `(early) ;'])
        self.assertEqual(graph['loops'], [])
        self.assertEqual(graph['unreachable'], [])

    def test_indirect_targets(self):
        graph = build([
            '@P0 BRXU UR4 0x0 ; /* hidden=0x00000000000000000000000000000001 */'
            ' /* BRANCH_TARGETS=b,a,b */',
            'EXIT ;', 'a:', 'BRX R2 0x0 ; /* BRANCH_TARGETS=b */',
            'NOP ;', 'b:', 'EXIT ;',
        ])
        self.assertEqual([b['successors'] for b in graph['blocks']],
                         [[16, 32, 64], [], [64], [64], []])
        self.assertFalse(any(b['unknown'] for b in graph['blocks']))
        self.assertEqual(graph['unreachable'], [48])

    def test_unknown_targets(self):
        for jump in ('BRX R2 0x10 ;', 'BRA `(end) ;', 'BRA `(missing) ;',
                     'BRA `(ext#4:57:0=0x10) ;'):
            with self.subTest(jump=jump):
                graph = build([jump, 'EXIT ;', 'end:'])
                first = graph['blocks'][0]
                self.assertTrue(first['unknown'])
                self.assertEqual(first['successors'], [])
                self.assertEqual(graph['unreachable'], [])
                self.assertEqual(graph['maybe_reachable'], [16])

    def test_local_call_and_dynamic_returns(self):
        graph = build(['CALL.REL.NOINC `(local) ;', 'resume:', 'EXIT ;', 'local:',
                       '@!P0 RET.REL.NODEC R20 `(resume) ;', 'RET.ABS.NODEC R20 0x0 ;'])
        blocks = graph['blocks']
        self.assertEqual([b['successors'] for b in blocks], [[16, 32], [], [48], []])
        self.assertEqual([b['unknown'] for b in blocks], [False, False, True, True])

    def test_unresolved_calls_keep_continuation_only(self):
        for operand in ('R2 `(base)', '`(ext#3:56:0=0x0)'):
            with self.subTest(operand=operand):
                graph = build(['base:', f'CALL.REL.NOINC {operand} ;', 'EXIT ;'])
                call = graph['blocks'][0]
                self.assertTrue(call['unknown'])
                self.assertEqual(call['successors'], [16])
                self.assertEqual(graph['loops'], [])

    def test_deep_cycle(self):
        lines = []
        for i in range(3000):
            lines.extend([f'L{i}:', 'NOP ;'])
        lines[-1] = 'BRA `(L0) ;'
        self.assertEqual(build(lines)['loops'], [list(range(0, 3000 * 16, 16))])

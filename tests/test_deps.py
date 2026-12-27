import json
import unittest

from hopper_sass import deps


PLAIN = '[B------:R-:W-:-:S00] '


def analyze(*lines):
    return deps.analyze(lines, [{'start': 0, 'end': 16 * len(lines)}])['blocks'][0]


def edges(block):
    return [(e['kind'], e['reg'], e['src'], e['dst']) for e in block['dependencies']]


class DepsTests(unittest.TestCase):
    def test_frozen_section(self):
        lines = [
            '.entry add_one', '    .regcount 8', '    .attr KPARAM_INFO 00', 'add_one:',
            '    [B------:R-:W0:Y:S08] LDC R1, c[0x0][0x28] ;',
            '    [B------:R-:W1:Y:S08] LDC.64 R2, c[0x0][0x210] ;',
            '    [B------:R-:W2:Y:S08] ULDC.64 UR4, c[0x0][0x208] ;',
            '    [B012---:R-:W3:Y:S08] LDG.E R4, desc[UR4][R2.64] ;',
            '    [B---3--:R-:W-:Y:S08] IADD3 R4, R4, 0x1, RZ ;',
            '    [B------:R-:W-:Y:S08] STG.E desc[UR4][R2.64], R4 ;',
            '    [B------:R-:W-:Y:S05] EXIT ;', '.L_70:',
            '    [B------:R-:W-:-:S00] BRA `(.L_70) ;', '.endentry',
        ]
        result = deps.analyze(lines, [{'start': 0, 'end': 112}, {'start': 112, 'end': 128}])
        self.assertEqual(json.loads(json.dumps(result)), result)
        main, tail = result['blocks']
        self.assertEqual(tail['instructions'][0]['pc'], 112)
        load, add, store = main['instructions'][3:6]
        self.assertEqual(load['reads'], ['R2', 'R3', 'UR4', 'UR5'])
        self.assertEqual(load['writes'], ['R4'])
        self.assertIn('wide_registers', load['limitations'])
        self.assertEqual(add['reads'], ['R4'])
        self.assertEqual(store['reads'], ['R2', 'R3', 'R4', 'UR4', 'UR5'])
        self.assertFalse(store['writes'])
        self.assertIn(('RAW', 'R3', 16, 48), edges(main))
        self.assertIn(('RAW', 'R4', 48, 64), edges(main))
        self.assertIn(('WAW', 'R4', 48, 64), edges(main))
        self.assertIn(('RAW', 'R4', 64, 80), edges(main))
        self.assertFalse(any(src == dst for _, _, src, dst in edges(main)))
        self.assertEqual([b['wait_pc'] for b in main['barriers']], [48, 48, 48, 64])
        self.assertFalse(main['hints'])
        self.assertEqual(main['pressure']['R'], {'peak': 3, 'pc': 64})
        self.assertEqual(main['pressure']['UR']['peak'], 2)
        self.assertEqual([r for r in main['live_ranges'] if r['reg'] == 'R4'], [
            {'reg': 'R4', 'start': 48, 'end': 80, 'live_in': False},
            {'reg': 'R4', 'start': 64, 'end': 96, 'live_in': False},
        ])

    def test_viadd_single_destination(self):
        block = analyze(PLAIN + 'VIADD R6, R9, 0x1 ;', PLAIN + '@P0 VIADD R7, R6, UR2 ;')
        first, second = block['instructions']
        self.assertEqual(first['writes'], ['R6'])
        self.assertEqual(first['reads'], ['R9'])
        self.assertEqual(second['writes'], ['R7'])
        self.assertEqual(second['reads'], ['P0', 'R6', 'UR2'])
        self.assertEqual(second['limitations'], ['conditional_write'])
        self.assertIn(('RAW', 'R6', 0, 16), edges(block))

    def test_ffma_guard_and_constants(self):
        block = analyze(
            PLAIN + 'ISETP.NE.AND P0, PT, R0, RZ, PT ;',
            PLAIN + '@!P0 FFMA R4, -|R1|.reuse, R1, R2 ; /* hidden=0x' + '0' * 32 + ' */',
            PLAIN + '@PT FFMA R4, R4, RZ, URZ ;',
            PLAIN + '@UP1 UIADD3.X UR6, UP2, UR4, URZ, UR5, UP3, UPT ;',
        )
        cmp, first, second, uniform = block['instructions']
        self.assertEqual(cmp['writes'], ['P0'])
        self.assertEqual(cmp['reads'], ['R0'])
        self.assertEqual(first['guard'], '@!P0')
        self.assertEqual(first['reads'], ['P0', 'R1', 'R2'])
        self.assertIn('conditional_write', first['limitations'])
        self.assertIn(('RAW', 'P0', 0, 16), edges(block))
        self.assertEqual(second['reads'], ['R4'])
        self.assertFalse(second['limitations'])
        self.assertEqual(uniform['writes'], ['UP2', 'UR6'])
        self.assertEqual(uniform['reads'], ['UP1', 'UP3', 'UR4', 'UR5'])
        self.assertIn({'reg': 'R4', 'start': 0, 'end': 48, 'live_in': True}, block['live_ranges'])

    def test_barriers_and_all_readers(self):
        block = analyze(
            '[B------:R1:W0:Y:S15] LDG.E R6, [R2.64] ;',
            PLAIN + 'FFMA R7, R6, R2, R2 ;',
            '[B0-----:R-:W0:-:S00] MOV R2, R6 ;',
            '[B01----:R-:W-:-:S00] MOV R8, R2 ;',
            '[B-1----:R-:W-:-:S00] NOP ;',
        )
        self.assertEqual([e for e in edges(block) if e[0] == 'WAR'],
                         [('WAR', 'R2', 0, 32), ('WAR', 'R2', 16, 32)])
        self.assertEqual([(s['kind'], s['barrier'], s['wait_pc']) for s in block['barriers']],
                         [('read', 1, 48), ('write', 0, 32), ('write', 0, 48)])
        self.assertEqual(block['hints'], [
            {'kind': 'possible_missing_wait', 'pc': 16, 'src': 0, 'dependency': 'RAW',
             'reg': 'R6', 'barrier': 0},
            {'kind': 'possible_missing_wait', 'pc': 32, 'src': 0, 'dependency': 'WAR',
             'reg': 'R2', 'barrier': 1},
            {'kind': 'possible_redundant_wait', 'pc': 64, 'barrier': 1},
        ])

    def test_block_isolation(self):
        lines = ['[B------:R-:W5:-:S01] MOV R1, R2 ;', 'label:',
                 '[B-----5:R-:W-:-:S01] MOV R2, R1 ;']
        first, second = deps.analyze(lines, [{'start': 0, 'end': 16},
                                             {'start': 16, 'end': 32}])['blocks']
        self.assertIsNone(first['barriers'][0]['wait_pc'])
        self.assertFalse(first['hints'])
        self.assertFalse(second['dependencies'])
        self.assertEqual(second['live_ranges'], [{'reg': 'R1', 'start': 16, 'end': 32, 'live_in': True}])
        self.assertEqual(second['hints'][0]['kind'], 'possible_redundant_wait')

    def test_unknown_implicit_and_symbolic_operands(self):
        block = analyze(
            PLAIN + 'MOV R4, `(R90#1:56:0=0x0) ;',
            PLAIN + 'MYSTERY R4, [R3] ;',
            PLAIN + 'CALL.REL.NOINC `(R50) ;',
            PLAIN + 'BRX R4 `(.L_20) ; /* BRANCH_TARGETS=R5,P1 */',
        )
        mov, unknown, call, branch = block['instructions']
        self.assertFalse(mov['reads'])
        self.assertIn('unknown_opcode', unknown['limitations'])
        self.assertFalse(unknown['writes'])
        self.assertIn('implicit_operands', call['limitations'])
        self.assertFalse(call['reads'])
        self.assertEqual(branch['reads'], ['R4'])
        self.assertIn(('RAW', 'R4', 0, 48), edges(block))

    def test_wide_data_and_address_are_separate(self):
        block = analyze('[B------:R-:W2:-:S00] LDG.E.128 R4, [R0.64+0x10] ;',
                        PLAIN + 'MOV R7, RZ ;',
                        '[B--2---:R-:W-:-:S00] STG.E.64 [R0.64], R4 ;')
        load, _, store = block['instructions']
        self.assertEqual(load['writes'], ['R4', 'R5', 'R6', 'R7'])
        self.assertEqual(load['reads'], ['R0', 'R1'])
        self.assertEqual(store['reads'], ['R0', 'R1', 'R4', 'R5'])
        self.assertEqual(block['hints'][0]['dependency'], 'WAW')
        self.assertEqual(block['hints'][0]['reg'], 'R7')

    def test_block_bounds(self):
        for start, end in [(-16, 0), (1, 16), (0, 15), (0, 32), (16, 0)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                deps.analyze([PLAIN + 'NOP ;'], [{'start': start, 'end': end}])

import json
import unittest

from hopper_sass import address_flow, cfg, deps


def analyze(*ops):
    lines = [s if s.endswith(':') else '[B------:R-:W-:Y:S01] ' + s + ' ;' for s in ops]
    graph = cfg.build(lines)
    code = [s for s in lines if s.startswith('[')]
    return address_flow.analyze(graph, deps.analyze(lines, graph['blocks']), code)


class AddressFlowTests(unittest.TestCase):
    def test_missing_instruction_text(self):
        lines = ['[B------:R-:W-:Y:S01] STS [R2], R8 ;', 'next:',
                 '[B------:R-:W-:Y:S01] LDS R0, [R2+0x4] ;']
        graph = cfg.build(lines)
        result = address_flow.analyze(graph, deps.analyze(lines, graph['blocks']), [])
        self.assertEqual(result['counts'], {'unknown': 1})

    def test_spaces_and_half_open_ranges(self):
        result = analyze('STS.64 [R2+-0x8], R8', 'STG.E [R4.64], R8', 'LDL R10, [R6]',
                         'gap:', 'NOP', 'use:', 'LDS R7, [R2]', 'STG.E.U8 [R4.64+0x3], R7',
                         'STL [R6], R7')
        self.assertEqual(result['pairs'], [
            dict(src=0, dst=64, space='shared', possible='RAW', relation='disjoint'),
            dict(src=16, dst=80, space='global', possible='WAW', relation='overlap'),
            dict(src=32, dst=96, space='local', possible='WAR', relation='overlap'),
        ])
        self.assertEqual(result['counts'], {'overlap': 2, 'disjoint': 1})
        self.assertTrue(result['limitations'])
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_only_adjacent_cross_block_pairs_with_a_store(self):
        self.assertEqual(analyze()['pairs'], [])
        result = analyze('STS [R2], R0', 'LDS R3, [R2]', 'next:', 'LDS R4, [R2]',
                         'STS [R2], R5', 'end:', 'LDG R7, [R2]', 'EXIT',
                         'STS [R2], R8', 'dead:', 'LDS R6, [R2]')
        self.assertEqual(result['pairs'], [])

    def test_join_requires_unchanged_base_on_both_paths(self):
        for reg, expected in [('R7', 'disjoint'), ('R2', 'unknown')]:
            result = analyze('STS [R2], R8', '@P0 BRA `(right)', f'MOV {reg}, R4',
                             'BRA `(join)', 'right:', 'NOP', 'join:', 'LDS R0, [R2+0x4]')
            self.assertEqual(result['pairs'], [dict(src=0, dst=80, space='shared',
                                                    possible='RAW', relation=expected)])

    def test_different_or_missing_sources_at_join(self):
        for left in ('NOP', 'STS [R2], R8'):
            result = analyze('@P0 BRA `(right)', left, 'BRA `(join)', 'right:',
                             'STS [R2], R8', 'join:', 'LDS R0, [R2+0x4]')
            self.assertEqual(result['pairs'], [])

    def test_base_and_descriptor_clobbers(self):
        for op in ('MOV R3, R5', '@P0 MOV R2, R7', 'UMOV UR5, UR6', 'UNKNOWN R9'):
            with self.subTest(op=op):
                result = analyze('STG.E desc[UR4][R2.64], R8', 'mid:', op, 'use:',
                                 'LDG.E R0, desc[UR4][R2.64+0x10]')
                self.assertEqual(result['counts'], {'unknown': 1})

    def test_load_reads_before_it_clobbers_the_base(self):
        result = analyze('STS [R2], R8', 'load:', 'LDS R2, [R2]', 'store:', 'STS [R2+0x4], R8')
        self.assertEqual([p['relation'] for p in result['pairs']], ['overlap', 'unknown'])

    def test_uncomparable_addresses(self):
        for load in ('LDS R0, [R4]', 'LDS R0, [R2+UR4]', '@P0 LDS R0, [R2]'):
            self.assertEqual(analyze('STS [R2], R8', 'next:', load)['counts'], {'unknown': 1})

    def test_loop_cuts_both_back_edge_and_bypass_evidence(self):
        result = analyze('STS [R2], R8', '@P0 BRA `(join)', 'loop:', 'MOV R2, R4',
                         '@P1 BRA `(loop)', 'join:', 'LDS R0, [R2+0x4]', 'next:', 'STS [R2], R8')
        self.assertEqual(result['pairs'], [dict(src=64, dst=80, space='shared',
                                                possible='WAR', relation='disjoint')])

    def test_unknown_jump_and_call(self):
        result = analyze('STS [R2], R8', '@P0 BRX R7 0x0', 'LDS R0, [R2+0x4]')
        self.assertEqual(result['counts'], {'unknown': 1})
        result = analyze('STS [R2], R8', 'CALL.REL.NOINC `(local)', 'LDS R0, [R2+0x4]',
                         'EXIT', 'local:', 'LDS R1, [R2+0x4]', 'EXIT')
        self.assertEqual(result['pairs'], [])

    def test_acyclic_backward_edge_and_dead_unknown_jump(self):
        result = analyze('BRA `(late)', 'early:', 'LDS R0, [R2]', 'EXIT', 'BRX R7 0x0',
                         'late:', 'STS [R2], R8', 'BRA `(early)')
        self.assertEqual(result['pairs'], [dict(src=64, dst=16, space='shared',
                                                possible='RAW', relation='overlap')])

    def test_deep_chain(self):
        chain = [s for i in range(2000) for s in (f'L{i}:', 'NOP')]
        result = analyze('STS [R2], R8', *chain, 'end:', 'LDS R0, [R2]')
        self.assertEqual(result['counts'], {'overlap': 1})

import unittest
from hopper_sass import cfg, deps, pipeline


def inspect(*ops):
    lines = [s if s.endswith(':') else '[B------:R-:W-:Y:S01] ' + s + ' ;' for s in ops]
    graph = cfg.build(lines)
    return pipeline.inspect(graph, deps.analyze(lines, graph['blocks']), lines)


class PipelineTests(unittest.TestCase):
    def test_load_and_conflict(self):
        result = inspect('STG.E [R2.64], R8', 'LDS R9, [R6]', 'LDG.E R0, [R2.64]',
                         'MOV R1, R0', 'MOV R3, R0', 'EXIT', 'STG.E [R2.64], R1')
        self.assertEqual(result['load_consumers'], [dict(load=32, first_use=48, intervening=0)])
        self.assertEqual(result['possible_conflicts'], [dict(space='global', src=0, dst=32, possible='RAW', relation='overlap', byte_ranges=[[0, 4], [0, 4]])])

    def test_tensor_loop(self):
        result = inspect('loop:', 'UTMALDG.2D [UR8], [UR60], desc[UR54]', 'SYNCS.ARRIVE.TRANS64 RZ, [R2], RZ',
                         'WARPGROUP.ARRIVE', '@P1 QGMMA R8, R2, R3, R8', '@P0 BRA `(loop)', 'EXIT')
        self.assertEqual(result['stages'], dict(mma=1, tma=1, sync=1, group=1))
        self.assertEqual(result['loops'][0]['counts']['instructions'], 5)
        self.assertEqual(result['events'][-1]['guard'], '@P1')

    def test_adjacent_ranges(self):
        result = inspect('STS.64 [R2+-0x8], R8', 'LDS R9, [R2]', 'STS.U8 [R2+0x3], R4')
        self.assertEqual(result['address_counts'], {'disjoint': 1, 'overlap': 1})
        self.assertEqual(result['possible_conflicts'][0]['byte_ranges'], [[0, 4], [3, 4]])

    def test_invalidated_pair(self):
        for op in ('MOV R3, R5', '@P0 MOV R2, R7', 'MOV UR5, UR6', 'UNKNOWN R7'):
            result = inspect('STG.E desc[UR4][R2.64], R8', op, 'LDG.E R0, desc[UR4][R2.64+0x10]')
            self.assertEqual(result['address_counts'], {'unknown': 1})

    def test_address_clobber_and_unmodeled_access(self):
        for load in ('LDS R2, [R2]', 'LDS R5, [R6]', 'LDS R5, [R2+UR4]', '@P0 LDS R5, [R2]'):
            result = inspect(load, 'STS [R2+0x10], R7')
            self.assertEqual(result['possible_conflicts'][0]['relation'], 'unknown')

    def test_group_tokens(self):
        result = inspect('HGMMA R4, R8, R12, R4, gsb0', 'QGMMA R4, R8, R12, R4, gsb1',
                         '@P2 IGMMA R8, R4, R12, R8, gsb0', 'WARPGROUP.DEPBAR.LE gsb0, 0x1')
        self.assertEqual(result['async_links'], [dict(kind='group_token', group='gsb0',
                         sources=[0, 32], dst=48, threshold='0x1', conditional=True)])
        self.assertEqual(result['async_review'][0]['pc'], 16)

    def test_block_local_only(self):
        result = inspect('HGMMA R4, R8, R12, R4, gsb0', 'next:', 'WARPGROUP.DEPBAR.LE gsb0, 0x0')
        self.assertFalse(result['async_links'])
        self.assertEqual(len(result['async_review']), 2)

    def test_copy_is_not_barrier_evidence(self):
        result = inspect('UTMALDG.2D [UR8], [UR60]', 'SYNCS.ARRIVE.TRANS64 RZ, [UR4], R0',
                         'SYNCS.PHASECHK.TRANS64 P0, [UR4+0x0], R7')
        self.assertEqual([e['kind'] for e in result['async_links']],
                         ['barrier_operand', 'preceding_copy_only'])
        self.assertEqual([e['src'] for e in result['async_links']], [16, 0])

    def test_stale_arrival(self):
        for stop in ['UMOV UR4, UR8', 'SYNCS.CCTL.IV [UR4]', 'other:', 'UNKNOWN R1']:
            result = inspect('SYNCS.ARRIVE.TRANS64 RZ, [UR4], R0', stop,
                             'SYNCS.PHASECHK.TRANS64 P0, [UR4], R7')
            self.assertFalse(result['async_links'])
            self.assertEqual(result['async_review'][0]['reason'], 'no_local_arrival_operand')

    def test_partial_wait_chain(self):
        result = inspect('HGMMA R4, R8, R12, R4, gsb0', 'WARPGROUP.DEPBAR.LE gsb0, 0x2',
                         'QGMMA R4, R8, R12, R4, gsb0', 'WARPGROUP.DEPBAR.LE gsb0, 0x1',
                         'WARPGROUP.DEPBAR.LE gsb0, 0x0', 'WARPGROUP.DEPBAR.LE gsb0, 0x0')
        links = result['async_links']
        self.assertEqual([x['sources'] for x in links], [[0], [32], []])
        self.assertEqual([x.get('possible_carry_from_wait') for x in links], [None, 16, 48])
        self.assertEqual(result['async_review'], [dict(pc=80, reason='no_local_group_source')])

    def test_guarded_wait_is_not_a_drain(self):
        result = inspect('HGMMA R4, R8, R12, R4, gsb0', '@P0 WARPGROUP.DEPBAR.LE gsb0, 0x0',
                         'WARPGROUP.DEPBAR.LE gsb1, 0x0', 'WARPGROUP.DEPBAR.LE gsb0, 0x0')
        self.assertEqual(result['async_review'], [dict(pc=32, reason='no_local_group_source')])
        self.assertTrue(result['async_links'][-1]['conditional'])
        self.assertEqual(result['async_links'][-1]['possible_carry_from_wait'], 16)

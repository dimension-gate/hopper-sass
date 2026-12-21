import json
import unittest

from hopper_sass import cfg, deps, overlap, pipeline


COPY = 'UTMALDG.2D [UR8], [UR60], desc[UR54]'
BULK = 'UBLKCP.G.S [UR8], [UR60], UR2'
ARRIVE = 'SYNCS.ARRIVE.TRANS64 RZ, [UR4], R0'
CHECK = 'SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR4+0x0], R7'
MMA = 'HGMMA.64x128x16.F32 R8, gdesc[UR12].tnspA, R8, gsb0'
WAIT = 'WARPGROUP.DEPBAR.LE gsb0, 0x0'


def analyze(*ops, use_links=True):
    lines = [s if s.endswith(':') else '[B------:R-:W-:Y:S01] ' + s + ' ;' for s in ops]
    graph = cfg.build(lines)
    data = deps.analyze(lines, graph['blocks'])
    links = pipeline.inspect(graph, data, lines)['async_links'] if use_links else []
    return overlap.analyze(graph, data, [s for s in lines if s.startswith('[')], links)


class OverlapTests(unittest.TestCase):
    def test_local_chain(self):
        report = analyze('loop:', COPY, 'MOV R20, R21', ARRIVE, CHECK, 'NOP', MMA,
                         BULK, 'FFMA R22, R23, R24, R25', WAIT, '@P2 BRA `(loop)')
        chain, = report['chains']
        self.assertEqual([chain[k] for k in ('block', 'loop', 'copy', 'arrival', 'phase', 'mma', 'wait')],
                         [0, 0, 0, 32, 48, 80, 128])
        self.assertEqual(chain['desc'], 'desc[UR54]')
        self.assertEqual(chain['gdesc'], 'gdesc[UR12].tnspA')
        self.assertEqual(chain['data_relation'], 'unknown')
        self.assertFalse(chain['conditional'] or chain['missing'] or chain['wait_may_carry'])
        self.assertEqual(chain['gaps']['copy_to_phase']['isolated_scalars'], 1)
        self.assertEqual(chain['gaps']['phase_to_mma']['intervening'], 1)
        self.assertEqual(chain['gaps']['mma_to_wait'],
                         dict(intervening=2, copies=1, gmmas=0, isolated_scalars=1))
        self.assertTrue(report['limitations'])
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_repeated_text_is_not_data_flow(self):
        copy = COPY.replace('UR54', 'UR12')
        first, second = analyze(copy, CHECK, MMA, 'UMOV UR12, UR6', copy, CHECK, MMA, WAIT)['chains']
        self.assertIsNone(first['same_gdesc_text_as'])
        self.assertEqual((second['same_desc_text_as'], second['same_gdesc_text_as']), (0, 32))
        self.assertEqual(second['data_relation'], 'unknown')
        self.assertEqual(first['gaps']['mma_to_wait']['gmmas'], 1)

    def test_explicit_operands_and_direction_only(self):
        report = analyze('UTMASTG.2D [UR8], [UR60]', 'UBLKCP.S.G [UR8], [UR60], UR2', CHECK,
                         'HMMA R8, gdesc[UR2], R8', 'IGMMA R8, R2, R8 ; /* gdesc[UR2] */',
                         'QGMMA R8, desc[UR2], R8, gsb0', 'HGMMA R8, gdesc[UR4], R8', WAIT)
        chain, = report['chains']
        self.assertEqual(chain['mma'], 96)
        self.assertEqual(chain['missing'], ['copy', 'arrival', 'group', 'wait'])
        self.assertFalse(chain['gaps']['phase_to_mma']['copies'])

    def test_multiple_copies_and_interleaving(self):
        report = analyze('@P1 ' + COPY, BULK, CHECK, COPY, MMA, MMA, WAIT)
        for chain in report['chains']:
            self.assertIsNone(chain['copy'])
            self.assertTrue(chain['conditional'])
            self.assertEqual((chain['copy_count'], chain['copy_span']), (2, [0, 16]))
            self.assertNotIn('copy_to_phase', chain['gaps'])
            self.assertEqual(chain['gaps']['phase_to_mma']['copies'], 1)
        sites = [(h['pc'], h['reason']) for h in report['hints'] if h['action']]
        self.assertEqual(sites.count((32, 'multiple_copies')), 1)
        self.assertIn((64, 'interleaved_copy'), sites)
        self.assertIn((96, 'adjacent_group_wait'), sites)

    def test_no_frozen_operands(self):
        lines = ['[B------:R-:W-:Y:S01] ' + MMA + ' ;']
        graph = cfg.build(lines)
        report = overlap.analyze(graph, deps.analyze(lines, graph['blocks']), [], [])
        self.assertEqual(report['chains'], [])
        self.assertTrue(report['limitations'])

    def test_links_and_block_boundaries(self):
        chain, = analyze(COPY, ARRIVE, CHECK, MMA, WAIT, use_links=False)['chains']
        self.assertEqual(chain['missing'], ['copy', 'arrival', 'wait'])
        chain, = analyze(COPY, ARRIVE, CHECK, 'use:', MMA, 'other:', WAIT)['chains']
        self.assertEqual(chain['missing'], ['copy', 'arrival', 'phase', 'wait'])
        self.assertFalse(chain['gaps'])
        self.assertEqual(chain['block'], 48)
        chain, = analyze(BULK, CHECK, CHECK, MMA, WAIT)['chains']
        self.assertIsNone(chain['copy'])
        self.assertEqual(chain['phase'], 32)

    def test_group_sources_not_carry_expansion(self):
        q = 'QGMMA R8, R4, gdesc[UR14], R8, gsb1'
        i = 'IGMMA R8, gdesc[UR16], R8, gsb0'
        a, b, c = analyze(BULK, CHECK, MMA, q, '@P2 ' + WAIT, i, WAIT.replace('gsb0', 'gsb1'),
                          WAIT.replace('0x0', '0x2'), WAIT)['chains']
        self.assertEqual([a['wait'], b['wait'], c['wait']], [64, 96, 112])
        self.assertEqual(a['copy'], 0)
        self.assertTrue(a['conditional'] and a['wait_may_carry'])
        self.assertFalse(b['conditional'] or b['wait_may_carry'])
        self.assertEqual(c['possible_carry_from_wait'], 64)
        self.assertEqual(c['threshold'], '0x2')
        self.assertTrue(c['wait_may_carry'])

    def test_guarded_source_and_unknown_threshold(self):
        for pos in range(4):
            ops = [COPY, ARRIVE, CHECK, MMA, WAIT]
            ops[pos] = '@P1 ' + ops[pos]
            chain, = analyze(*ops)['chains']
            self.assertTrue(chain['conditional'])
            self.assertFalse(chain['wait_may_carry'])
        report = analyze(MMA, WAIT.replace('0x0', 'UR2'))
        self.assertIn((16, 'wait_may_carry'), [(h['pc'], h['reason']) for h in report['hints']])

    def test_not_independent(self):
        chain, = analyze(MMA, 'MOV R2, R8', 'MOV R3, R4', 'MOV R5, R3', '@P1 MOV R6, R9',
                         'LDG R10, [R11]', 'MOV R12, c[0x0][0x20]', WAIT)['chains']
        self.assertEqual(chain['gaps']['mma_to_wait']['isolated_scalars'], 0)

    def test_shared_wait_and_long_carry_stay_compact(self):
        partial = WAIT.replace('0x0', '0x1')
        report = analyze(COPY, CHECK, *([MMA] * 512), partial, *([MMA, partial] * 1100), WAIT)
        self.assertEqual(len(report['chains']), 1612)
        self.assertEqual(report['chains'][0]['gaps']['mma_to_wait']['gmmas'], 511)
        self.assertLess(max(len(json.dumps(c)) for c in report['chains']), 1500)

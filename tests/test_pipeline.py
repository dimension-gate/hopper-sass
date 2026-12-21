import unittest
from hopper_sass import cfg, deps, pipeline


def inspect(*ops):
    lines = [s if s.endswith(':') else '[B------:R-:W-:Y:S01] ' + s + ' ;' for s in ops]
    graph = cfg.build(lines)
    return pipeline.inspect(graph, deps.analyze(lines, graph['blocks']))


class PipelineTests(unittest.TestCase):
    def test_load_and_conflict(self):
        result = inspect('STG.E [R2.64], R8', 'LDS R9, [R6]', 'LDG.E R0, [R2.64]',
                         'MOV R1, R0', 'MOV R3, R0', 'EXIT', 'STG.E [R2.64], R1')
        self.assertEqual(result['load_consumers'], [dict(load=32, first_use=48, intervening=0)])
        self.assertEqual(result['possible_conflicts'], [dict(space='global', src=0, dst=32, possible='RAW')])

    def test_tensor_loop(self):
        result = inspect('loop:', 'UTMALDG.2D [UR8], [UR60], desc[UR54]', 'SYNCS.ARRIVE.TRANS64 RZ, [R2], RZ',
                         'WARPGROUP.ARRIVE', '@P1 QGMMA R8, R2, R3, R8', '@P0 BRA `(loop)', 'EXIT')
        self.assertEqual(result['stages'], dict(mma=1, tma=1, sync=1, group=1))
        self.assertEqual(result['loops'][0]['counts']['instructions'], 5)
        self.assertEqual(result['events'][-1]['guard'], '@P1')

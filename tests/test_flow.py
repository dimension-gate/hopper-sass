import unittest
from hopper_sass import cfg, deps, flow


def run(*text, latency=None):
    lines = [s if s.endswith(':') else '[B------:R-:W-:Y:S01] ' + s + ' ;' for s in text]
    graph = cfg.build(lines)
    data = deps.analyze(lines, graph['blocks'])
    live = flow.liveness(graph, data)
    return live, flow.schedule(data, lines, latency, live)['windows']


class FlowTests(unittest.TestCase):
    def test_loop(self):
        result, _ = run('loop:', 'MOV R2, R1', 'MOV R1, R3', '@P0 BRA `(loop)', 'EXIT')
        self.assertIn('R1', result['blocks'][0]['live_out'])

    def test_join(self):
        result, _ = run('@P0 BRA `(join)', 'MOV R1, R3', 'join:', '@P1 MOV R1, R4', 'MOV R2, R1')
        self.assertEqual(result['blocks'][0]['live_out'], ['P1', 'R1', 'R3', 'R4'])
        self.assertNotIn('R1', result['blocks'][1]['live_in'])

    def test_order(self):
        _, windows = run('MOV R8, R7', 'MOV R2, R3', 'FMUL R5, R2, R2', 'MOV R3, R5',
                         'LDG.E R4, [R6.64]', 'MOV R1, R2', 'MOV R2, R3', 'MOV R2, R4')
        self.assertEqual(windows[0]['candidate'], [16, 32, 0, 48])
        self.assertEqual(windows[0]['critical_path_instructions'], 3)
        self.assertEqual(windows[1]['candidate'], [80, 96, 112])

    def test_fences(self):
        for stop in ['@P0 MOV R1, R3', 'MOV R2, c[0x0][0x28]', 'BAR.SYNC 0x0', 'EXIT']:
            self.assertFalse(run('MOV R1, R2', stop, 'MOV R2, R1')[1])

    def test_latency_hiding(self):
        _, (w,) = run('FMUL R1, R2, R3', 'FADD R4, R1, R1', 'MOV R6, R7', latency={'FMUL': 3})
        self.assertEqual(w['candidate'], [0, 32, 16])
        self.assertEqual(w['critical_path_steps'], 4)
        self.assertEqual(w['before']['idle_slots'], 2)
        self.assertEqual(w['after']['idle_slots'], 1)
        self.assertEqual(w['steps_saved'], 1)
        self.assertEqual(w['preferred'], 'candidate')

    def test_pressure_veto(self):
        _, (w,) = run('MOV R4, RZ', 'FADD R2, R4, R4', 'MOV R6, RZ',
                      'BRA `(out)', 'out:', 'STG.E [R8.64], R6', latency={'MOV': 3})
        self.assertEqual(w['candidate'], [0, 32, 16])
        self.assertGreater(w['after']['peak_live'], w['before']['peak_live'])
        self.assertEqual(w['preferred'], 'original')

    def test_latency_options(self):
        self.assertEqual(flow.latency_map(['fmul=3', 'MOV=2']), {'FMUL': 3, 'MOV': 2})
        for items in [['MOV=0'], ['MOV=-1'], ['MOV=1', 'mov=2'], ['XYZ=3'], ['MOV']]:
            with self.assertRaises(ValueError):
                flow.latency_map(items)

    def test_register_version_check(self):
        code = {0: dict(reads=[], writes=['R1']), 16: dict(reads=['R1'], writes=[]),
                32: dict(reads=[], writes=['R1'])}
        for order in ([0, 32, 16], [16, 0, 32], [32, 0, 16], [0, 16, 16]):
            with self.assertRaises(ValueError):
                flow.validate_order([0, 16, 32], order, code)

    def test_modifier_latency_override(self):
        for model, steps in [({'FFMA': 4}, 5), ({'FFMA': 4, 'FFMA.FTZ': 2}, 3)]:
            _, (w,) = run('FFMA.FTZ R1, R2, R3, R4', 'MOV R5, R1', latency=model)
            self.assertEqual(w['before']['steps'], steps)

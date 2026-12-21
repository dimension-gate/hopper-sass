import unittest

from hopper_sass.analysis import occupancy, stats


class AnalysisTests(unittest.TestCase):
    def test_resource_bounds(self):
        self.assertEqual(occupancy(33, 0, 128, 0)['blocks_per_sm_upper_bound'], 12)
        self.assertEqual(occupancy(8, 1024, 128, 112 * 1024)['blocks_per_sm_upper_bound'], 2)
        self.assertEqual(occupancy(8, 1024, 128, 112 * 1024 + 1)['blocks_per_sm_upper_bound'], 1)
        self.assertEqual(occupancy(8, 0, 128, 228 * 1024)['blocks_per_sm_upper_bound'], 0)
        self.assertIn('unavailable', occupancy(None, 0, 128, 0))
        with self.assertRaises(ValueError):
            occupancy(8, 0, 32, -1)

    def test_categories(self):
        opcodes = ['@!P1 HGMMA.64', 'LDGDEPBAR', 'UTMALDG.3D', '@UP1 FFMA', 'UNKNOWN']
        lines = ['.entry foo', 'foo:'] + ['    [B------:R-:W-:Y:S08] ' + op + ' ;' for op in opcodes]
        self.assertEqual(stats(lines)['categories'],
                         {'tensor': 1, 'sync': 1, 'memory': 1, 'float': 1, 'other': 1})

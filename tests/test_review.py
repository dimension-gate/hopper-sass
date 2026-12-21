import unittest

from hopper_sass.review import recommendations


class ReviewTests(unittest.TestCase):
    def test_counts_and_evidence(self):
        deps = {'blocks': [{'start': 0, 'instructions': [{'pc': i*16} for i in range(10)], 'hints': []}]}
        pipe = dict(load_consumers=[dict(load=i, first_use=i+16, intervening=0) for i in range(0, 144, 16)],
                    async_review=[], overlap={'hints': []}, possible_conflicts=[],
                    cross_block={'pairs': [dict(src=0, dst=48, relation='disjoint'),
                                           dict(src=0, dst=64, relation='unknown')]})
        out = recommendations({'loops': [[0]]}, deps, pipe, {'windows': []})
        self.assertEqual(out['counts'], {'immediate_load_use': 9, 'unknown_address': 1})
        self.assertEqual([x['pc'] for x in out['examples']], [16, 32, 48, 64])
        self.assertTrue(all(x['loop'] == 0 and x['action'] for x in out['examples']))

    def test_duplicate_evidence(self):
        item = dict(pc=16, reason='no_explicit_group')
        pipe = dict(load_consumers=[], async_review=[item], possible_conflicts=[],
                    overlap={'hints': [dict(item, action='Inspect group assignments.')]},
                    cross_block={'pairs': []})
        out = recommendations({'loops': []}, {'blocks': []}, pipe, {'windows': []})
        self.assertEqual(out['counts'], {'no_explicit_group': 1})

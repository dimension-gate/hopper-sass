"""Compact, evidence-based review items. Never issue rewrite directives."""
from collections import Counter

_ACTION = {
    'no_explicit_group': 'Inspect the encoded GMMA group before inferring a wait.',
    'no_local_group_source': 'Check predecessor blocks for an outstanding group with this token.',
    'no_following_local_group_wait': 'Inspect successor paths for a matching group wait before using results.',
    'no_local_arrival_operand': 'Check the barrier address, issuing warp and phase on incoming paths.',
    'immediate_load_use': 'Check scoreboard stalls here before testing earlier data staging.',
    'possible_missing_wait': 'Check producer completion and alternate synchronization before changing the wait mask.',
    'possible_redundant_wait': 'Inspect incoming paths for barrier sets; a local gap does not justify removal.',
    'overlapping_ranges': 'Check the byte intervals and preserve the reported access order.',
    'unknown_address': 'Resolve the base, access width and predicates before considering reordering.',
    'scalar_candidate': 'Compare the candidate in schedule; verify correctness and latency on isolated hardware.',
}


def recommendations(graph, deps, pipe, schedule):
    """Count all observations but retain at most three examples per reason."""
    counts = Counter()
    examples = []
    loops = {block: i for i, group in enumerate(graph['loops']) for block in group}
    membership = {ins['pc']: loops[b['start']] for b in deps['blocks'] if b['start'] in loops
                  for ins in b['instructions']}

    def add(reason, pc, evidence):
        counts[reason] += 1
        if counts[reason] <= 3:
            examples.append(dict(reason=reason, pc=pc, loop=membership.get(pc), evidence=evidence,
                                 action=evidence.get('action') or _ACTION[reason]))

    for item in pipe['load_consumers']:
        if item['intervening'] == 0:
            add('immediate_load_use', item['first_use'], item)
    async_items = {(x['pc'], x['reason']): x for x in pipe['async_review'] + pipe['overlap']['hints']}
    for (pc, reason), item in async_items.items():
        add(reason, pc, item)
    for block in deps['blocks']:
        for item in block['hints']:
            add(item['kind'], item['pc'], item)
    for pair in pipe['possible_conflicts'] + pipe['cross_block']['pairs']:
        if pair['relation'] != 'disjoint':
            reason = 'overlapping_ranges' if pair['relation'] == 'overlap' else 'unknown_address'
            add(reason, pair['dst'], pair)
    for window in schedule['windows']:
        if window['preferred'] == 'candidate':
            add('scalar_candidate', window['original'][0], {'steps_saved': window['steps_saved'],
                'before': window['before'], 'after': window['after']})
    return dict(counts=counts, examples=examples, scope='Static review only; up to three examples per reason.')

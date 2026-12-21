"""Static review sites; adjacency is not proof of a hardware dependency."""
from collections import Counter


_STAGES = {
    'tma': {'UTMALDG', 'UTMASTG', 'UTMAREDG', 'UBLKCP', 'UBLKRED'},
    'mma': {'HGMMA', 'QGMMA', 'IGMMA', 'HMMA', 'IMMA', 'DMMA'},
    'group': {'WARPGROUP', 'UTMACMDFLUSH', 'LDGDEPBAR', 'DEPBAR'},
    'sync': {'SYNCS', 'BAR', 'MEMBAR', 'FENCE', 'WARPSYNC'},
}
_STAGE = {op: stage for stage, ops in _STAGES.items() for op in ops}
_SPACE = {'LDG': 'global', 'STG': 'global', 'LDS': 'shared', 'STS': 'shared',
          'LDL': 'local', 'STL': 'local', 'LDSM': 'shared', 'STSM': 'shared'}


def inspect(graph, deps):
    """Find direct load consumers, adjacent possible conflicts, and async events."""
    stages, events, consumers, conflicts = Counter(), [], [], []
    loops = {pc: i for i, group in enumerate(graph['loops']) for pc in group}
    loop_counts = [Counter() for _ in graph['loops']]
    for block in deps['blocks']:
        previous, loads = {}, set()
        loop = loops.get(block['start'])
        for ins in block['instructions']:
            pc, name = ins['pc'], ins['mnemonic']
            op = name.partition('.')[0]
            stage = _STAGE.get(op)
            if stage:
                stages[stage] += 1
                events.append(dict(pc=pc, stage=stage, mnemonic=name, loop=loop, guard=ins['guard']))
            if loop is not None:
                loop_counts[loop]['instructions'] += 1
                if stage:
                    loop_counts[loop][stage] += 1
            space = _SPACE.get(op)
            if not space:
                continue
            store = op.startswith('ST')
            if not store:
                loads.add(pc)
            if space in previous:
                src, was_store = previous[space]
                if store or was_store:
                    kind = 'WAW' if store and was_store else 'WAR' if store else 'RAW'
                    conflicts.append(dict(src=src, dst=pc, space=space, possible=kind))
            previous[space] = pc, store
        seen = set()
        for edge in block['dependencies']:
            src, dst = edge['src'], edge['dst']
            if edge['kind'] == 'RAW' and src in loads and src not in seen:
                seen.add(src)
                consumers.append(dict(load=src, first_use=dst, intervening=(dst-src)//16-1))
    return dict(stages=stages, events=events, load_consumers=consumers, possible_conflicts=conflicts,
                loops=[dict(blocks=group, counts=counts) for group, counts in zip(graph['loops'], loop_counts)],
                model='Block-local load uses and adjacent same-space accesses only. No address or async matching.')


def summary(rows):
    """Rank review sites by counts, without inferring duration from instruction mix."""
    ranked = []
    for row in rows:
        pipe = row['pipeline']
        ranked.append(dict(name=row['name'], kind=row['kind'],
                           immediate_load_uses=sum(x['intervening'] == 0 for x in pipe['load_consumers']),
                           mma=pipe['stages'].get('mma', 0), tma=pipe['stages'].get('tma', 0),
                           preferred_windows=sum(w['preferred'] == 'candidate' for w in row['schedule']['windows']),
                           barrier_hints=sum(len(b['hints']) for b in row['deps']['blocks'])))
    return sorted(ranked, key=lambda x: (-x['immediate_load_uses'], -x['barrier_hints'], x['name']))

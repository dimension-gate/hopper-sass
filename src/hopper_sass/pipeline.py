"""Static review sites; adjacency is not proof of a hardware dependency."""
import re
from collections import Counter

from . import address_flow, overlap
from .async_trace import trace
from .forms import split
from .sass_text import PREFIX


_STAGES = {
    'tma': {'UTMALDG', 'UTMASTG', 'UTMAREDG', 'UBLKCP', 'UBLKRED'},
    'mma': {'HGMMA', 'QGMMA', 'IGMMA', 'HMMA', 'IMMA', 'DMMA'},
    'group': {'WARPGROUP', 'UTMACMDFLUSH', 'LDGDEPBAR', 'DEPBAR'},
    'sync': {'SYNCS', 'BAR', 'MEMBAR', 'FENCE', 'WARPSYNC'},
}
_STAGE = {op: stage for stage, ops in _STAGES.items() for op in ops}
_SPACE = {'LDG': 'global', 'STG': 'global', 'LDS': 'shared', 'STS': 'shared',
          'LDL': 'local', 'STL': 'local', 'LDSM': 'shared', 'STSM': 'shared'}


_ADDRESS = re.compile(r'(?:desc\[UR(\d+)\])?\[R(\d+)(\.64)?(?:(?:\+|(?=-))(-?0x[\da-fA-F]+))?\]')
_WIDTH = {'U8': 1, 'S8': 1, 'U16': 2, 'S16': 2, '32': 4, '64': 8, '128': 16}


def _address(line, versions):
    """Return a versioned base and half-open lane-local byte interval, or None."""
    guard, name, args = split(PREFIX.sub('', line).partition(';')[0])
    op, *mods = name.split('.')
    if guard or op not in ('LDG', 'STG', 'LDS', 'STS', 'LDL', 'STL') or len(args) != 2:
        return None
    widths = [m for m in mods if m in _WIDTH]
    if len(widths) > 1 or any(m != 'E' and m not in _WIDTH for m in mods):
        return None
    match = _ADDRESS.fullmatch(args[0 if op.startswith('ST') else 1])
    if not match:
        return None
    desc, base, wide, offset = match.groups()
    regs = ['R' + base]
    if wide or 'E' in mods:
        regs.append(f'R{int(base)+1}')
    if desc:
        regs.extend(['UR' + desc, f'UR{int(desc)+1}'])
    key = tuple((reg, versions[reg]) for reg in regs)
    lo = int(offset or '0', 16)
    return key, [lo, lo + (_WIDTH[widths[0]] if widths else 4)]


def inspect(graph, deps, lines=()):
    """Find direct load consumers, adjacent possible conflicts, and async events."""
    code = [line.strip() for line in lines if line.lstrip().startswith('[')]
    ranges = Counter()
    links, review = [], []
    stages, events, consumers, conflicts = Counter(), [], [], []
    loops = {pc: i for i, group in enumerate(graph['loops']) for pc in group}
    loop_counts = [Counter() for _ in graph['loops']]
    for block in deps['blocks']:
        if code:
            local_links, local_review = trace(block, code)
            links.extend(local_links)
            review.extend(local_review)
        previous, loads = {}, set()
        versions = Counter()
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
            address = _address(code[pc // 16], versions) if space and code else None
            # The current address is read before the instruction writes its result.
            versions.update(ins['writes'])
            if set(ins['limitations']) - {'conditional_write', 'wide_registers'}:
                for key, (old_pc, old_store, _) in previous.items():
                    previous[key] = old_pc, old_store, None
                address = None
            if not space:
                continue
            store = op.startswith('ST')
            if not store:
                loads.add(pc)
            if space in previous:
                src, was_store, prior = previous[space]
                if store or was_store:
                    kind = 'WAW' if store and was_store else 'WAR' if store else 'RAW'
                    pair = dict(src=src, dst=pc, space=space, possible=kind)
                    if address and prior and address[0] == prior[0]:
                        a, b = prior[1], address[1]
                        if a[1] <= b[0] or b[1] <= a[0]:
                            ranges['disjoint'] += 1
                        else:
                            ranges['overlap'] += 1
                            conflicts.append(dict(pair, relation='overlap', byte_ranges=[a, b]))
                    else:
                        ranges['unknown'] += 1
                        conflicts.append(dict(pair, relation='unknown'))
            previous[space] = pc, store, address
        seen = set()
        for edge in block['dependencies']:
            src, dst = edge['src'], edge['dst']
            if edge['kind'] == 'RAW' and src in loads and src not in seen:
                seen.add(src)
                consumers.append(dict(load=src, first_use=dst, intervening=(dst-src)//16-1))
    return dict(cross_block=address_flow.analyze(graph, deps, code),
                overlap=overlap.analyze(graph, deps, code, links),
                stages=stages, events=events, load_consumers=consumers, possible_conflicts=conflicts,
                loops=[dict(blocks=group, counts=counts) for group, counts in zip(graph['loops'], loop_counts)],
                address_counts=ranges, async_links=links, async_review=review,
                model='Adjacent block-local same-space accesses, same lane only. No cross-lane or async proof.')


def summary(rows):
    """Rank review sites by counts, without inferring duration from instruction mix."""
    ranked = []
    for row in rows:
        pipe = row['pipeline']
        ranked.append(dict(name=row['name'], kind=row['kind'],
                           immediate_load_uses=sum(x['intervening'] == 0 for x in pipe['load_consumers']),
                           async_review_count=len(pipe['async_review']),
                           mma=pipe['stages'].get('mma', 0), tma=pipe['stages'].get('tma', 0),
                           preferred_windows=sum(w['preferred'] == 'candidate' for w in row['schedule']['windows']),
                           barrier_hints=sum(len(b['hints']) for b in row['deps']['blocks'])))
    return sorted(ranked, key=lambda x: (-x['immediate_load_uses'], -x['barrier_hints'], x['name']))

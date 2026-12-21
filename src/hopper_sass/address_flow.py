"""Cross-block review of adjacent same-lane memory accesses."""
from collections import Counter, deque


def _dag(blocks, loops):
    # Treat cyclic blocks as empty sources, including at joins with a bypass.
    preds = {pc: [] for pc in blocks}
    for src, block in blocks.items():
        for dst in block['successors']:
            preds[dst].append(src)
    pending = {pc: len(p) for pc, p in preds.items()}
    ready = deque(pc for pc in blocks if not pending[pc] or pc in loops)
    while ready:
        pc = ready.popleft()
        if pc not in loops:
            yield blocks[pc], preds[pc]
        for dst in blocks[pc]['successors']:
            pending[dst] -= 1
            if not pending[dst] and dst not in loops:
                ready.append(dst)


def _join(preds, outgoing):
    last = outgoing.get(preds[0], {}).copy() if preds else {}
    for pred in preds[1:]:
        other = outgoing.get(pred, {})
        for space, (src, store, address) in list(last.items()):
            if space not in other or other[space][0] != src:
                del last[space]
            elif other[space][2] != address:
                last[space] = src, store, None
    return last


def _relation(a, b):
    if not a or not b or a[0] != b[0]:
        return 'unknown'
    (lo, hi), (start, end) = a[1], b[1]
    return 'disjoint' if hi <= start or end <= lo else 'overlap'


def analyze(graph, deps, code):
    """Review known CFG edges. code[pc // 16] is a stripped, prefixed instruction."""
    from .pipeline import _address, _SPACE

    missing = set(graph['unreachable']) | set(graph['maybe_reachable'])
    blocks = {b['start']: b for b in graph['blocks'] if b['start'] not in missing}
    loops = {pc for group in graph['loops'] for pc in group}
    instructions = {b['start']: b['instructions'] for b in deps['blocks']}
    # An unresolved target could add a predecessor anywhere in this section.
    incomplete = any(b['unknown'] for b in blocks.values())
    outgoing, pairs = {}, []
    # All surviving keys name the current version (zero). Kill a key on any
    # write to its registers rather than copying a register file per path.
    current = Counter()
    for block, preds in _dag(blocks, loops):
        start, end = block['start'], block['end']
        last = _join(preds, outgoing)
        for ins in instructions[start]:
            pc = ins['pc']
            op = ins['mnemonic'].partition('.')[0]
            space = _SPACE.get(op)
            opaque = set(ins['limitations']) - {'conditional_write', 'wide_registers'}
            if space:
                store = op.startswith('ST')
                address = None if incomplete or opaque or not code else _address(code[pc // 16], current)
                if space in last:
                    src, was_store, prior = last[space]
                    if not start <= src < end and (store or was_store):
                        kind = 'WAW' if store and was_store else 'WAR' if store else 'RAW'
                        pairs.append(dict(src=src, dst=pc, space=space, possible=kind,
                                          relation=_relation(prior, address)))
                last[space] = pc, store, address

            # A load reads its address before writing its destination registers.
            if opaque or ins['writes']:
                for key, (src, store, address) in last.items():
                    if address and (opaque or any(r in ins['writes'] for r, _ in address[0])):
                        last[key] = src, store, None
        if (block['terminator'] or '').partition('.')[0] not in ('CALL', 'RET'):
            outgoing[start] = last

    pairs.sort(key=lambda p: p['dst'])
    return dict(pairs=pairs, counts=Counter(p['relation'] for p in pairs), limitations=[
        'Adjacent modeled accesses on known edges only; no cross-lane or independence proof.',
        'Cyclic blocks, calls and returns cut flow. Missing or differing sources are omitted.',
        'Any reachable unresolved target makes all section range comparisons unknown.',
        'Only simple unguarded addresses with unchanged explicit bases are compared.',
    ])

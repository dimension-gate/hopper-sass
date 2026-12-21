"""Static control flow for one frozen Hopper text section."""

from .asm import EXPR, TARGETS
from .forms import split
from .sass_text import PREFIX


def _transfer(line):
    body = line.partition(';')[0]  # Drop hidden bits and annotations before splitting.
    guard, name, args = split(PREFIX.sub('', body, count=1))
    op = name.partition('.')[0]
    if op not in ('BRA', 'BRX', 'BRXU', 'JMX', 'JMXU', 'CALL', 'RET', 'EXIT', 'BPT'):
        return None

    # BRA and EXIT can have an explicit predicate in addition to the guard.
    tests = [guard.lstrip('@')]
    if op == 'BRA':
        tests.extend(args[:-1])
    elif op == 'EXIT':
        tests.extend(args)
    if any(t in ('!PT', '!UPT') for t in tests):
        return None
    fallthrough = op == 'CALL' or any(t not in ('', 'PT', 'UPT') for t in tests)

    if op in ('EXIT', 'BPT'):
        targets = ()
    elif m := TARGETS.search(line):
        targets = tuple(s.strip() for s in m[1].split(','))
    else:
        # A label embedded in a register + offset operand is not a destination.
        direct = op == 'BRA' or (op == 'CALL' and len(args) == 1)
        m = EXPR.fullmatch(args[-1]) if direct and args else None
        targets = (m[1] if m else None,)
    return name, fallthrough, targets


def _postorder(edges, root, seen):
    stack = [(root, False)]
    while stack:
        pc, leaving = stack.pop()
        if leaving:
            yield pc
        elif pc not in seen:
            seen.add(pc)
            stack.append((pc, True))
            stack.extend((dest, False) for dest in edges[pc] if dest not in seen)


def _cycles(edges):
    # Iterative Kosaraju, restricted to blocks reachable from PC zero.
    reached = set()
    order = list(_postorder(edges, 0, reached)) if edges else []
    reverse = {pc: [] for pc in reached}
    for pc in reached:
        for dest in edges[pc]:
            reverse[dest].append(pc)
    seen, loops = set(), []
    for pc in reversed(order):
        if pc not in seen:
            group = sorted(_postorder(reverse, pc, seen))
            if len(group) > 1 or pc in edges[pc]:
                loops.append(group)
    return reached, sorted(loops)


def build(lines: list[str]) -> dict:
    """Build a section-local graph with half-open byte PC ranges.

    Calls include the possible return continuation; RET has no guessed target.
    Loops are reachable cyclic SCCs, not individual paths. A reachable unknown
    transfer makes otherwise unreached blocks only possibly reachable.
    """
    labels, transfers = {}, {}
    size = 0
    for raw in lines:
        line = raw.strip()
        if line.endswith(':'):
            labels[line[:-1]] = size
        elif line and not line.startswith(('.', '#')):
            size += 16
            if transfer := _transfer(line):
                transfers[size] = transfer  # Keyed by the exclusive block end.

    bounds = sorted({0, size, *labels.values(), *transfers})
    blocks = []
    for start, end in zip(bounds, bounds[1:]):
        name, fallthrough, targets = transfers.get(end, (None, True, ()))
        successors = {end} if fallthrough and end < size else set()
        unknown = False
        for target in targets:
            dest = labels.get(target)
            if dest is None or dest == size:
                unknown = True
            else:
                successors.add(dest)
        blocks.append(dict(start=start, end=end, successors=sorted(successors),
                           terminator=name, unknown=unknown))

    edges = {b['start']: b['successors'] for b in blocks}
    reached, loops = _cycles(edges)
    missing = sorted(edges.keys() - reached)
    incomplete = any(b['unknown'] and b['start'] in reached for b in blocks)
    return dict(blocks=blocks, loops=loops, unreachable=[] if incomplete else missing,
                maybe_reachable=missing if incomplete else [])

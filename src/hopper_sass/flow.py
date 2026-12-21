"""Section-local may-liveness and illustrative register DAG scheduling."""
from collections import defaultdict, deque
from heapq import heappop, heappush


def liveness(graph, deps):
    """Propagate explicit register uses backwards along known edges."""
    successors = {b['start']: b['successors'] for b in graph['blocks']}
    predecessors = defaultdict(list)
    uses, kills = {}, {}
    incomplete = set()
    for block in deps['blocks']:
        pc = block['start']
        uses[pc], kills[pc] = set(), set()
        for ins in block['instructions']:
            uses[pc].update(set(ins['reads']) - kills[pc])
            if 'conditional_write' not in ins['limitations']:
                kills[pc].update(ins['writes'])
            if set(ins['limitations']) & {'unknown_opcode', 'implicit_operands'}:
                incomplete.add(pc)
        for dest in successors[pc]:
            predecessors[dest].append(pc)

    live_in = {pc: set() for pc in successors}
    live_out = {pc: set() for pc in successors}
    work = deque(reversed(successors))
    queued = set(work)
    while work:
        pc = work.popleft()
        queued.remove(pc)
        live_out[pc] = set().union(*(live_in[d] for d in successors[pc]))
        new = uses[pc] | (live_out[pc] - kills[pc])
        if new != live_in[pc]:
            live_in[pc] = new
            for pred in predecessors[pc]:
                if pred not in queued:
                    work.append(pred)
                    queued.add(pred)
    return {'blocks': [{'start': pc, 'live_in': sorted(live_in[pc]), 'live_out': sorted(live_out[pc])}
                       for pc in successors],
            'unknown_exits': [b['start'] for b in graph['blocks'] if b['unknown']],
            'partial_operands': sorted(incomplete),
            'model': 'Explicit registers and known section-local edges only; not a dead-code proof.'}


# Scalar forms with explicit register operands. Keep the whitelist narrow.
SCALAR = {'FADD', 'FMUL', 'FFMA', 'IADD3', 'IMAD', 'MOV', 'IABS', 'POPC', 'BREV',
          'LOP3.LUT', 'FSEL', 'SEL', 'HADD2', 'HMUL2', 'HFMA2', 'PRMT',
          'IMAD.HI', 'IMAD.HI.U32', 'IMAD.U32', 'IMAD.MOV', 'IMAD.MOV.U32',
          'IMAD.IADD', 'IMAD.IADD.U32', 'IMAD.SHL.U32', 'HFMA2.BF16_V2',
          'HADD2.BF16_V2', 'HMUL2.BF16_V2', 'SHF.L.U32', 'SHF.L.U32.HI',
          'SHF.R.U32', 'SHF.R.U32.HI', 'SHF.R.S32.HI', 'SHF.L.W.U32',
          'SHF.L.W.U32.HI', 'SHF.R.W.U32'}
SCALAR.update(f'{op}.{mod}' for op in ('FADD', 'FMUL', 'FFMA')
              for mod in ('FTZ', 'SAT', 'FTZ.SAT', 'RM', 'RP', 'RZ'))


def latency_map(items):
    result = {}
    for item in items:
        op, _, value = item.partition('=')
        op = op.upper()
        if op not in SCALAR or op in result or not value.isascii() or not value.isdecimal() or int(value) < 1:
            raise ValueError(f'expected unique supported OPCODE=positive_integer, got {item!r}')
        result[op] = int(value)
    return result


def _transfer(live, ins):
    if 'conditional_write' not in ins['limitations']:
        live.difference_update(ins['writes'])
    live.update(ins['reads'])


def validate_order(pcs, order, instructions):
    """Independently check register versions, including final writes and live-ins."""
    if sorted(order) != pcs:
        raise ValueError('candidate is not a permutation of the scalar window')

    def versions(sequence):
        writers, sources, previous = {}, {}, {}
        for pc in sequence:
            for reg in instructions[pc]['reads']:
                sources[pc, reg] = writers.get(reg)
            for reg in instructions[pc]['writes']:
                previous[pc, reg] = writers.get(reg)
                writers[reg] = pc
        return sources, previous, writers

    if versions(pcs) != versions(order):
        raise ValueError('candidate changes register dependencies')


def _window(pcs, edges, instructions, latency, live_out):
    children = {pc: {} for pc in pcs}
    degree = dict.fromkeys(pcs, 0)
    cost = {}
    for pc in pcs:
        name = instructions[pc]['mnemonic']
        cost[pc] = latency.get(name, latency.get(name.partition('.')[0], 1))
    for pc in pcs:
        for dst, kind in edges[pc]:
            if dst in children:
                gap = cost[pc] if kind == 'RAW' else 1
                if dst not in children[pc]:
                    degree[dst] += 1
                children[pc][dst] = max(gap, children[pc].get(dst, 0))
    depth, rank = {}, {}
    for pc in reversed(pcs):
        depth[pc] = 1 + max((depth[d] for d in children[pc]), default=0)
        rank[pc] = max([cost[pc]] + [gap + rank[d] for d, gap in children[pc].items()])

    # Keep delayed producers' consumers off the ready queue until their issue slot.
    ready, delayed, order = [], [], []
    earliest = dict.fromkeys(pcs, 0)
    for pc in pcs:
        if not degree[pc]:
            heappush(ready, (-rank[pc], pc))
    tick = 0
    while ready or delayed:
        if not ready:
            tick = max(tick, delayed[0][0])
        while delayed and delayed[0][0] <= tick:
            _, pc = heappop(delayed)
            heappush(ready, (-rank[pc], pc))
        _, pc = heappop(ready)
        order.append(pc)
        for dst, gap in children[pc].items():
            earliest[dst] = max(earliest[dst], tick + gap)
            degree[dst] -= 1
            if not degree[dst]:
                heappush(delayed, (earliest[dst], dst))
        tick += 1
    if len(order) != len(pcs):
        raise ValueError('cyclic local dependencies')

    def measure(sequence):
        available = defaultdict(int)
        tick = finish = 0
        for pc in sequence:
            tick = max(tick, available[pc])
            finish = max(finish, tick + cost[pc])
            for dst, gap in children[pc].items():
                available[dst] = max(available[dst], tick + gap)
            tick += 1
        live = set(live_out)
        peak = len(live)
        for pc in reversed(sequence):
            _transfer(live, instructions[pc])
            peak = max(peak, len(live))
        return dict(steps=finish, idle_slots=tick-len(sequence), peak_live=peak)

    validate_order(pcs, order, instructions)
    before, after = measure(pcs), measure(order)
    delta = before['steps'] - after['steps']
    prefer = (delta >= 0 and after['peak_live'] <= before['peak_live'] and
              (delta > 0 or after['peak_live'] < before['peak_live']))
    return dict(original=pcs, candidate=order, critical_path_instructions=max(depth.values()),
                critical_path_steps=max(rank.values()), before=before, after=after,
                steps_saved=delta, preferred='candidate' if prefer else 'original')


def schedule(deps, lines, latency=None, flow=None):
    code = [line for line in lines if line.lstrip().startswith('[')]
    exits = {b['start']: b['live_out'] for b in flow['blocks']} if flow else {}
    windows = []
    for block in deps['blocks']:
        edges = defaultdict(list)
        for edge in block['dependencies']:
            edges[edge['src']].append((edge['dst'], edge['kind']))
        instructions = {ins['pc']: ins for ins in block['instructions']}
        live = set(exits.get(block['start'], ()))
        # Scan backwards to seed each window with live-through and live-out values.
        pcs = []
        for ins in reversed(block['instructions']):
            pc = ins['pc']
            text = code[pc // 16].split(']', 1)[1]
            if (ins['mnemonic'] in SCALAR and not ins['guard'] and not ins['limitations']
                    and not ins['waits'] and ins['read_barrier'] is None and ins['write_barrier'] is None
                    and not any(mark in text for mark in ('[', '`', '/*', '.reuse'))):
                if not pcs:
                    boundary = live.copy()
                pcs.append(pc)
            elif pcs:
                if len(pcs) > 1:
                    windows.append(_window(pcs[::-1], edges, instructions, latency or {}, boundary))
                pcs = []
            _transfer(live, ins)
        if len(pcs) > 1:
            windows.append(_window(pcs[::-1], edges, instructions, latency or {}, boundary))
    windows.sort(key=lambda w: w['original'][0])
    return {'model': 'Single issue, RAW result latency (default 1), WAR/WAW order only. '
                     'Estimated live names across register files. Not hardware cycles or executable code.',
            'latency': latency or {}, 'windows': windows}

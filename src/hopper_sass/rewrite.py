"""Offline, fixed-control scalar permutations of frozen Hopper SASS."""
from collections import Counter, defaultdict

from . import cfg, deps, flow
from .asm import Assembler
from .disasm import Disassembler
from .sass_text import PREFIX


def _windows(lines, latency, skipped):
    graph = cfg.build(lines)
    if any(b['unknown'] for b in graph['blocks']):
        skipped['unknown_control_flow'] += 1
        return
    data = deps.analyze(lines, graph['blocks'])
    code, incident, users = {}, defaultdict(list), defaultdict(set)
    cyclic = set(graph['unreachable']).union(*graph['loops'])
    excluded, uncertain = set(), set()
    for block in data['blocks']:
        for ins in block['instructions']:
            pc = ins['pc']
            code[pc] = ins
            op = ins['mnemonic'].partition('.')[0]
            if op in ('CALL', 'RET', 'BRX', 'BRXU', 'JMX', 'JMXU') or 'unknown_opcode' in ins['limitations']:
                skipped['unsupported_control_or_opcode'] += 1
                return
            if block['start'] in cyclic:
                excluded.add(pc)
            if 'conditional_write' in ins['limitations']:
                uncertain.update(ins['writes'])
            for reg in ins['reads'] + ins['writes']:
                users[reg].add(block['start'])
        for edge in block['dependencies']:
            incident[edge['src']].append(edge)
            incident[edge['dst']].append(edge)
    # Block-local edges cannot bound loop-carried, inter-block or guarded definitions.
    uncertain.update(reg for reg, blocks in users.items() if len(blocks) > 1)
    prefixes = [PREFIX.match(s.lstrip())[0] for s in lines if s.lstrip().startswith('[')]

    def reject(window):
        pcs, order = window['original'], window['candidate']
        if window['preferred'] != 'candidate' or pcs == order:
            return 'not_preferred'
        if excluded.intersection(pcs):
            return 'cyclic_or_unreachable_block'
        if any(uncertain.intersection(code[p][field]) for p in pcs for field in ('reads', 'writes')):
            return 'cross_block_or_conditional_register'
        controls = {prefixes[p // 16] for p in pcs}
        if len(controls) != 1 or prefixes[pcs[0] // 16].endswith(':S00] '):
            return 'mixed_control_or_zero_stall'
        flow.validate_order(pcs, order, code)
        position = dict(zip(order, pcs))
        # Hold outside endpoints fixed. If both windows pass separately, neither
        # endpoint can move towards the other, so the combined gap cannot shrink.
        for pc in pcs:
            for edge in incident[pc]:
                src, dst = edge['src'], edge['dst']
                gap = position.get(dst, dst) - position.get(src, src)
                if gap < dst - src:
                    return 'shorter_dependency'
                name = code[src]['mnemonic']
                delay = latency.get(name, latency.get(name.partition('.')[0], 1))
                if edge['kind'] == 'RAW' and gap // 16 < delay:
                    return 'raw_latency'

    live = flow.liveness(graph, data)
    windows = flow.schedule(data, lines, latency, live)['windows']
    if not windows:
        skipped['no_scalar_window'] += 1
    for window in windows:
        if reason := reject(window):
            skipped[reason] += 1
        else:
            yield window['original'], window['candidate']


def _plan(elf, table, latency, kernel):
    decoder = Disassembler(table)
    frozen = ['.arch ' + elf.arch]
    moves, sections, skipped = [], [], Counter()
    # Non-allocated debug frame records describe code, not runtime entry points.
    referenced = {r.symbol.shndx for index, group in elf.relocations.items()
                  if elf.sections[index].name != '.debug_frame' or elf.sections[index].flags & 2
                  for r in group}
    for text in elf.texts:
        lines = list(decoder.block(elf, text))
        base = len(frozen)
        frozen.extend(lines)
        name = elf.primary(text).name
        if kernel is not None and name != kernel:
            continue
        changes, reasons = [], Counter()
        if text.index in referenced or any(a.code == 0x34 for a in elf.info(text)):
            reasons['indirect_entry'] += 1
        else:
            rows = [base + i for i, line in enumerate(lines) if line.lstrip().startswith('[')]
            for pcs, order in _windows(lines, latency, reasons):
                changes.append(dict(original=pcs, candidate=order))
                for dst, src in zip(pcs, order):
                    moves.append((rows[dst // 16], rows[src // 16], text.offset + dst, text.offset + src))
        skipped.update(reasons)
        sections.append(dict(name=name, changes=changes, skipped=dict(reasons)))
    if kernel is not None and not sections:
        raise ValueError(f'no section named {kernel}')
    report = dict(changed_windows=sum(len(s['changes']) for s in sections), sections=sections,
                  skipped=dict(skipped), latency=latency, limitations=[
                      'Preferred fixed-control scalar windows only; no cross-block or conditional register reasoning.',
                      'One issue slot per word. No credit for stalls, waits or simulated idle slots. '
                      'RAW delays (default 1) checked only on edges touching each window.',
                      'Explicit register model only; not hardware safety, semantic equivalence or speedup proof.',
                  ])
    return frozen, moves, report


def reorder(elf, table, latency, kernel=None):
    """Return candidate frozen text and a JSON-compatible report; never execute it."""
    frozen, moves, report = _plan(elf, table, latency, kernel)
    result = frozen.copy()
    for dst, src, _, _ in moves:
        result[dst] = frozen[src]
    return '\n'.join(result) + '\n', report


def verify(elf, table, latency, sass, kernel=None):
    """Recompute allowed orders from the template and verify text and all ELF bytes."""
    frozen, moves, report = _plan(elf, table, latency, kernel)
    sources = {dst: src for dst, src, _, _ in moves}
    if sass != ''.join(frozen[sources.get(i, i)] + '\n' for i in range(len(frozen))):
        raise ValueError('text differs from the permitted frozen candidate')
    expected = bytearray(elf.data)
    for _, _, dst, src in moves:
        expected[dst:dst + 16] = elf.data[src:src + 16]
    if Assembler(table).rebuild(elf, sass.splitlines()) != expected:
        raise ValueError('rebuilt template differs from the expected word permutation')
    return dict(report, verified=True)

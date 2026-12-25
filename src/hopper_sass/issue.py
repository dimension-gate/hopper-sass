"""Instruction cost of a loop per unit of useful work, and the issue-limited time it implies."""
from collections import Counter
import re
from statistics import median

from .analysis import CATEGORY, resources
from .cfg import build
from .disasm import Disassembler
from .forms import split
from .sass_text import PREFIX
from .table_decode import load

SCHEDULERS = 4  # per SM; each issues at most one instruction per cycle
MULTIPLIES = ('HMUL2', 'FMUL', 'DMUL')
IMMEDIATE = re.compile(r'[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|0x[0-9a-f]+)', re.I)


def _register(arg):
    m = re.match(r'[-|~!]*(R\d+)\b', arg)
    return m[1] if m else None


def _code(lines):
    code, pc = {}, 0
    for raw in lines:
        line = raw.strip()
        if line and not line.endswith(':') and not line.startswith(('.', '#')):
            _, name, args = split(PREFIX.sub('', line.partition(';')[0], count=1))
            code[pc] = name.partition('.')[0], args
            pc += 16
    return code


def constant_multiplies(ops):
    """Multiplies by an immediate whose next reader is another multiply, in one straight listing."""
    found, pending = [], {}
    for pc, (op, args) in ops:
        target = _register(args[0]) if args else None
        reads = [r for a in args[1:] if (r := _register(a))]
        for r in reads:
            if r in pending:
                first = pending.pop(r)
                if op in MULTIPLIES:
                    found.append(dict(constant=first, consumer=pc))
        pending.pop(target, None)
        if op in MULTIPLIES and any(IMMEDIATE.fullmatch(a) for a in args[1:]) and reads:
            pending[target] = pc
    return found


def issue(elf, kernel, anchor, per, threads=None, blocks_per_sm=None, measured_cycles=None):
    matches = [s for s in elf.texts if elf.primary(s).name == kernel]
    if len(matches) != 1:
        raise ValueError('expected one matching section')
    if per < 1:
        raise ValueError('anchors per iteration must be positive')
    lines = list(Disassembler(load()).block(elf, matches[0]))
    code, graph = _code(lines), build(lines)
    loops = []
    for group in graph['loops']:
        spans = [b for b in graph['blocks'] if b['start'] in set(group)]
        ops = [(pc, code[pc]) for b in spans for pc in range(b['start'], b['end'], 16) if pc in code]
        marks = [i for i, (_, (op, _)) in enumerate(ops) if op == anchor]
        if len(marks) < 2 * per:
            continue
        # Windows between iteration starts; the median ignores entry, exit and refill code.
        cuts = marks[::per]
        sizes = [b - a for a, b in zip(cuts, cuts[1:])]
        size = median(sizes)
        body = [ops[a:b] for a, b in zip(cuts, cuts[1:]) if abs((b - a) - size) <= size * 0.1]
        mix = Counter(op for w in body for _, (op, _) in w)
        chains = [c for w in body for c in constant_multiplies(w)]
        n = len(body)
        row = dict(first_pc=ops[0][0], anchors=len(marks), iterations_sampled=n, instructions_per_iteration=size,
                   anchor_share_pct=round(100 * per / size, 1),
                   opcodes={op: round(c / n, 1) for op, c in mix.most_common(12)}, categories={}, constant_multiplies=dict(
                       per_iteration=round(len(chains) / n, 1), examples=chains[:3]))
        for op, c in mix.items():
            key = CATEGORY.get(op, 'other')
            row['categories'][key] = round(row['categories'].get(key, 0) + c / n, 1)
        if threads and blocks_per_sm:
            warps = (threads + 31) // 32 * blocks_per_sm
            row['issue_cycles_per_iteration'] = round(size * warps / SCHEDULERS)
            if measured_cycles:
                row['measured_cycles_per_iteration'] = measured_cycles
                row['issue_share_pct'] = round(100 * row['issue_cycles_per_iteration'] / measured_cycles)
        loops.append(row)
    if not loops:
        raise ValueError(f'no loop contains two iterations of {per} {anchor}')
    return dict(resources(elf, matches[0]), anchor=anchor, per_iteration=per, loops=loops)

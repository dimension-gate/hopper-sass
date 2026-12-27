"""Instruction cost of a loop per unit of useful work, and the issue-limited time it implies."""
from collections import Counter
from math import isfinite
import re
from statistics import median

from .analysis import CATEGORY, occupancy, resources
from .cfg import build
from .deps import _instruction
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


def _code(lines, details=None):
    code, pc = {}, 0
    for raw in lines:
        line = raw.strip()
        if line and not line.endswith(':') and not line.startswith(('.', '#')):
            _, name, args = split(PREFIX.sub('', line.partition(';')[0], count=1))
            if details is not None:
                details[pc] = line
            code[pc] = name.partition('.')[0], args
            pc += 16
    return code


def half_repacks(block, details):
    """Report high-half extraction followed by an identity byte permutation.

    Only an unguarded generic PRMT and an unchanged source/temporary within
    the same window and basic block qualify. Count sites, not removable ops.
    """
    pending = {}
    for pc, (op, args) in block:
        if not pending and op != 'SHF':
            continue
        line = details[pc]
        if '.???' in line:
            pending.clear()
            continue
        ins = _instruction(line, pc)
        # A conditional write still kills any matching pending value, but
        # need not invalidate unrelated pairs. Unknown effects kill them all.
        if set(ins['limitations']) - {'wide_registers', 'conditional_write'}:
            pending.clear()
            continue
        plain = [a.removesuffix('.reuse') for a in args]
        if not ins['guard'] and ins['mnemonic'] == 'PRMT' and len(args) == 4:
            _, left, selector, right = plain
            if selector == '0x1054' or selector == '0x5410':
                tmp, src = (left, right) if selector == '0x1054' else (right, left)
                if tmp in pending and pending[tmp][0] == src:
                    yield dict(extract_pc=pending[tmp][1], repack_pc=pc, source=src, temporary=tmp)
        for tmp, (src, _) in list(pending.items()):
            if src in ins['writes'] or tmp in ins['writes']:
                del pending[tmp]
        if (not ins['guard'] and ins['mnemonic'] == 'SHF.R.U32.HI' and len(args) == 4
                and plain[1:3] == ['RZ', '0x10'] and plain[0] != plain[3]
                and all(re.fullmatch(r'R\d+', a) for a in (plain[0], plain[3]))):
            pending[plain[0]] = plain[3], pc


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
        if target and op in MULTIPLIES and any(IMMEDIATE.fullmatch(a) for a in args[1:]) and reads:
            pending[target] = pc
    return found


def data_immediates(op, args):
    """Immediate data operands, without shift amounts, byte selectors and truth tables."""
    if CATEGORY.get(op) not in ('integer', 'float'):
        return []
    skip = {'SHF': (2,), 'PRMT': (2,), 'LOP3': (len(args) - 2,), 'LEA': range(3, len(args))}.get(op, ())
    return [a for i, a in enumerate(args) if i and i not in skip and IMMEDIATE.fullmatch(a)]


def is_copy(op, args):
    """A plain register-to-register move, including the IMAD spelling the compiler prefers."""
    if op == 'IMAD' and len(args) == 4 and args[1] == args[2] == 'RZ':
        source = args[3]
    elif op == 'MOV' and len(args) > 1:
        source = args[1]
    else:
        return False
    return re.fullmatch(r'R\d+(\.reuse)?', source) is not None


def repeated_immediates(windows):
    """Values used at least once in every sampled iteration, most frequent first."""
    sites = [{} for _ in windows]
    for seen, window in zip(sites, windows):
        for pc, (op, args) in window:
            for value in data_immediates(op, args):
                seen.setdefault(value, []).append((pc, op))
    rows = []
    for value in set.intersection(*map(set, sites)):
        uses = [use for seen in sites for use in seen[value]]
        ops = Counter(op for _, op in uses)
        rows.append(dict(value=value, per_iteration=round(len(uses) / len(windows), 1),
                         opcodes={op: round(c / len(windows), 1) for op, c in ops.most_common()},
                         examples=[pc for pc, _ in uses[:3]]))
    return sorted(rows, key=lambda row: (-row['per_iteration'], row['value']))


def issue(elf, kernel, anchor, per, threads=None, blocks_per_sm=None, measured_cycles=None):
    matches = [s for s in elf.texts if elf.primary(s).name == kernel]
    if len(matches) != 1:
        raise ValueError('expected one matching section')
    if per < 1:
        raise ValueError('anchors per iteration must be positive')
    if (threads is None) != (blocks_per_sm is None):
        raise ValueError('provide both --threads and --blocks-per-sm')
    if measured_cycles is not None:
        if threads is None or not isfinite(measured_cycles) or measured_cycles <= 0:
            raise ValueError('measured cycles must be positive and finite and require a launch shape')
    info = resources(elf, matches[0])
    if threads is not None:
        limits = occupancy(info['registers'], info['static_shared_bytes'], threads, 0, extra_reserved=0)
        if not 1 <= blocks_per_sm <= limits.get('blocks_per_sm_upper_bound', 0):
            raise ValueError('resident block count exceeds static limits or is not positive')
    lines = list(Disassembler(load(), partial=True).block(elf, matches[0]))
    details = {}
    code, graph = _code(lines, details), build(lines)
    loops = []
    for group in graph['loops']:
        members = set(group)
        spans = [b for b in graph['blocks'] if b['start'] in members]
        ops = [(pc, code[pc]) for b in spans for pc in range(b['start'], b['end'], 16) if pc in code]
        marks = [i for i, (_, (op, _)) in enumerate(ops) if op == anchor]
        if len(marks) != per and len(marks) < 2 * per:
            continue
        # Windows between iteration starts; the median ignores entry, exit and refill code.
        # A loop that was not unrolled holds exactly one iteration: take all of it.
        cuts = [0, len(ops)] if len(marks) == per else marks[::per]
        sizes = [b - a for a, b in zip(cuts, cuts[1:])]
        size = median(sizes)
        body = [ops[a:b] for a, b in zip(cuts, cuts[1:]) if abs((b - a) - size) <= size * 0.1]
        if not body:
            raise ValueError(f'no consistent anchor windows at PC {ops[0][0]:#x}: {sizes}')
        mix = Counter(op for w in body for _, (op, _) in w)
        # Never join a producer and consumer across a branch or a label.
        starts = {b['start'] for b in spans}
        chains, repacks = [], []
        for window in body:
            boundaries = [0] + [i for i, (pc, _) in enumerate(window) if i and pc in starts] + [len(window)]
            for start, end in zip(boundaries, boundaries[1:]):
                block = window[start:end]
                chains.extend(constant_multiplies(block))
                repacks.extend(half_repacks(block, details))
        n = len(body)
        copies = [pc for w in body for pc, (op, args) in w if is_copy(op, args)]
        categories = Counter()
        for op, count in mix.items():
            categories[CATEGORY.get(op, 'other')] += count
        row = dict(whole_loop=len(marks) == per, window_sizes=sizes, first_pc=ops[0][0], anchors=len(marks), iterations_sampled=n, instructions_per_iteration=size,
                   anchor_share_pct=round(100 * per / size, 1),
                   opcodes={op: round(c / n, 1) for op, c in mix.most_common()},
                   categories={k: round(v / n, 1) for k, v in categories.items()}, constant_multiplies=dict(
                       per_iteration=round(len(chains) / n, 1), examples=chains[:3]),
                   half_repacks=dict(per_iteration=round(len(repacks) / n, 1), examples=repacks[:3]),
                   register_copies=dict(per_iteration=round(len(copies) / n, 1), examples=copies[:3]),
                   repeated_immediates=repeated_immediates(body))
        if threads and blocks_per_sm:
            warps = (threads + 31) // 32 * blocks_per_sm
            row['issue_cycles_per_iteration'] = round(size * warps / SCHEDULERS)
            if measured_cycles is not None:
                row['measured_cycles_per_iteration'] = measured_cycles
                ratio = 100 * row['issue_cycles_per_iteration'] / measured_cycles
                if not isfinite(ratio):
                    raise ValueError('measured cycles too small')
                row['issue_share_pct'] = round(ratio)
        loops.append(row)
    if not loops:
        raise ValueError(f'no loop contains exactly {per} {anchor}, or two iterations of {per}')
    return dict(info, anchor=anchor, per_iteration=per, loops=loops,
                partially_decoded=sum('.??? ;' in line for line in lines),
                scope='Static SCC listing, not an execution path. Issue cycles assume all listed instructions issue.')


def _select(report, pc, side):
    matches = [row for row in report['loops'] if pc is None or row['first_pc'] == pc]
    if len(matches) != 1:
        pcs = ', '.join(hex(row['first_pc']) for row in report['loops'])
        raise ValueError(f'select exactly one loop with --{side}-pc; available: {pcs}')
    return matches[0]


def compare_issue(baseline, candidate, kernel, anchor, per, *, before_pc=None, after_pc=None, after_per=None):
    """Contrast independent windows, never pairing SCCs by their list order."""
    if baseline.arch != candidate.arch:
        raise ValueError('architecture mismatch')
    if after_per is None:
        after_per = per
    old = issue(baseline, kernel, anchor, per)
    new = issue(candidate, kernel, anchor, after_per)
    if old['kind'] != new['kind']:
        raise ValueError('kernel/function mismatch')
    a, b = _select(old, before_pc, 'before'), _select(new, after_pc, 'after')
    key = 'instructions_per_iteration'
    delta = {key: b[key] - a[key], 'instructions_pct': round(100 * (b[key] - a[key]) / a[key], 2)}
    for field in ('constant_multiplies', 'register_copies', 'half_repacks'):
        delta[field + '_per_iteration'] = round(b[field]['per_iteration'] - a[field]['per_iteration'], 1)
    for field in ('registers', 'static_shared_bytes', 'text_bytes'):
        delta[field] = None if None in (old[field], new[field]) else new[field] - old[field]
    for field in ('opcodes', 'categories'):
        counts = {k: round(b[field].get(k, 0) - a[field].get(k, 0), 1) for k in a[field].keys() | b[field].keys()}
        delta[field] = {k: counts[k] for k in sorted(counts, key=lambda k: (-abs(counts[k]), k)) if counts[k]}
    uses = [Counter({i['value']: i['per_iteration'] for i in row['repeated_immediates']}) for row in (a, b)]
    counts = {v: round(uses[1][v] - uses[0][v], 1) for v in uses[0].keys() | uses[1].keys()}
    delta['repeated_immediates'] = {v: counts[v] for v in sorted(counts, key=lambda v: (-abs(counts[v]), v)) if counts[v]}
    warnings = []
    if a['whole_loop'] != b['whole_loop']:
        warnings.append('One side counts a whole loop and the other counts anchor windows. Check boundary overhead.')
    partial = dict(before=old['partially_decoded'], after=new['partially_decoded'])
    if any(partial.values()):
        warnings.append('Some forms lack operands. Copy, multiply and literal counts may be incomplete.')
    return dict(architecture=baseline.arch, kernel=kernel, anchor=anchor, per_iteration=per,
                after_per_iteration=after_per, partially_decoded=partial, warnings=warnings,
                delta=delta, before=a, after=b,
                scope='Static changes only. Check the same work is represented, then verify outputs and measure runtime.')

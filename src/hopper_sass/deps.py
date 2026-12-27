"""Block-local register and scheduling hints for frozen Hopper SASS."""
import re
from collections import defaultdict

from .forms import split
from .sass_text import PREFIX, TOKEN, ZERO

_LOAD = {'LD', 'LDG', 'LDL', 'LDS', 'LDC', 'ULDC'}
_STORE = {'ST', 'STG', 'STL', 'STS'}
_SCALAR = set('MOV UMOV FADD FMUL FFMA FSEL FMNMX MUFU HADD2 HMUL2 HFMA2 '
              'SEL USEL SHF USHF PRMT UPRMT IABS POPC UPOPC BREV VIADD'.split())
_CARRY = {'IADD3', 'UIADD3', 'IMAD', 'UIMAD', 'LEA', 'ULEA'}
_TWO_OUT = {'ISETP', 'UISETP', 'FSETP', 'DSETP', 'PLOP3', 'UPLOP3', 'SHFL'}
_DOUBLE = {'DADD', 'DMUL', 'DFMA', 'DSETP'}
_SPECIAL = {'S2R', 'S2UR', 'CS2R'}
_CONTROL = {'BRA', 'BRX', 'BRXU', 'EXIT', 'NOP', 'YIELD', 'CALL', 'RET'}
_SYMBOL = re.compile(r'`\([^()]*\)')


def _outputs(op, args, limits):
    """Number of leading destination operands, not number of registers."""
    if op in _SPECIAL or op in {'CALL', 'RET', 'DEPBAR'}:
        limits.append('implicit_operands')
    if op in _STORE or op in _CONTROL or op == 'DEPBAR':
        return 0
    if op in _TWO_OUT:
        return 2
    if op in _CARRY:
        # Carry outputs precede the arithmetic sources; .X inputs follow them.
        n = 1
        while n < len(args) and args[n].startswith(('P', 'UP')):
            n += 1
        return n
    if op in {'LOP3', 'ULOP3', 'R2UR'}:
        return 2 if args[0].startswith(('P', 'UP')) else 1
    if op in _SCALAR or op in _LOAD or op in _DOUBLE or op in _SPECIAL:
        return 1
    limits.extend(['unknown_opcode', 'implicit_operands'])
    return 0  # Possible reads only; don't invent a definition that kills a value.


def _width(arg, token, op, mods, index, outputs):
    if token[1] not in ('R', 'UR'):
        return 1
    if '[' in arg:
        # Address and descriptor pairs are independent of the data width.
        descriptor = arg.startswith('desc[') and token.start() == len('desc[')
        extended = (op in {'LD', 'LDG', 'ST', 'STG'} and 'E' in mods and token[1] == 'R'
                    and not arg.startswith('.U32', token.end()))
        return 2 if descriptor or extended or arg.startswith('.64', token.end()) else 1
    if op in _LOAD or op in _STORE:
        return 4 if '128' in mods else 2 if '64' in mods else 1
    if op in _DOUBLE or ('WIDE' in mods and index in (0, outputs + 2)):
        return 2
    return 1


def _instruction(line, pc):
    prefix = PREFIX.match(line)
    if not prefix:
        raise ValueError(f'invalid frozen prefix at {pc:#x}')
    # Neither symbol names (including relocation expressions) nor comments are operands.
    body = _SYMBOL.sub('0x0', line[prefix.end():].partition(';')[0])
    guard, mnemonic, args = split(body)
    op, *mods = mnemonic.split('.')
    limits = []
    outputs = _outputs(op, args, limits)
    reads, writes = set(), set()
    pred = guard.lstrip('@!')
    if guard in ('@!PT', '@!UPT'):
        args = ()
    for i, arg in enumerate(args):
        target = writes if i < outputs else reads
        for token in TOKEN.finditer(arg):
            kind, number = token.groups()
            if kind not in ZERO or not number.isdigit():  # Skip RZ/URZ and PT/UPT.
                continue
            base = int(number)
            width = _width(arg, token, op, mods, i, outputs)
            if width > 1 and 'wide_registers' not in limits:
                limits.append('wide_registers')
            target.update(kind + str(n) for n in range(base, min(base + width, ZERO[kind])))
    if pred and pred not in ('PT', 'UPT'):
        reads.add(pred)
        if writes:
            limits.append('conditional_write')
    waits, read, write, _, _ = prefix.groups()
    return {'pc': pc, 'mnemonic': mnemonic, 'guard': guard,
            'reads': sorted(reads), 'writes': sorted(writes),
            'waits': [int(c) for c in waits if c != '-'],
            'read_barrier': None if read == '-' else int(read),
            'write_barrier': None if write == '-' else int(write), 'limitations': limits}


def _liveness(code, start):
    """Walk backwards, closing used values at unconditional definitions."""
    live = {kind: {} for kind in ZERO}
    pressure = {kind: {'peak': 0, 'pc': None} for kind in ZERO}
    ranges = []
    for ins in reversed(code):
        pc = ins['pc']
        if 'conditional_write' not in ins['limitations']:
            for reg in ins['writes']:
                end = live[reg.rstrip('0123456789')].pop(reg, None)
                if end is not None:
                    ranges.append({'reg': reg, 'start': pc, 'end': end, 'live_in': False})
        for reg in ins['reads']:
            live[reg.rstrip('0123456789')].setdefault(reg, pc + 16)
        for kind, regs in live.items():
            if regs and len(regs) >= pressure[kind]['peak']:
                pressure[kind] = {'peak': len(regs), 'pc': pc}
    for regs in live.values():
        for reg, end in regs.items():
            ranges.append({'reg': reg, 'start': start, 'end': end, 'live_in': True})
    ranges.reverse()
    return ranges, pressure


def _block(code, start, end):
    writers, readers = {}, defaultdict(list)
    pending, settings = defaultdict(list), {}
    edges, hints = [], []

    def edge(kind, reg, src, dst):
        edges.append({'kind': kind, 'reg': reg, 'src': src, 'dst': dst})
        setting = settings.get((src, 'read' if kind == 'WAR' else 'write'))
        if setting and setting['wait_pc'] is None:
            hints.append({'kind': 'possible_missing_wait', 'pc': dst, 'src': src,
                          'dependency': kind, 'reg': reg, 'barrier': setting['barrier']})

    for ins in code:
        pc = ins['pc']
        # Wait before using operands or rearming the same slot. Drain each set once.
        for slot in ins['waits']:
            group = pending.pop(slot, [])
            if not group:
                hints.append({'kind': 'possible_redundant_wait', 'pc': pc, 'barrier': slot})
            for setting in group:
                setting['wait_pc'] = pc
        for kind in ('read', 'write'):
            slot = ins[kind + '_barrier']
            if slot is not None:
                setting = {'pc': pc, 'kind': kind, 'barrier': slot, 'wait_pc': None}
                settings[pc, kind] = setting
                pending[slot].append(setting)

        for reg in ins['reads']:
            if reg in writers:
                edge('RAW', reg, writers[reg], pc)
        for reg in ins['writes']:
            if reg in writers:
                edge('WAW', reg, writers[reg], pc)
            for reader in readers.pop(reg, ()):
                edge('WAR', reg, reader, pc)
            writers[reg] = pc
        # Record reads last to avoid self-edges for read-modify-write instructions.
        for reg in ins['reads']:
            readers[reg].append(pc)

    ranges, pressure = _liveness(code, start)
    return {'start': start, 'end': end, 'instructions': code, 'dependencies': edges,
            'live_ranges': ranges, 'pressure': pressure,
            'barriers': list(settings.values()), 'hints': hints}


def analyze(lines, blocks):
    """Analyze one frozen section and disjoint [start, end) byte-PC blocks.

    All PCs are section-relative. Live ranges include the last read (end exclusive).
    Pressure is the peak number of live registers before an instruction, by file.
    """
    text = [line.strip() for line in lines if line.lstrip().startswith('[')]
    result = []
    for block in blocks:
        start, end = block['start'], block['end']
        if start % 16 or end % 16 or not 0 <= start <= end <= 16 * len(text):
            raise ValueError(f'invalid block range [{start}, {end})')
        code = [_instruction(text[pc // 16], pc) for pc in range(start, end, 16)]
        result.append(_block(code, start, end))
    return {'blocks': result, 'limitations': [
        'Local register estimates only; no memory aliasing, implicit operands or live-outs.',
        'Unknown opcodes give possible reads only. Wide register groups are estimates.',
        'Edges use lexical writes; conditional writes do not kill liveness. Paths are not resolved.',
        'Each prefix wait matches all prior outstanding local sets of its slot; waits may cross blocks.',
        'No instruction latencies are modeled; hints do not verify hardware scheduling legality.',
    ]}

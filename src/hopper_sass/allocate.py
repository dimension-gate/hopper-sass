"""Linear scan for single-assignment, scalar GPRs in standalone SASS."""
import re
from collections import defaultdict

from . import asm, deps
from .flow import SCALAR
from .forms import split
from .sass_text import PREFIX, TOKEN, ZERO, operand

_AUTO = re.compile(r'\.regcount +auto')
_TEMP = re.compile(r'%[A-Za-z_]\w*', re.ASCII)
_FIXED = {'ULDC', 'ULDC.64', 'LDC.64', 'LDG.E.64', 'LDG.E.128', 'STG.E.64',
          'STG.E.128', 'IMAD.WIDE', 'IMAD.WIDE.U32', 'DADD', 'DMUL', 'DFMA'}
_ALLOWED = SCALAR | _FIXED | {'LDG.E', 'STG.E', 'LDC', 'NOP', 'EXIT'}
_TAIL = 2  # Spare GPRs above the highest used register, inside the declaration.


def _intervals(block):
    fixed = {0, 1}
    spans = {}
    pending = defaultdict(set)
    unready = set()

    def release(slot, pc):
        for name in pending.pop(slot, ()):
            spans[name]['end'] = pc
            unready.discard(name)

    end = 16 * len(block.lines)
    for i, line in enumerate(block.lines):
        pc = 16 * i
        at = f'{block.name}+{pc:#x}'
        prefix = PREFIX.match(line)
        waits, read, write = prefix.group(1, 2, 3) if prefix else ('', '-', '-')
        for slot in waits.replace('-', ''):
            release(slot, pc)  # Waits precede operand access and barrier rearming.
        body = line[prefix.end():] if prefix else line
        if not body.endswith(';') or not body[:-1].strip() or '`' in body or '/*' in body:
            raise ValueError(f'{at}: expected plain instruction without symbols or hidden bits')
        guard, mnemonic, args = split(body)
        if guard not in ('', '@PT'):
            raise ValueError(f'{at}: conditional instruction not supported')
        if mnemonic not in _ALLOWED or (not args and mnemonic not in ('NOP', 'EXIT')):
            raise ValueError(f'{at}: unsupported instruction {mnemonic}')
        if mnemonic == 'EXIT' and (args or pc + 16 != end):
            raise ValueError(f'{at}: only an unconditional final EXIT is supported')
        op, *mods = mnemonic.split('.')
        outputs = deps._outputs(op, args, [])
        for j, arg in enumerate(args):
            if '%' not in arg:
                for token in TOKEN.finditer(arg):
                    kind, number = token.groups()
                    if kind not in ('R', 'UR') or number == 'Z':
                        continue
                    base = int(number)
                    limit = base + deps._width(arg, token, op, mods, j, outputs)
                    if limit > ZERO[kind]:
                        raise ValueError(f'{at}: register group out of range: {arg}')
                    if kind == 'R':
                        fixed.update(range(base, limit))
                continue

            temp = _TEMP.search(arg)
            if (not temp or mnemonic in _FIXED or '[' in arg or
                    operand(_TEMP.sub('R0', arg)).slots != (('R', 0),)):
                raise ValueError(f'{at}: expected a scalar GPR, not a wide or address operand: {arg}')
            name = temp[0]
            defining = j < outputs
            if defining:
                if name in spans:
                    raise ValueError(f'{at}: redefinition of {name}')
                spans[name] = {'name': name, 'start': pc, 'end': pc + 16}
            else:
                if name not in spans or spans[name]['start'] == pc:
                    raise ValueError(f'{at}: use before definition of {name}')
                if name in unready:
                    raise ValueError(f'{at}: missing write barrier wait for {name}')
                spans[name]['end'] = pc + 16

            # Hold late reads and writes even past the lexical last use. A load
            # without W cannot be consumed; a store without R pins data to exit.
            slot = write if defining else read
            if slot != '-' or op in ('LDG', 'LDC', 'STG'):
                pending[slot].add(name)
                if defining:
                    unready.add(name)

    for slot in list(pending):
        release(slot, end)
    return fixed, list(spans.values())


def _entry(block, budget):
    if not block.entry:
        raise ValueError('allocation requires standalone .entry blocks')
    fixed, intervals = _intervals(block)
    count = max(fixed) + 1 + _TAIL
    if count > budget:
        raise ValueError(f'{block.name}: fixed registers require {count}, budget is {budget}')
    # At most 255 slots. Scan in ascending order, expiring at exclusive end PCs.
    free_at = {r: 0 for r in range(2, budget - _TAIL) if r not in fixed}
    allocation = {}
    for span in intervals:
        reg = next((r for r, end in free_at.items() if end <= span['start']), None)
        if reg is None:
            raise ValueError(f"{block.name}: register budget {budget} exhausted at {span['name']}")
        free_at[reg] = span['end']
        allocation[span['name']] = f'R{reg}'
        count = max(count, reg + 1 + _TAIL)
    return {'name': block.name, 'intervals': intervals, 'allocation': allocation, 'regcount': count}


def allocate(source, table, max_registers=255):
    """Return assemblable text and a JSON report with entry-relative [start, end) byte PCs.

    Fixed GPRs are reserved throughout each entry. No spilling, rescheduling or
    hardware safety checks. Explicit numeric declarations are kept if sufficient.
    """
    if type(max_registers) is not int or not 1 <= max_registers <= 255:
        raise ValueError('max_registers must be an integer in [1, 255]')
    lines = source.splitlines(keepends=True)
    _, blocks = asm.source(f'.regcount {max_registers}' if _AUTO.fullmatch(line.strip()) else line
                           for line in lines)
    entries = []
    positions = iter(enumerate(lines))
    for block in blocks:
        if block.regcount > max_registers:
            raise ValueError(f'{block.name}: declared regcount exceeds budget {max_registers}')
        entry = _entry(block, block.regcount)
        entries.append(entry)
        for i, line in positions:
            text = line.strip()
            if text == '.endentry':
                break
            if _AUTO.fullmatch(text):
                lines[i] = line.replace('auto', str(entry['regcount']))
            elif text.startswith('.regcount '):
                entry['regcount'] = block.regcount
            elif '%' in text and not text.startswith(('#', '.')) and not text.endswith(':'):
                lines[i] = _TEMP.sub(lambda m: entry['allocation'][m[0]], line)

    # Standalone runs the table encoder on every instruction and validates metadata.
    asm.Assembler(table).standalone(lines)
    return ''.join(lines), {'entries': entries, 'max_registers': max_registers,
                            'limitations': ['No latency modeling or hardware scheduling guarantees.']}

"""Strict inverse of the sm_90 table. No instruction-word input or cache."""
import math
import struct
from collections import defaultdict
from functools import lru_cache

from .sass_text import Operand, parse
from .table_decode import Decoder, Hidden


@lru_cache(maxsize=4096)
def float_bits(kind, text):
    width = int(kind[1:])
    sign = int(text.startswith('-')) << (width - 1)
    special = text.lstrip('+-').upper()
    if special in ('INF', 'QNAN', 'SNAN'):
        fraction = {16: 10, 32: 23, 64: 52}[width]
        exponent = (1 << (width-1)) - (1 << fraction)
        return sign | exponent | {'INF': 0, 'QNAN': 1 << (fraction-1),
                                  'SNAN': 1 << (fraction-2)}[special]
    fmt = '>' + {16: 'e', 32: 'f', 64: 'd'}[width]
    try:
        value = float(text)
        data = struct.pack(fmt, value)
    except (OverflowError, struct.error) as exc:
        raise ValueError('float overflow') from exc
    if (not math.isfinite(value) or struct.unpack(fmt, data)[0] != value or
            (not value and any(c in '123456789' for c in text.lower().partition('e')[0]))):
        raise ValueError(f'not representable as {kind}: {text}')
    return int.from_bytes(data, 'big')


class Slot:
    """One numeric component, possibly split, scaled, signed or PC-relative."""
    def __init__(self, fields):
        self.kind = fields[0]['kind']
        self.fp = self.kind.startswith('f')
        self.relative = any(f.get('relative') for f in fields)
        self.segments = []
        mask = 0
        for f in fields:
            bits = (1 << f['width']) - 1
            shift = f['value_bit']
            if f['kind'] != self.kind or mask & (bits << shift):
                raise ValueError(f'inconsistent slot: {fields}')
            mask |= bits << shift
            self.segments.append((shift, bits, f.get('xor', 0), f['lo_bit']))
        signed = any(f['signed'] for f in fields) and not self.fp
        limit = 1 << (mask.bit_length() - int(signed))
        self.low = -limit if signed else 0
        self.high = limit - 1
        self.holes = ((1 << mask.bit_length()) - 1) ^ mask

    def encode(self, value, pc):
        if self.fp:
            value = float_bits(self.kind, value)
        if self.relative:
            value -= pc + 16
        if not self.low <= value <= self.high or value & self.holes:
            raise ValueError(f'{self.kind} out of range or misaligned: {value}')
        result = 0
        for shift, mask, xor, lo in self.segments:
            result |= (((value >> shift) & mask) ^ xor) << lo
        return result


class Argument:
    def __init__(self, spec, fields):
        if spec.get('incomplete'):
            raise ValueError('incomplete table')
        self.formats = {}
        for raw, fmt in spec.get('formats', {'0': spec['format']}).items():
            if any(isinstance(t, str) and ('INVALID' in t or '???' in t) for t in fmt):
                continue
            key = tuple(fmt)
            if key in self.formats:
                raise ValueError(f'ambiguous operand format: {key}')
            self.formats[key] = int(raw, 16)
        self.required = frozenset(spec['flags'])
        self.flags = []
        groups = defaultdict(list)
        for f in fields:
            if 'slot' in f:
                groups[f['slot']].append(f)
            else:
                self.flags.append((f['kind'], f['xor'], f['lo_bit']))
        self.allowed = self.required.union(a for a, _, _ in self.flags)
        self.fixed = {int(i): tuple(v) for i, v in spec.get('literals', {}).items()}
        self.slots = {i: Slot(fs) for i, fs in groups.items()}
        kinds = {i: v[0] for i, v in self.fixed.items()}
        kinds.update({i: 'fp' if slot.fp else slot.kind for i, slot in self.slots.items()})
        self.shape = tuple(kinds[i] for i in range(len(kinds)))

    def encode(self, arg, pc):
        value = self.formats.get(arg.fmt)
        if value is None or not self.required <= arg.flags <= self.allowed:
            raise ValueError('unsupported operand format or flags')
        for name, xor, lo in self.flags:
            value |= ((name in arg.flags) ^ xor) << lo
        for i, literal in self.fixed.items():
            if arg.slots[i] != literal:
                raise ValueError('invalid fixed operand')
        for i, slot in self.slots.items():
            value |= slot.encode(arg.slots[i][1], pc)
        return value


class Form:
    def __init__(self, layout):
        self.mask = int(layout['opcode_mask'], 16) | int(layout['selector_mask'], 16)
        self.value = int(layout['opcode_value'], 16) | int(layout['selector_value'], 16)
        self.bits = Hidden(layout)
        self.hidden = self.bits.static
        if self.hidden & self.mask or self.value & ~self.mask:
            raise ValueError('inconsistent form masks')
        fields = defaultdict(list)
        for f in layout['fields']:
            fields[f['operand']].append(f)
        guard, = fields[-1]
        self.guard = guard['register']
        self.args = []
        self.shared = []
        used = self.mask | self.hidden | (0x1ffff << 105) | (15 << 12)
        for i, spec in enumerate(layout['operands']):
            self.args.append(Argument(spec, fields[i]))
            mask = int(spec.get('format_mask', '0'), 16)
            for f in fields[i]:
                mask |= ((1 << f['width']) - 1) << f['lo_bit']
            self.shared.append(mask & used)
            used |= mask
        if used != (1 << 128) - 1:
            raise ValueError('unaccounted bits')
        self.key = layout['mnemonic'], tuple(a.shape for a in self.args)

    def encode(self, insn, args, pc):
        if insn.guard and insn.guard != self.guard:
            raise ValueError('wrong guard register class')
        word = self.value | insn.control | (insn.predicate << 12)
        for field, arg, shared in zip(self.args, args, self.shared):
            value = field.encode(arg, pc)
            # BAR can spell one physical register field twice.
            if shared and (value ^ word) & shared:
                raise ValueError('conflicting shared field')
            word |= value
        mask, default = self.bits.resolve(word)
        hidden = default if insn.hidden is None else insn.hidden
        if hidden & ~mask:
            raise ValueError('hidden annotation sets visible bits')
        word = (word & ~mask) | hidden
        if self.bits.nan and self.bits.resolve(word)[0] != mask:
            raise ValueError('hidden payload changes the floating-point class')
        if word & self.mask != self.value:
            raise ValueError('selector conflict')
        return word


class Encoder:
    def __init__(self, table):
        self.decoder = Decoder(table)
        self.index = defaultdict(list)
        self.forms = [Form(layout) for layout in self.decoder.layouts]
        for form in self.forms:
            self.index[form.key].append(form)

    def encode(self, insn, pc=0):
        if isinstance(insn, str):
            insn = parse(insn)
        args = insn.operands
        if insn.mnemonic.partition('.')[0] == 'LDC' and len(args) == 2:
            # Unlike ULDC (separate unindexed opcode), LDC drops the RZ+
            # in a nonzero address. Restore that operand, not a word hint.
            a = args[1]
            if a.fmt == ('c[', 0, '][', 1, ']') and tuple(k for k, _ in a.slots) == ('bank', 'offset'):
                a = Operand(('c[', 0, '][', 1, 2, ']'),
                            (a.slots[0], ('R', 255), ('displacement', a.slots[1][1])), a.flags)
                args = (args[0], a)
        shape = tuple(tuple(k for k, _ in a.slots) for a in args)
        candidates = self.index.get((insn.mnemonic, shape), ())
        result = None
        reason = 'unknown mnemonic or operand classes'
        for form in candidates:
            try:
                value = form.encode(insn, args, pc)
            except ValueError as exc:
                reason = str(exc)
                continue
            # Reject inverse aliases or elided operands selecting another
            # form. This is a check of the candidate only, not a word source.
            match = self.decoder.match(value)
            resolved = self.forms[match[0]] if match is not None else None
            if (resolved is None or resolved.key != form.key or resolved.mask != form.mask
                    or resolved.value != form.value or resolved.hidden != form.hidden):
                reason = 'inconsistent alias or selector'
                continue
            if result is not None and result != value:
                raise ValueError(f'ambiguous encoding: {insn.mnemonic}')
            result = value
        if result is None:
            raise ValueError(f'{insn.mnemonic}: {reason}')
        return result

"""Decode 128-bit Hopper instructions using the packaged sm_90 table."""
import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path

TABLE = Path(__file__).parent / 'isa' / 'sm90.json'


def load(path=TABLE):
    with path.open(encoding='utf-8') as src:
        return json.load(src)


def floating(n, width):
    value, = struct.unpack('>' + {16: 'e', 32: 'f', 64: 'd'}[width], n.to_bytes(width // 8, 'big'))
    if value == 0 and n:
        return '-0.0 '
    if not math.isfinite(value):
        sign = '-' if n >> (width-1) else '+'
        if math.isinf(value):
            return sign + 'INF '
        return sign + ('QNAN ' if n >> {16: 9, 32: 22, 64: 51}[width] & 1 else 'SNAN ')
    if abs(value) >= 1e9:
        return format(value, '.20e')
    return format(value, '.20g')


def render(kind, value):
    if kind in ('R', 'UR', 'P', 'UP', 'B', 'SB', 'gsb'):
        if kind in ('R', 'UR') and value == (255 if kind == 'R' else 63):
            return kind + 'Z'
        if kind in ('P', 'UP') and value == 7:
            return kind + 'T'
        return kind + str(value)
    if kind in ('f16', 'f32', 'f64'):
        return floating(value, int(kind[1:]))
    if kind == 'fp':
        return value
    if kind == 'displacement':
        return '+' + hex(value) if value else ''
    return hex(value)


def operand(spec, w, fields, pc=0):
    if spec.get('incomplete'):
        return None
    flags = set(spec['flags'])
    slots = {int(k): v for k, v in spec.get('literals', {}).items()}
    for f in fields:
        n = (w >> f['lo_bit']) & ((1 << f['width']) - 1)
        kind = f['kind']
        if 'slot' not in f:
            if n ^ f['xor']:
                flags.add(kind)
            continue
        n ^= f.get('xor', 0)
        if f['signed'] and not kind.startswith('f') and n >> (f['width'] - 1):
            n -= 1 << f['width']
        index = f['slot']
        n <<= f['value_bit']
        if index in slots:
            n |= slots[index][1]
        slots[index] = kind, n
    for f in fields:
        if f.get('relative'):
            i = f['slot']
            slots[i] = ('imm', slots[i][1] + pc + 16)
    fmt = spec['format']
    if 'formats' in spec:
        key = f"{w & int(spec['format_mask'], 16):032x}"
        if key not in spec['formats']:
            return None
        fmt = spec['formats'][key]
    chunks = [render(*slots[t]) if isinstance(t, int) else t for t in fmt]
    if fmt and fmt[0] == 0 and ('abs' in flags or 'reuse' in flags):
        if 'abs' in flags:
            chunks[0] = '|' + chunks[0] + '|'
        if 'reuse' in flags:
            chunks[0] += '.reuse'
    arg = ''.join(chunks)
    if arg.startswith('c['):
        # LDC elides the zero register in its constant-memory index.
        arg = re.sub(r'\[U?RZ\+(.*?)\]$', r'[\1]', arg)
    return ''.join(s for a, s in [('not', '!'), ('invert', '~'), ('neg', '-')]
                   if a in flags) + arg


def control_prefix(w):
    wait = ''.join(str(i) if w >> (116 + i) & 1 else '-' for i in range(6))
    read, write = (w >> b & 7 for b in (113, 110))
    if read == 6 or write == 6:
        raise ValueError('unrepresentable barrier 6')
    y = 'Y' if w >> 109 & 1 else '-'
    return f"[B{wait}:R{'-' if read == 7 else read}:W{'-' if write == 7 else write}:{y}:S{w >> 105 & 15:02d}]"


def imad_alias(w):
    # Base IMAD (not HI, WIDE or X). 2**16 and
    # 2**31 do not take the SHL alias. RZ,RZ does not alias in UR mode.
    mode = w & 4095
    if mode in (0x224, 0x424) and w >> 24 & 255 == 255:
        if w >> (32 if mode == 0x224 else 64) & 255 == 255:
            return '.MOV'
    if mode == 0x824:
        imm = w >> 32 & 0xffffffff
        if imm == 1:
            return '.MOV' if w >> 64 & 255 == 255 else '.IADD'
        if (w >> 64 & 255 == 255 and 1 < imm < 1 << 31 and
                imm != 65536 and not imm & (imm - 1)):
            return '.SHL'
    return ''


class Hidden:
    """Reserved bits plus only those IEEE payload bits erased by ±[QS]NAN.

    One mode per layout across *all* words, not a lookup per literal.
    Finite numbers and infinities never expose any writable mantissa bits.
    """
    def __init__(self, layout):
        self.static = int(layout['hidden_mask'], 16)
        self.default = int(layout.get('hidden_default', '0'), 16)
        self.nan = []
        for f in layout['fields']:
            if f['kind'] not in ('f16', 'f32', 'f64'):
                continue
            width = int(f['kind'][1:])
            if f['width'] + f['value_bit'] != width:
                raise ValueError('unsupported split IEEE field')
            fraction = {16: 10, 32: 23, 64: 52}[width] - f['value_bit']
            lo = f['lo_bit']
            exponent = ((1 << (f['width'] - 1)) - (1 << fraction)) << lo
            quiet = 1 << (lo + fraction - 1)
            payload = quiet - (1 << lo)
            self.nan.append((exponent, quiet, payload))
        self.payload = sum(p for _, _, p in self.nan)
        if self.default & ~(self.static | self.payload):
            raise ValueError('invalid hidden default')

    def resolve(self, w):
        mask = self.static
        default = self.default
        for exponent, quiet, payload in self.nan:
            if w & exponent == exponent and w & (quiet | payload):
                mask |= payload
                # An all-zero fraction would change SNAN to infinity.
                if not w & quiet and not default & payload:
                    default |= quiet >> 1
        return mask, default & mask


class Decoder:
    def __init__(self, table):
        self.index = defaultdict(list)
        self.hidden = []
        self.layouts = []
        for form in table['forms']:
            for layout in [form, *form.get('alternates', [])]:
                mask = int(layout['opcode_mask'], 16) | int(layout['selector_mask'], 16)
                value = int(layout['opcode_value'], 16) | int(layout['selector_value'], 16)
                if mask & 4095 != 4095:
                    raise ValueError(f'unindexed form {form["key"]}')
                by_arg = defaultdict(list)
                for field in layout['fields']:
                    by_arg[field['operand']].append(field)
                index = len(self.layouts)
                self.layouts.append(layout)
                self.hidden.append(Hidden(layout))
                self.index[value & 4095].append((mask, value, form['total'], index, by_arg))
        for choices in self.index.values():
            choices.sort(key=lambda t: (-bin(t[0]).count('1'), -t[2]))

    def match(self, w):
        if not 0 <= w < (1 << 128):
            raise ValueError('not a 128-bit instruction')
        for mask, value, _, index, fields in self.index.get(w & 4095, ()):
            if w & mask != value:
                continue
            layout = self.layouts[index]
            name = layout['mnemonic']
            # Mnemonics include the complete modifier spelling. The selector
            # fixes their encoded values; single-flip transitions are not
            # independent suffixes. Aliases depend on actual source values.
            if name.startswith('IMAD') and w & 0x1ff == 0x24 and '.X' not in name:
                alias = imad_alias(w)
                if name != 'IMAD' + alias + ('' if w >> 73 & 1 else '.U32'):
                    continue
            if any('formats' in spec and f"{w & int(spec['format_mask'], 16):032x}" not in spec['formats']
                   for spec in layout['operands']):
                continue
            return index, fields
        return None

    def decode(self, w, pc=0, *, full=False):
        match = self.match(w)
        if match is not None:
            index, fields = match
            layout = self.layouts[index]
            name = layout['mnemonic']
            args = [operand(spec, w, fields[i], pc) for i, spec in enumerate(layout['operands'])]
            if name == 'BPT.TRAP' and args == ['0x0']:
                args = []
            guard = ''
            if fields[-1]:
                f, = fields[-1]
                raw = (w >> f['lo_bit']) & 15
                if raw != 7:
                    guard = '@' + ('!' if raw & 8 else '') + render(f['register'], raw & 7) + ' '
            end = ';' if (w >> 105) & 0x1fffff == 0x7e0 else ' ;'
            body = guard + name + (' ' + ', '.join(args) if args else '')
            if not full:
                return body + end
            text = control_prefix(w) + ' ' + body + ' ;'
            mask, default = self.hidden[index].resolve(w)
            hidden = w & mask
            if hidden != default:
                text += f' /* hidden=0x{hidden:032x} */'
            return text
        return None

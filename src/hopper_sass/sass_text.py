"""Frozen sm_90 text syntax. Parsed records contain no word or form identity."""
import re
from functools import lru_cache
from typing import NamedTuple, Optional

from .forms import FLOAT, split

PREFIX = re.compile(r'\[B([0-][1-][2-][3-][4-][5-]):R([0-5-]):W([0-5-]):([Y-]):S(0\d|1[0-5])\] ')
HIDDEN = re.compile(r'\s*/\* hidden=0x([0-9a-fA-F]{32}) \*/$')
GUARD = re.compile(r'@(!?)(UP|P)([0-6T])')
NAME = re.compile(r'[A-Z][A-Z0-9_]*(?:\.\w+)*')
TOKEN = re.compile(r'(?<!\.)\b(UR|UP|R|P|SB|B|gsb)(\d+|Z|T)\b|\+?-?0x[\da-fA-F]+')
LAST_REG = re.compile(r'\[[^\]]*\bU?R(?:Z|\d+)(?:\.\w+)*\]$')
REGISTER = re.compile(r'(U?R(?:Z|\d+))')
ZERO = {'R': 255, 'UR': 63, 'P': 7, 'UP': 7}


class Operand(NamedTuple):
    fmt: tuple
    slots: tuple
    flags: frozenset


class Instruction(NamedTuple):
    control: int
    guard: str
    predicate: int
    mnemonic: str
    operands: tuple
    hidden: Optional[int]


def register(kind, token):
    if token in ('Z', 'T'):
        if kind not in ZERO or token != ('Z' if kind.endswith('R') else 'T'):
            raise ValueError('invalid register')
        return ZERO[kind]
    n = int(token)
    if n >= ZERO.get(kind, 1 << 32) or str(n) != token:
        raise ValueError(f'invalid register {kind}{token}')
    return n


@lru_cache(maxsize=65536)
def operand(text):
    if not text:
        raise ValueError('empty operand')
    if FLOAT.fullmatch(text):
        return Operand((0,), (('fp', text),), frozenset())
    flags = set()
    for ch, flag in [('!', 'not'), ('~', 'invert'), ('-', 'neg')]:
        if text.startswith(ch) and not text.startswith('-0x'):
            flags.add(flag)
            text = text[1:]
    if text.startswith('|'):
        m = REGISTER.match(text, 1)
        if not m or not text.startswith('|', m.end()):
            raise ValueError('invalid absolute value')
        flags.add('abs')
        text = m[0] + text[m.end()+1:]
    if '.reuse' in text:
        m = REGISTER.match(text)
        if not m or not text.startswith('.reuse', m.end()):
            raise ValueError('invalid reuse')
        flags.add('reuse')
        text = m[0] + text[m.end()+6:]
    if not text.startswith('gdesc[') and LAST_REG.search(text):
        text = text[:-1] + '+0x0]'
    slots, fmt, pos = [], [], 0
    for m in TOKEN.finditer(text):
        if pos < m.start():
            fmt.append(text[pos:m.start()])
        fmt.append(len(slots))
        if m[1]:
            slots.append((m[1], register(m[1], m[2])))
        else:
            kind = 'imm'
            if '[' in text:
                if not slots and text.startswith('c['):
                    kind = 'bank'
                else:
                    kind = 'displacement' if m[0].startswith('+') else 'offset'
            elif m[0].startswith('+'):
                raise ValueError('unexpected plus sign')
            slots.append((kind, int(m[0].lstrip('+'), 16)))
        pos = m.end()
    if pos < len(text):
        fmt.append(text[pos:])
    return Operand(tuple(fmt), tuple(slots), frozenset(flags))


def parse(line):
    body = line.strip()
    hidden = None
    if m := HIDDEN.search(body):
        hidden = int(m[1], 16)
        body = body[:m.start()]
    control = 0x7e0 << 105  # no waits, barriers unset; raw stall/yield zero
    if m := PREFIX.match(body):
        wait = sum((c != '-') << i for i, c in enumerate(m[1]))
        control = ((wait << 116) | (int(m[2].replace('-', '7')) << 113) |
                   (int(m[3].replace('-', '7')) << 110) | ((m[4] == 'Y') << 109) |
                   (int(m[5]) << 105))
        body = body[m.end():]
    if not body.endswith(';') or not body[:-1].strip():
        raise ValueError('expected instruction ending in ;')
    guard, name, args = split(body)
    if not NAME.fullmatch(name):
        raise ValueError('invalid mnemonic')
    kind, raw = '', 7
    if guard:
        m = GUARD.fullmatch(guard)
        if not m:
            raise ValueError('invalid predicate')
        kind = m[2]
        raw = register(kind, m[3]) | (int(bool(m[1])) << 3)
    if name == 'BPT.TRAP' and not args:
        args = ('0x0',)
    return Instruction(control, kind, raw, name, tuple(map(operand, args)), hidden)

"""Floating-point literals and instruction splitting for SASS text."""
import re

FLOAT = re.compile(r'[+-]?(?:[\d.]+(?:[eE][+-]?\d+)?|INF|[qs]?NaN)\Z', re.I)


def split(text):
    """Return guard (including @), full mnemonic and operand tuple."""
    body = text.strip().removesuffix(';').rstrip()
    guard = ''
    if body.startswith('@'):
        guard, body = body.split(None, 1)
    parts = body.split(None, 1)
    if len(parts) == 1:
        return guard, parts[0], ()
    s = parts[1]
    if not ('{' in s or '(' in s or re.search(r'\[[^\]]*,', s)):
        return guard, parts[0], tuple(x.strip() for x in s.split(','))
    args = []
    start = depth = 0
    for i, c in enumerate(s):
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        elif c == ',' and not depth:
            args.append(s[start:i].strip())
            start = i + 1
    args.append(s[start:].strip())
    return guard, parts[0], tuple(args)

"""Find and check a bit layout for packed E2M1 weights that expands to BF16 cheaply.

A 32-bit word holds eight 4-bit values, four in each 16-bit half. Each output register needs one value
per half with the sign at bit 15 and e1, e0, m at bits 8, 7, 6. The remaining factor of 2^126 can be
merged into a power-of-two block scale. Runs on the CPU with the standard library only.
"""
from itertools import combinations, combinations_with_replacement, product
import random

WANT = (15, 8, 7, 6)            # sign, e1, e0, m within a 16-bit half
KEEP = 0x81C081C0
LAYOUT = {3: (0, 0, 0, 0), 2: (4, 4, 4, 4), 1: (10, 10, 10, 10), 0: (6, 6, 6, 14)}


def search():
    """Cheapest layouts: three values need at most a rotate and a mask, the last a rotate, a merge and a mask."""
    taken = lambda r: {(d + r) % 16 for d in WANT}
    best = []
    for rot in combinations(range(16), 3):
        used = set().union(*map(taken, rot))
        if len(used) != 12:
            continue
        left = set(range(16)) - used
        for pair in combinations_with_replacement(range(16), 2):
            for last in product(pair, repeat=4):
                if {(d + r) % 16 for d, r in zip(WANT, last)} == left:
                    cost = sum(r > 0 for r in rot) + 3 + sum(r > 0 for r in set(last)) + (2 if len(set(last)) > 1 else 1)
                    best.append((cost, rot, last))
    return min(best)


def rotr(q, n):
    return (q >> n | q << 32 - n) & 0xFFFFFFFF


def expand_stock(q):
    """Register i holds nibble i of each half: two masks, a shift and a merge after a shift per register."""
    out = {}
    for i in range(4):
        t = q << 4 * (3 - i) & 0xFFFFFFFF
        out[i] = t & 0x80008000 | (t & 0x70007000) >> 6
    return out


def rearrange(q):
    out = 0
    for i, rotations in LAYOUT.items():
        for want, have, r in zip(WANT, (15, 14, 13, 12), rotations):
            for half in (0, 16):
                bit = q >> (have + half - 4 * (3 - i)) & 1
                out |= bit << (want + half + r) % 32
    return out


def expand_new(q):
    merged = rotr(q, 6) & ~0x00400040 | rotr(q, 14) & 0x00400040      # one LOP3
    return {3: q & KEEP, 2: rotr(q, 4) & KEEP, 1: rotr(q, 10) & KEEP, 0: merged & KEEP}


if __name__ == '__main__':
    print('cheapest layout (operations, rotations, last register):', search())
    words = [sum((v if k == i else 0) << 4 * k for k in range(8)) for i in range(8) for v in range(16)]
    words += [random.getrandbits(32) for _ in range(20000)]
    assert all(expand_new(rearrange(q)) == expand_stock(q) for q in words)
    assert len({rearrange(1 << i) for i in range(32)}) == 32          # a permutation of bits loses nothing
    print(f'{len(words)} words expand identically')

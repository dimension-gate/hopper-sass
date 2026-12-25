"""Disassemble a Hopper cubin to frozen SASS text."""
import re
import struct
from functools import lru_cache

from .table_decode import Decoder, control_prefix

NUMBER = re.compile(r'-?0x[0-9a-f]+')
CONTROL_FLOW = {'BRA', 'BRX', 'BRXU', 'JMX', 'JMXU', 'CALL', 'RET', 'EXIT', 'BPT', 'BREAK'}


def params(attrs):
    result = {}
    for a in attrs:
        if a.code == 0x17:
            _, ordinal, offset, flags = struct.unpack('<IHHI', a.value)
            if ordinal in result:
                raise ValueError('duplicate parameter ordinal')
            result[ordinal] = (offset, flags >> 18)
    return result


def indirect(attrs):
    result = {}
    for a in attrs:
        if a.code != 0x34:
            continue
        data = a.value
        while data:
            pc, _, count = struct.unpack_from('<III', data)
            if 12 + count * 4 > len(data) or pc in result:
                raise ValueError('malformed INDIRECT_BRANCH_TARGETS')
            result[pc] = struct.unpack_from(f'<{count}I', data, 12)
            data = data[12+4*count:]
    return result


def reloc_prefix(rel):
    # A numeric placeholder is *part of the operand*, not an implicit read
    # from .text; retain even nonzero placeholders. Bind by symbol index too.
    return f'`({rel.symbol.name}#{rel.symbol.index}:{rel.type}:{rel.addend}='


def is_entry(symbol):
    return bool(symbol.other & 0x10)


def constants(elf, text):
    # Per-entry jump tables and module-level user constants. In -T mode
    # these declarations must agree with the template, never overwrite it.
    bank2 = elf.related(text, '.nv.constant2')
    if bank2 and bank2.size:
        yield '.constant2 ' + elf.body(bank2).hex()
    if text.index == elf.texts[0].index:
        for s in elf.sections:
            if s.name == '.nv.constant3' and s.size:
                yield '.constant3 ' + elf.body(s).hex()
                for sym in elf.symbols:
                    if sym.info == 1 and sym.shndx == s.index and sym.name:
                        yield f'.object3 {sym.name} {sym.value} {sym.size}'


class Disassembler:
    def __init__(self, table, partial=False):
        # Analysis only: name an instruction whose exact form is not in the table, without operands.
        # Such text cannot be assembled, so round trips must keep partial=False.
        self.partial = partial
        self.families = [(int(f['opcode_mask'], 16), int(f['opcode_value'], 16), f['mnemonic'].partition('.')[0])
                         for f in table['forms']] if partial else []
        self.decoder = decoder = Decoder(table)
        # Cache only context-free renderings. The low opcode indexes every
        # layout that could use the PC, including register + label forms.
        self.relative = {key for key, variants in decoder.index.items()
                         if any(f.get('relative') for _, _, _, i, _ in variants
                                for f in decoder.layouts[i]['fields'])}
        self.plain = lru_cache(131072)(lambda w: decoder.decode(w, full=True))

    def family(self, word):
        names = {name for mask, value, name in self.families if word & mask == value}
        if len(names) != 1 or names & CONTROL_FLOW:
            return None
        return f'{control_prefix(word)} {names.pop()}.??? ;'

    def block(self, elf, text):
        sym = elf.primary(text)
        kind = 'entry' if is_entry(sym) else 'func'
        attrs = elf.info(text)
        shared = elf.related(text, '.nv.shared')
        yield f'.{kind} {sym.name}'
        yield f'    .regcount {elf.regcounts[sym.index][0]}'
        for i, (pos, size) in sorted(params(attrs).items()):
            yield f'    .param b8[{size}] arg{i} offset={pos:#x} size={size}'
        yield f'    .shared {shared.size if shared else 0}'
        yield f'    .textflags {text.flags:#x}'
        for declaration in constants(elf, text):
            yield '    ' + declaration
        for a in attrs:
            yield f'    .attr {a.name} {a.raw.hex()}'
        # A linked .text can contain additional local function symbols. These
        # are labels in the same PC domain, not separate executable sections.
        labels = {s.value: s.name for s in elf.functions[text.index] if s.name}
        labels[0] = sym.name
        jumps = indirect(attrs)
        relocs = {r.offset: r for r in elf.relocations[text.index]}
        if len(relocs) != len(elf.relocations[text.index]):
            raise ValueError('multiple relocations at one PC')

        def label(dest):
            if not 0 <= dest <= text.size or dest % 16:
                raise ValueError(f'not a local instruction boundary: {dest:#x}')
            return labels.setdefault(dest, f'.L_{dest:x}')

        lines = []
        for pc in range(0, text.size, 16):
            start = text.offset + pc
            word = int.from_bytes(elf.data[start:start+16], 'little')
            relative = word & 4095 in self.relative
            line = self.decoder.decode(word, pc, full=True) if relative else self.plain(word)
            if not line and self.partial and pc not in relocs and pc not in jumps:
                line = self.family(word)
                if line:
                    lines.append(line)
                    continue
            if not line:
                raise ValueError(f'{sym.name}+{pc:#x}: unknown word {word:032x}')
            if pc in relocs:
                rel = relocs.pop(pc)
                m = NUMBER.search(line, 0, line.index(';'))
                if not m or rel.type not in (56, 57, 75):
                    raise ValueError(f'{sym.name}+{pc:#x}: unsupported relocation {rel.type} {line}')
                line = line[:m.start()] + reloc_prefix(rel) + m[0] + ')' + line[m.end():]
            elif relative:
                index, _ = self.decoder.match(word)
                if any(f.get('relative') for f in self.decoder.layouts[index]['fields']):
                    m = NUMBER.search(line, 0, line.index(';'))
                    line = line[:m.start()] + '`(' + label(int(m[0], 16)) + ')' + line[m.end():]
            if pc in jumps:
                targets = ','.join(label(dest) for dest in jumps.pop(pc))
                line += f' /* BRANCH_TARGETS={targets} */'
            lines.append(line)
        if jumps or relocs or any(p % 16 or not 0 <= p <= text.size for p in labels):
            raise ValueError(f'{sym.name}: unmapped PC')
        for i, line in enumerate(lines):
            if i * 16 in labels:
                yield labels[i * 16] + ':'
            yield '    ' + line
        if text.size in labels:
            yield labels[text.size] + ':'
        yield '.endentry' if kind == 'entry' else '.endfunc'

    def frozen(self, elf):
        yield '.arch ' + elf.arch
        for text in elf.texts:
            yield from self.block(elf, text)

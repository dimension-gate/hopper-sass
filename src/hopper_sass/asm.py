"""Assemble SASS into a standalone cubin or rebuild a template."""
import re
import struct
from dataclasses import dataclass, field
from functools import lru_cache

from .cubin import Writer, attributes
from .disasm import constants, indirect, is_entry, params, reloc_prefix
from .encoder import Encoder

PARAM = re.compile(r'b8\[(\d+)\] (\S+) offset=(0x[\da-f]+|\d+) size=(\d+)')
EXPR = re.compile(r'`\(([^()]+)\)')
TARGETS = re.compile(r' /\* BRANCH_TARGETS=(.*?) \*/$')


@dataclass
class Block:
    name: str
    entry: bool
    regcount: int = None
    shared: int = 0
    textflags: int = 6
    params: list = field(default_factory=list)
    attrs: list = field(default_factory=list)
    constants: list = field(default_factory=list)
    labels: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)

    def directive(self, key, value):
        if key == '.param':
            m = PARAM.fullmatch(value)
            if not m or int(m[1]) != int(m[4]):
                raise ValueError('expected .param b8[N] name offset=... size=N')
            self.params.append((int(m[3], 0), int(m[4])))
        elif key in ('.constant2', '.constant3', '.object3'):
            self.constants.append(key + ' ' + value)
        elif key == '.attr':
            name, data = value.split()
            a, = attributes(bytes.fromhex(data))
            if name != a.name and name not in (hex(a.code), str(a.code)):
                raise ValueError(f'attribute name disagrees with header: {name} vs {a.name}')
            self.attrs.append(a)
        elif key in ('.regcount', '.shared', '.textflags'):
            setattr(self, key[1:], int(value, 0))
        else:
            raise ValueError(f'unknown directive {key}')


def blocks(lines):
    block = None
    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if block is not None and line.startswith('['):
            block.lines.append(line)
            continue
        if block is not None and line.endswith(':'):
            label = line[:-1]
            if not label or label in block.labels:
                raise ValueError(f'line {lineno}: empty or duplicate label {label}')
            block.labels[label] = 16 * len(block.lines)
            continue
        key, _, value = line.partition(' ')
        if block is None and key in ('.entry', '.func') and value:
            block = Block(value, key == '.entry')
            seen = set()
        elif block is None:
            raise ValueError(f'line {lineno}: expected .entry or .func')
        elif line == ('.endentry' if block.entry else '.endfunc'):
            if not block.lines or block.regcount is None or not 0 <= block.regcount <= 255:
                raise ValueError(f'{block.name}: missing code or invalid regcount')
            yield block
            block = None
        elif key.startswith('.'):
            if key in seen and key not in ('.param', '.attr', '.object3'):
                raise ValueError(f'line {lineno}: duplicate {key}')
            seen.add(key)
            block.directive(key, value)
        else:
            block.lines.append(line)
    if block is not None:
        raise ValueError(f'unterminated block {block.name}')


def source(lines):
    it = iter(lines)
    for line in it:
        line = line.strip()
        if line and not line.startswith('#'):
            if line in ('.arch sm_90', '.arch sm_90a'):
                return line[6:], blocks(it)
            from itertools import chain
            return 'sm_90', blocks(chain([line], it))
    raise ValueError('empty input')


def resolve(block, line, pc, relocs, jumps):
    if m := TARGETS.search(line):
        targets = tuple(block.labels[name] for name in m[1].split(','))
        if targets != jumps.pop(pc, None):
            raise ValueError('BRANCH_TARGETS disagree with EIATTR')
        line = line[:m.start()]
    if '`' not in line:
        return line
    m = EXPR.search(line)
    if not m:
        raise ValueError('invalid symbolic expression')
    if pc in relocs:
        prefix = reloc_prefix(relocs.pop(pc))
        if not m[0].startswith(prefix):
            raise ValueError('relocation does not match template')
        value = m[0][len(prefix):-1]
        if not re.fullmatch(r'-?0x[0-9a-f]+', value):
            raise ValueError('invalid relocation placeholder')
    else:
        if m[1] not in block.labels:
            raise ValueError(f'unknown label or unsupported external relocation: {m[1]}')
        value = hex(block.labels[m[1]])
    return line[:m.start()] + value + line[m.end():]


class Assembler:
    def __init__(self, table):
        self.encoder = Encoder(table)
        # Cache by text only for lines independent of the PC.
        self.plain = lru_cache(131072)(self.encoder.encode)
        relative = {f['mnemonic'] for f in self.encoder.decoder.layouts
                    if any(v.get('relative') for v in f['fields'])}
        self.relative = re.compile(r'^(?:\[\S+\] )?(?:@\S+ )?(?:' +
                                   '|'.join(map(re.escape, sorted(relative))) + r')\s')

    def code(self, block, relocations=()):
        relocs = {r.offset: r for r in relocations}
        jumps = indirect(block.attrs)
        result = bytearray()
        for line in block.lines:
            pc = len(result)
            try:
                if '`' in line or 'BRANCH_TARGETS' in line:
                    line = resolve(block, line, pc, relocs, jumps)
                if self.relative.match(line):
                    word = self.encoder.encode(line, pc)
                else:
                    word = self.plain(line)
                result.extend(word.to_bytes(16, 'little'))
            except (ValueError, KeyError) as exc:
                raise ValueError(f'{block.name}+{pc:#x} {line}: {exc}') from exc
        if jumps or relocs or len(relocations) != len({r.offset for r in relocations}):
            raise ValueError(f'{block.name}: missing jump or relocation expression')
        return result

    def rebuild(self, elf, lines):
        arch, units = source(lines)
        if arch != elf.arch:
            raise ValueError('architecture mismatch')
        result = bytearray(elf.data)
        for text in elf.texts:
            sym = elf.primary(text)
            block = next(units, None)
            if not block or block.name != sym.name or block.entry != is_entry(sym):
                raise ValueError(f'expected block {sym.name} in ELF section order')
            shared = elf.related(text, '.nv.shared')
            if block.shared != (shared.size if shared else 0) or block.textflags != text.flags:
                raise ValueError(f'{sym.name}: template section layout changed')
            if block.params != [v for _, v in sorted(params(block.attrs).items())]:
                raise ValueError(f'{sym.name}: .param disagrees with KPARAM_INFO')
            if block.constants != list(constants(elf, text)):
                raise ValueError(f'{sym.name}: template constants changed')
            originals = elf.info(text)
            if len(originals) != len(block.attrs):
                raise ValueError(f'{sym.name}: template attribute count changed')
            for old, new in zip(originals, block.attrs):
                if (old.code, old.fmt, len(old.raw)) != (new.code, new.fmt, len(new.raw)):
                    raise ValueError(f'{sym.name}: template attribute layout changed')
                result[old.offset:old.offset+len(old.raw)] = new.raw
            struct.pack_into('<I', result, elf.regcounts[sym.index][1], block.regcount)
            code = self.code(block, elf.relocations[text.index])
            if len(code) != text.size:
                raise ValueError(f'{sym.name}: text size {len(code)} != template {text.size}')
            result[text.offset:text.offset+text.size] = code
        if next(units, None) is not None:
            raise ValueError('extra block')
        return bytes(result)

    def standalone(self, lines):
        arch, units = source(lines)
        kernels = list(units)
        if not kernels or any(not k.entry for k in kernels):
            raise ValueError('standalone expects one or more .entry blocks; external linking requires -T')
        if len({k.name for k in kernels}) != len(kernels):
            raise ValueError('duplicate entry')
        w = Writer(arch)
        global_info = w.add('.nv.info', 0x70000000, align=4, link=w.symtab)
        infos = [w.add('.nv.info.' + k.name, 0x70000000, 0x40, 4, w.symtab) for k in kernels]
        graph = w.add('.nv.callgraph', 0x70000001, align=4, link=w.symtab, entsize=8)
        w.contents[graph] = b''.join(struct.pack('<Ii', 0, -i) for i in range(1, 5))
        extras = []
        for i, k in enumerate(kernels):
            for declaration in k.constants:
                key, value = declaration.split(' ', 1)
                if key == '.constant2':
                    bank = w.add('.nv.constant2.' + k.name, 1, 0x42, 4)
                elif key == '.constant3' and i == 0:
                    bank = w.add('.nv.constant3', 1, 2, 4)
                elif key == '.object3' and extras and w.sections[extras[-1][1]].name == '.nv.constant3':
                    name, offset, size = value.split()
                    if int(offset) < 0 or int(size) < 0 or int(offset)+int(size) > len(w.contents[extras[-1][1]]):
                        raise ValueError('object out of bounds')
                    extras[-1][2].append((name, int(offset), int(size)))
                    continue
                else:
                    raise ValueError('invalid constant declaration')
                w.contents[bank] = bytes.fromhex(value)
                extras.append((i, bank, []))
        texts = []
        for k, info in zip(kernels, infos):
            if k.textflags & 7 != 6 or not 0 <= k.shared <= 0xffffffff:
                raise ValueError('invalid .textflags or .shared')
            t = w.add('.text.' + k.name, 1, k.textflags, 128, w.symtab)
            w.contents[t] = self.code(k)
            w.sections[info] = w.sections[info]._replace(info=t)
            texts.append(t)
        shared = [w.add('.nv.shared.' + k.name, 8, 0x43, 16, info=t, size=k.shared) if k.shared else 0
                  for k, t in zip(kernels, texts)]
        reserved = w.add('.nv.shared.reserved.0', 8, 3)
        banks = [w.add('.nv.constant0.' + k.name, 1, 0x42, 4, info=t) for k, t in zip(kernels, texts)]
        locals_ = []
        for i, (t, smem) in enumerate(zip(texts, shared)):
            w.section_symbol(t)
            if smem:
                w.section_symbol(smem)
            if i == 0:
                w.symbol('.nv.reservedSmem.offset0', 0, 0x21, size=4)
                w.symbol('__nv_reservedSMEM_offset_0_alias', reserved, 0x20, 0xa0)
            for j, bank, objects in extras:
                if i != j:
                    continue
                if w.sections[bank].flags & 0x40:
                    w.sections[bank] = w.sections[bank]._replace(info=t)
                w.section_symbol(bank)
                for name, offset, size in objects:
                    w.symbol(name, bank, 1, size=size, value=offset)
            local = [(pos, name) for name, pos in kernels[i].labels.items()
                     if name != kernels[i].name and not name.startswith('.L_')]
            for j, (pos, name) in enumerate(local):
                end = local[j+1][0] if j+1 < len(local) else len(w.contents[t])
                locals_.append(w.symbol(name, t, 2, size=end-pos, value=pos))
        w.section_symbol(global_info)
        w.section_symbol(graph)
        functions = [w.symbol(k.name, t, 0x12, 0x10, len(w.contents[t])) for k, t in zip(kernels, texts)]
        records = []
        for k, t, info, bank, fn in zip(kernels, texts, infos, banks, functions):
            w.sections[t] = w.sections[t]._replace(info=fn)
            size, attrs = kernel_info(k, w.section_symbol(bank))
            w.contents[bank] = bytes(0x210 + size)
            w.contents[info] = attrs
            records.append(sval(0x2f, fn, k.regcount) + sval(0x11, fn, 0))
        # 12.8 emits MIN_STACK_SIZE. Include the separately verified MAX
        # for hand-written leaf entries; don't infer a new bound on imports.
        records.extend(sval(0x11, fn, 0) for fn in locals_)
        stack = [sval(0x12, fn, 0) for fn in functions]
        stack.extend(sval(0x23, fn, 0) for fn, k in zip(functions, kernels) if not k.attrs)
        w.contents[global_info] = b''.join([*reversed(records), *stack])
        return w.finish(functions[0])


def sval(code, *values):
    return struct.pack('<BBH' + 'I'*len(values), 4, code, 4*len(values), *values)


def hval(code, value):
    return struct.pack('<BBH', 3, code, value)


def kernel_info(k, bank_symbol):
    end = 0
    for offset, size in k.params:
        if offset < end or not 0 < size < 16384 or offset + size > 0xffff:
            raise ValueError('invalid or overlapping parameters')
        end = offset + size
    if k.attrs:
        # Frozen mode retains every TLV, including ordering and duplicates.
        # Rebind PARAM_CBANK to the actual new symbol, never to a stale index.
        if dict(enumerate(k.params)) != params(k.attrs):
            raise ValueError('.param disagrees with KPARAM_INFO')
        raw = []
        total = end
        for a in k.attrs:
            if a.code == 0x19:
                total, = struct.unpack('<H', a.value)
            if a.code == 0x0a:
                _, base, length = struct.unpack('<IHH', a.value)
                if base != 0x210 or length < end:
                    raise ValueError('invalid PARAM_CBANK')
                raw.append(sval(0x0a, bank_symbol, length << 16 | base))
            elif a.code == 0x0f:
                raise ValueError('EXTERNS require template symbol table')
            else:
                raw.append(a.raw)
        if total < end:
            raise ValueError('CBANK_PARAM_SIZE too small')
        return total, b''.join(raw)
    raw = [sval(0x37, 128)]
    for i in reversed(range(len(k.params))):
        offset, size = k.params[i]
        raw.append(sval(0x17, 0, offset << 16 | i, size << 18 | 0x1f000))
    raw.extend((hval(0x50, 0), hval(0x1b, 255)))
    exits = [16*i for i, line in enumerate(k.lines) if re.search(r'\bEXIT\s*;', line)]
    if not exits:
        raise ValueError('no EXIT in entry')
    raw.append(sval(0x1c, *exits))
    if k.params:
        raw.extend((hval(0x19, end), sval(0x0a, bank_symbol, end << 16 | 0x210)))
    raw.append(sval(0x36, 8))
    return end, b''.join(raw)

"""Little-endian Hopper ELF64 records. Indices, not names, identify sections."""
import struct
from collections import defaultdict, namedtuple
from typing import NamedTuple, Optional

EHDR = struct.Struct('<16sHHIQQQIHHHHHH')
SHDR = struct.Struct('<IIQQQQIIQQ')
PHDR = struct.Struct('<IIQQQQQQ')
SYM = struct.Struct('<IBBHQQ')
REL = struct.Struct('<QQ')
RELA = struct.Struct('<QQq')
Header = namedtuple('Header', 'ident type machine version entry phoff shoff flags ehsize phentsize '
                              'phnum shentsize shnum shstrndx')
Segment = namedtuple('Segment', 'type flags offset vaddr paddr filesz memsz align')
Section = namedtuple('Section', 'index name type flags addr offset size link info align entsize')
Symbol = namedtuple('Symbol', 'index name info other shndx value size')


class Relocation(NamedTuple):
    section: int
    target: int
    offset: int
    type: int
    symbol: Symbol
    addend: Optional[int]


# Numbers checked against cuobjdump -elf. Unknowns stay numeric, including
# attributes printed as "unknown Attribute" by the installed toolkit.
ATTR = {
    0x05: 'MAX_THREADS', 0x0a: 'PARAM_CBANK', 0x0f: 'EXTERNS',
    0x11: 'FRAME_SIZE', 0x12: 'MIN_STACK_SIZE', 0x17: 'KPARAM_INFO',
    0x19: 'CBANK_PARAM_SIZE', 0x1b: 'MAXREG_COUNT', 0x1c: 'EXIT_INSTR_OFFSETS',
    0x1e: 'CRS_STACK_SIZE', 0x23: 'MAX_STACK_SIZE', 0x28: 'COOP_GROUP_INSTR_OFFSETS',
    0x29: 'COOP_GROUP_MASK_REGIDS', 0x2b: 'WMMA_USED',
    0x2e: 'ATOM16_EMUL_INSTR_REG_MAP', 0x2f: 'REGCOUNT',
    0x31: 'INT_WARP_WIDE_INSTR_OFFSETS', 0x34: 'INDIRECT_BRANCH_TARGETS',
    0x36: 'SW_WAR', 0x37: 'CUDA_API_VERSION', 0x38: 'NUM_MBARRIERS',
    0x39: 'MBARRIER_INSTR_OFFSETS', 0x3f: 'MAX_CLUSTER_RANK',
    0x41: 'RESERVED_SMEM_USED', 0x44: 'UNUSED_LOAD_BYTE_OFFSET',
    0x46: 'SYSCALL_OFFSETS', 0x4c: 'NUM_BARRIERS', 0x50: 'SPARSE_MMA_MASK',
    0x54: 'REG_RECONFIG',
    0x55: 'ANNOTATIONS',
}
FMT = {1: 'NVAL', 2: 'BVAL', 3: 'HVAL', 4: 'SVAL'}


class Attribute(NamedTuple):
    offset: int
    fmt: int
    code: int
    raw: bytes

    @property
    def name(self):
        return ATTR.get(self.code, hex(self.code))

    @property
    def value(self):
        return self.raw[4:] if self.fmt == 4 else self.raw[2:1+self.fmt]


def attributes(data, start=0):
    pos = 0
    while pos < len(data):
        if pos + 4 > len(data):
            raise ValueError('truncated EIATTR header')
        fmt, code, n = struct.unpack_from('<BBH', data, pos)
        # Only SVAL has a length. NVAL/BVAL/HVAL use the inline halfword.
        end = pos + 4 + (n if fmt == 4 else 0)
        if fmt not in FMT or end > len(data):
            raise ValueError(f'invalid EIATTR at {start+pos:#x}')
        yield Attribute(start + pos, fmt, code, data[pos:end])
        pos = end


def string(table, pos):
    return table[pos:table.index(b'\0', pos)].decode('utf-8')


class Cubin:
    def __init__(self, data):
        self.data = data
        if len(data) < EHDR.size:
            raise ValueError('truncated ELF header')
        self.header = h = Header(*EHDR.unpack_from(data))
        self.osabi, self.abi = h.ident[7:9]
        if (h.ident[:7] != b'\x7fELF\x02\x01\x01' or h.machine != 190 or
                h.ehsize != EHDR.size or self.osabi not in (0x33, 0x41)):
            raise ValueError('not a CUDA ELF64 file')
        if self.osabi == 0x33:
            self.sm, self.accelerated = h.flags & 255, bool(h.flags & 0x800)
        else:
            # Std ELF uses bits 8..15 for SM. Only plain SM90 was observed.
            if h.flags != 0x06005a04:
                raise ValueError(f'unrecognized CUDA Std ELF flags {h.flags:#x}')
            self.sm, self.accelerated = (h.flags >> 8) & 255, False
        if self.sm != 90:
            raise ValueError(f'unsupported SM {self.sm}')
        self.arch = 'sm_90a' if self.accelerated else 'sm_90'
        if (h.shentsize != SHDR.size or not 0 < h.shstrndx < h.shnum or
                h.shoff + h.shnum * SHDR.size > len(data) or
                (h.phnum and h.phentsize != PHDR.size) or h.phoff + h.phnum * PHDR.size > len(data)):
            raise ValueError('invalid ELF table dimensions')
        self.segments = [Segment(*PHDR.unpack_from(data, h.phoff+i*PHDR.size)) for i in range(h.phnum)]
        headers = [SHDR.unpack_from(data, h.shoff+i*SHDR.size) for i in range(h.shnum)]
        names = headers[h.shstrndx]
        if names[1] != 3:
            raise ValueError('invalid section string table')
        strings = data[names[4]:names[4]+names[5]]
        self.sections = [Section(i, string(strings, raw[0]), *raw[1:]) for i, raw in enumerate(headers)]
        self.strtabs = {}
        self.texts = []
        self.attached = defaultdict(dict)
        self.attrs = {}
        self.functions = defaultdict(list)
        self.relocations = defaultdict(list)
        self.regcounts = {}
        self.symbols = []
        for s in self.sections:
            if s.type != 8 and s.offset + s.size > len(data):
                raise ValueError(f'truncated section {s.name}')
            if s.type == 3:
                self.strtabs[s.index] = self.body(s)
            if s.type == 1 and s.flags & 4:
                if not s.name.startswith('.text.') or s.size % 16:
                    raise ValueError(f'unexpected executable section {s.name}')
                self.texts.append(s)
            if s.info and s.name.startswith('.nv.'):
                self.attached[s.info][s.name] = s
            if s.name == '.nv.info' or s.name.startswith('.nv.info.'):
                self.attrs[s.index] = list(attributes(self.body(s), s.offset))
                if s.name == '.nv.info':
                    for a in self.attrs[s.index]:
                        if a.code == 0x2f:
                            sym, count = struct.unpack('<II', a.value)
                            self.regcounts[sym] = count, a.offset + 8
        for s in self.sections:
            if s.type == 2:
                if self.symbols or s.entsize != SYM.size:
                    raise ValueError('unsupported symbol table')
                self.symtab = s.index
                strings = self.strtabs[s.link]
                for i, (pos, *fields) in enumerate(SYM.iter_unpack(self.body(s))):
                    symbol = Symbol(i, string(strings, pos), *fields)
                    self.symbols.append(symbol)
                    if symbol.info & 15 == 2 and 0 < symbol.shndx < h.shnum:
                        self.functions[symbol.shndx].append(symbol)
        for s in self.sections:
            if s.type in (4, 9):
                rec = RELA if s.type == 4 else REL
                # Some 12.0-era linked images still point at .nv.info (5)
                # after stripping, but use the sole .symtab (3) indices.
                stale = s.link < h.shnum and self.sections[s.link].name == '.nv.info'
                if ((s.link != self.symtab and not stale) or s.info >= h.shnum or
                        s.entsize != rec.size):
                    raise ValueError(f'invalid relocation header {s.name}')
                for off, info, *extra in rec.iter_unpack(self.body(s)):
                    sym = self.symbols[info >> 32]
                    rel = Relocation(s.index, s.info, off, info & 0xffffffff, sym, extra[0] if extra else None)
                    self.relocations[s.info].append(rel)

    def body(self, section):
        if section.type == 8:
            return b''
        return self.data[section.offset:section.offset + section.size]

    def related(self, text, prefix):
        return self.attached[text.index].get(prefix + text.name[5:])

    def info(self, text):
        section = self.related(text, '.nv.info')
        return self.attrs[section.index] if section else []

    def primary(self, text):
        sym = self.symbols[text.info & 0xffffff]
        if sym.shndx != text.index or sym.info & 15 != 2:
            raise ValueError(f'invalid function symbol for {text.name}')
        return sym


class Writer:
    """CUDA 12.8 ET_EXEC. Build section/segment offsets from scratch."""
    def __init__(self, arch):
        if arch not in ('sm_90', 'sm_90a'):
            raise ValueError(f'unsupported architecture {arch}')
        self.flags = 0x5a0d5a if arch == 'sm_90a' else 0x5a055a
        self.sections = [Section(0, '', 0, 0, 0, 0, 0, 0, 0, 0, 0)]
        self.contents = {}
        self.symbols = bytearray(SYM.size)
        self.strings = bytearray(1)
        self.shstr = self.add('.shstrtab', 3)
        self.strtab = self.add('.strtab', 3)
        self.symtab = self.add('.symtab', 2, align=8, link=self.strtab, entsize=SYM.size)

    def add(self, name, typ, flags=0, align=1, link=0, info=0, entsize=0, size=0):
        i = len(self.sections)
        self.sections.append(Section(i, name, typ, flags, 0, 0, size, link, info, align, entsize))
        return i

    def symbol(self, name, index, info, other=0, size=0, value=0):
        i = len(self.symbols) // SYM.size
        self.symbols.extend(SYM.pack(len(self.strings), info, other, index, value, size))
        self.strings.extend(name.encode() + b'\0')
        return i

    def section_symbol(self, i):
        return self.symbol(self.sections[i].name, i, 3)

    def finish(self, first_global):
        shnames, offsets = bytearray(1), [0]
        for s in self.sections[1:]:
            offsets.append(len(shnames))
            shnames.extend(s.name.encode() + b'\0')
        self.contents.update({self.shstr: shnames, self.strtab: self.strings, self.symtab: self.symbols})
        self.sections[self.symtab] = self.sections[self.symtab]._replace(info=first_global)
        buf = bytearray(EHDR.size)
        loads = []
        for s in self.sections[1:]:
            buf.extend(bytes(-len(buf) % s.align))
            offset = len(buf)
            if s.type != 8:
                content = self.contents[s.index]
                buf.extend(content)
                s = s._replace(size=len(content))
            self.sections[s.index] = s._replace(offset=offset)
            if s.flags & 2:
                flags = 4 | (2 if s.flags & 1 else 0) | (1 if s.flags & 4 else 0)
                if not loads or loads[-1].flags != flags:
                    loads.append(Segment(1, flags, offset, 0, 0, 0, 0, 8))
                prev = loads[-1]
                if s.type == 8:
                    loads[-1] = prev._replace(memsz=prev.memsz+s.size)
                else:
                    extent = len(buf) - prev.offset
                    loads[-1] = prev._replace(filesz=extent, memsz=extent)
        buf.extend(bytes(-len(buf) % 8))
        shoff = len(buf)
        for pos, s in zip(offsets, self.sections):
            buf.extend(SHDR.pack(pos, *s[2:]))
        phoff = len(buf)
        phsize = (2 + len(loads)) * PHDR.size
        for typ in (6, 1):
            buf.extend(PHDR.pack(typ, 4, phoff, 0, 0, phsize, phsize, 8))
        for seg in loads:
            buf.extend(PHDR.pack(*seg))
        EHDR.pack_into(buf, 0, b'\x7fELF\x02\x01\x01\x33\x07', 2, 190, 128, 0, phoff, shoff,
                       self.flags, EHDR.size, PHDR.size, len(loads)+2, SHDR.size, len(offsets), self.shstr)
        return bytes(buf)

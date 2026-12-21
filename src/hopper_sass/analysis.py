"""Static reports; no driver or hardware queries."""
from collections import Counter
import re

from .disasm import Disassembler, is_entry
from .table_decode import load


GROUPS = {
    'tensor': 'HGMMA QGMMA IGMMA HMMA IMMA DMMA',
    'sync': ('ACQBULK ARRIVES BAR BSYNC CGAERRBAR DEPBAR ERRBAR FENCE LDGDEPBAR '
             'MEMBAR SYNCS UCGABAR_ARV UCGABAR_WAIT UTMACMDFLUSH WARPGROUP WARPSYNC'),
    'memory': ('ATOM ATOMG ATOMS CCTL LD LDC LDG LDGMC LDGSTS LDL LDS LDSM REDG ST STAS STG '
               'STL STS STSM TLD UBLKCP UBLKRED ULDC UTMACCTL UTMALDG UTMAPF UTMAREDG UTMASTG'),
    'control': 'BPT BRA BREAK BRX BRXU BSSY CALL EXIT PREEXIT RET NANOSLEEP YIELD',
    'float': ('DADD DFMA DMUL DSETP FADD FCHK FFMA FMNMX FMUL FRND FSEL FSET FSETP '
              'HADD2 HFMA2 HMNMX2 HMUL2 HSET2 HSETP2 MUFU VHMNMX'),
    'integer': ('BMSK BREV FLO IABS IADD3 IDP IMAD ISETP LEA LOP3 POPC PRMT SGXT SHF UBMSK UFLO '
                'UIADD3 UIMAD UISETP ULEA ULOP3 UPOPC UPRMT USHF VIADD VIADDMNMX VIMNMX VIMNMX3'),
    'conversion': 'F2F F2FP F2I F2IP I2F I2FP I2I I2IP',
    'nop': 'NOP',
}
CATEGORY = {name: group for group, names in GROUPS.items() for name in names.split()}
OPCODE = re.compile(r'\s*\[B[^]]+\]\s+(?:@\S+\s+)?(\w+)')


def stats(lines):
    counts = Counter(m[1] for line in lines if (m := OPCODE.match(line)))
    groups = Counter()
    for op, n in counts.items():
        groups[CATEGORY.get(op, 'other')] += n
    return dict(instructions=sum(counts.values()), categories=groups, opcodes=counts)


def occupancy(registers, shared, threads, dynamic, *, extra_reserved=1024):
    """SM90 ideal upper bound; full shared carveout, extra per-CTA reserve defaults to 1 KiB."""
    if not 1 <= threads <= 1024 or dynamic < 0:
        raise ValueError('threads must be 1..1024 and dynamic shared bytes nonnegative')
    if not registers:
        return {'unavailable': 'missing register count'}
    warps = (threads + 31) // 32
    regs_per_warp = ((registers * 32 + 255) // 256) * 256
    if extra_reserved not in (0, 1024):
        raise ValueError('extra reserve must be 0 or 1024')
    smem = ((shared + dynamic + extra_reserved + 255) // 256) * 256
    limits = dict(blocks=32, warps=64 // warps, registers=65536 // (regs_per_warp * warps),
                  shared_memory=(228 * 1024) // smem if smem else 32)
    blocks = min(limits.values())
    return dict(threads=threads, dynamic_shared_bytes=dynamic, block_limits=limits,
                extra_reserved_bytes=extra_reserved, allocated_shared_bytes=smem,
                blocks_per_sm_upper_bound=blocks, warp_occupancy_upper_pct=blocks * warps * 100 / 64)


def resources(elf, text):
    sym = elf.primary(text)
    shared = elf.related(text, '.nv.shared')
    return dict(name=sym.name, kind='kernel' if is_entry(sym) else 'function',
                registers=elf.regcounts.get(sym.index, (None,))[0],
                static_shared_bytes=shared.size if shared else 0, text_bytes=text.size)


def report(elf, args):
    from .pipeline import inspect, summary
    from .review import recommendations
    from .flow import latency_map, liveness, schedule
    latency = latency_map(getattr(args, 'latency', ()))
    mode = args.command
    decoder = None if mode in ('info', 'occupancy') else Disassembler(load())
    sections = []
    for text in elf.texts:
        row = resources(elf, text)
        if args.kernel is not None and row['name'] != args.kernel:
            continue
        sections.append(row)
        if mode in ('occupancy', 'analyze') and row['kind'] == 'kernel':
            row['occupancy'] = occupancy(row['registers'], row['static_shared_bytes'],
                                         args.threads, args.dynamic_shared)
        if not decoder:
            continue
        lines = list(decoder.block(elf, text))
        if mode in ('stats', 'analyze'):
            row['stats'] = stats(lines)
        if mode in ('cfg', 'deps', 'flow', 'schedule', 'pipeline', 'review', 'analyze'):
            from .cfg import build
            graph = build(lines)
            if mode in ('cfg', 'analyze'):
                row['cfg'] = graph
            if mode != 'cfg':
                from .deps import analyze
                deps = analyze(lines, graph['blocks'])
                if mode in ('pipeline', 'review', 'analyze'):
                    row['pipeline'] = inspect(graph, deps, lines)
                if mode in ('deps', 'analyze'):
                    row['deps'] = deps
                if mode in ('flow', 'schedule', 'review', 'analyze'):
                    flow = liveness(graph, deps)
                    if mode in ('flow', 'analyze'):
                        row['flow'] = flow
                if mode in ('schedule', 'review', 'analyze'):
                    row['schedule'] = schedule(deps, lines, latency, flow)
                if mode in ('review', 'analyze'):
                    row['review'] = recommendations(graph, deps, row['pipeline'], row['schedule'])
                    if mode == 'review':
                        del row['pipeline'], row['schedule']
    if args.kernel is not None and not sections:
        raise ValueError(f'no section named {args.kernel}')
    result = dict(architecture=elf.arch, sections=sections)
    if mode == 'analyze':
        result['review_sites'] = summary(sections)
    return result

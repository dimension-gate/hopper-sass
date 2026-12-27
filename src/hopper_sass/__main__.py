"""Assemble and disassemble Hopper SASS."""
import argparse
import struct
import json
from difflib import unified_diff
from pathlib import Path

from .asm import Assembler
from .cubin import Cubin
from .disasm import Disassembler
from .analysis import report
from .table_decode import load


def main():
    parser = argparse.ArgumentParser(prog='hopper-sass', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    asm = commands.add_parser('asm', help='assemble SASS into a cubin')
    asm.add_argument('input', type=Path, metavar='INPUT')
    asm.add_argument('-T', dest='template', type=Path, help='rebuild using a template cubin')
    asm.add_argument('-o', dest='out', type=Path, required=True)
    disasm = commands.add_parser('disasm', help='disassemble a cubin to frozen SASS')
    disasm.add_argument('input', type=Path, metavar='INPUT')
    disasm.add_argument('-o', dest='out', type=Path, required=True)
    check = commands.add_parser('roundtrip', help='verify a byte-for-byte cubin rebuild')
    check.add_argument('input', type=Path, metavar='INPUT')
    diff = commands.add_parser('diff', help='compare frozen SASS, not raw ELF bytes')
    diff.add_argument('input', type=Path)
    diff.add_argument('other', type=Path)
    for name, help_text in [('reorder', 'emit a statically checked scalar SASS candidate'),
                            ('verify', 'check a candidate against a cubin and latency model')]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument('input', type=Path, metavar='CUBIN')
        cmd.add_argument('--kernel', help='exact kernel or function name')
        cmd.add_argument('--latency', action='append', default=[], metavar='OPCODE=N')
        if name == 'reorder':
            cmd.add_argument('-o', dest='out', type=Path, required=True)
        else:
            cmd.add_argument('candidate', type=Path, metavar='SASS')
    ra = commands.add_parser('allocate', help='assign scalar temporary registers in straight-line SASS')
    ra.add_argument('input', type=Path, metavar='SASS')
    ra.add_argument('-o', dest='out', type=Path, required=True)
    ra.add_argument('--max-registers', type=int, default=255, help='entry register budget (default 255)')
    hot = commands.add_parser('hotspots', help='join recorded GPU kernel times to cubin symbols')
    hot.add_argument('cubins', type=Path, nargs='+')
    hot.add_argument('--trace', action='append', required=True, type=Path)
    hot.add_argument('--aliases', type=Path, help='JSON object: ELF symbol to exact trace name')
    hot.add_argument('--overlap', action='store_true', help='measure kernel overlap across streams per trace and device')
    ranks = commands.add_parser('skew', help='compare time between corresponding collective kernels across ranks')
    ranks.add_argument('--trace', action='append', required=True, type=Path, help='one trace per rank, in rank order')
    ranks.add_argument('--marker', required=True, help='collective kernel name substring')
    ranks.add_argument('--focus', required=True, help='kernel name substring to compare between markers')
    ranks.add_argument('--max-skew-us', required=True, type=float, help='maximum allowed marker end-time spread')
    ab = commands.add_parser('compare', help='screen two builds of the same kernel offline')
    ab.add_argument('baseline', type=Path)
    ab.add_argument('candidate', type=Path)
    ab.add_argument('--kernel', required=True)
    ab.add_argument('--threads', type=int, required=True)
    ab.add_argument('--dynamic-shared', type=int, required=True, help='baseline dynamic bytes per block')
    ab.add_argument('--candidate-dynamic', type=int, help='candidate dynamic bytes; defaults to baseline')
    ab.add_argument('--extra-reserved', type=int, choices=(0, 1024), default=1024,
                    help='additional bytes per CTA beyond ELF and dynamic sizes (default 1024)')
    cost = commands.add_parser('issue', help='count loop instructions per unit of work and bound issue time')
    cost.add_argument('input', type=Path)
    cost.add_argument('--kernel', required=True)
    cost.add_argument('--anchor', required=True, metavar='OPCODE', help='instruction that does the work, such as HMMA')
    cost.add_argument('--per', type=int, required=True, help='anchors in one source-level iteration')
    cost.add_argument('--threads', type=int, help='threads per block')
    cost.add_argument('--blocks-per-sm', type=int, help='blocks resident on one SM')
    cost.add_argument('--measured-cycles', type=float, help='cycles per iteration from your own timer')
    loops = commands.add_parser('issue-diff', help='compare static loop instruction costs across builds')
    loops.add_argument('baseline', type=Path)
    loops.add_argument('candidate', type=Path)
    loops.add_argument('--kernel', required=True)
    loops.add_argument('--anchor', required=True, metavar='OPCODE')
    loops.add_argument('--per', type=int, required=True, help='anchors per baseline iteration (default for both builds)')
    loops.add_argument('--after-per', type=int, help='candidate anchors for the same unit of work')
    for side in ('before', 'after'):
        loops.add_argument('--' + side + '-pc', type=lambda pc: int(pc, 0), help='loop first PC (decimal or hex)')
    reports = {'info': 'show static resources', 'stats': 'count static instructions',
               'cfg': 'build control-flow graphs', 'deps': 'inspect block-local dependencies',
               'review': 'show compact, PC-specific review suggestions',
               'pipeline': 'trace memory and Tensor Core review sites',
               'flow': 'trace register liveness across blocks', 'schedule': 'simulate scalar order',
               'occupancy': 'estimate SM90 occupancy upper bounds', 'analyze': 'combine static reports'}
    for name, help_text in reports.items():
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument('input', type=Path)
        cmd.add_argument('--kernel', help='exact kernel or function name')
        if name in ('occupancy', 'analyze'):
            cmd.add_argument('--threads', type=int, required=True, help='threads per block')
            cmd.add_argument('--dynamic-shared', type=int, default=0, help='additional bytes per block')
        if name in ('schedule', 'review', 'analyze'):
            cmd.add_argument('--latency', action='append', default=[], metavar='OPCODE=N',
                             help='assumed result delay in model steps (repeatable, default 1)')
        if name == 'info':
            cmd.add_argument('--json', action='store_true')
    args = parser.parse_args()

    try:
        if args.command == 'compare':
            from .compare import compare
            result = compare(Cubin(args.baseline.read_bytes()), Cubin(args.candidate.read_bytes()),
                             args.kernel, args.threads, args.dynamic_shared, args.candidate_dynamic,
                             extra_reserved=args.extra_reserved)
            print(json.dumps(result, indent=2))
            return
        if args.command == 'issue-diff':
            from .issue import compare_issue
            result = compare_issue(Cubin(args.baseline.read_bytes()), Cubin(args.candidate.read_bytes()),
                                   args.kernel, args.anchor, args.per, after_per=args.after_per,
                                   before_pc=args.before_pc, after_pc=args.after_pc)
            print(json.dumps(result, indent=2))
            return
        if args.command == 'issue':
            from .issue import issue
            print(json.dumps(issue(Cubin(args.input.read_bytes()), args.kernel, args.anchor, args.per, args.threads,
                                   args.blocks_per_sm, args.measured_cycles), indent=2))
            return
        if args.command == 'skew':
            from .skew import skew
            print(json.dumps(skew(args.trace, args.marker, args.focus, args.max_skew_us), indent=2))
            return
        if args.command == 'hotspots':
            from .hotspots import hotspots
            aliases = json.loads(args.aliases.read_text(encoding='utf8')) if args.aliases else {}
            print(json.dumps(hotspots(args.cubins, args.trace, aliases, overlap=args.overlap), indent=2))
            return
        if args.command == 'allocate':
            from .allocate import allocate
            source = args.input.read_text(encoding='utf-8')
            text, result = allocate(source, load(), args.max_registers)
            with args.out.open('x', encoding='utf-8') as output:
                output.write(text)
            print(json.dumps(result, indent=2))
            return
        if args.command == 'asm':
            assembler = Assembler(load())
            with args.input.open(encoding='utf-8') as lines:
                if args.template:
                    data = assembler.rebuild(Cubin(args.template.read_bytes()), lines)
                else:
                    data = assembler.standalone(lines)
            args.out.write_bytes(data)
            return

        elf = Cubin(args.input.read_bytes())
        if args.command in reports:
            data = report(elf, args)
            if args.command == 'info' and not args.json:
                print(f'Architecture: {elf.arch}')
                for row in data['sections']:
                    print('{kind} {name}: registers={registers} static_shared_bytes={static_shared_bytes} '
                          'text_bytes={text_bytes}'.format(**row))
            else:
                print(json.dumps(data, indent=2))
            return
        table = load()
        if args.command in ('reorder', 'verify'):
            from .flow import latency_map
            from .rewrite import reorder, verify
            latency = latency_map(args.latency)
            if args.command == 'verify':
                text = args.candidate.read_text(encoding='utf-8')
                result = verify(elf, table, latency, text, args.kernel)
            else:
                text, result = reorder(elf, table, latency, args.kernel)
                verify(elf, table, latency, text, args.kernel)
                with args.out.open('x', encoding='utf-8') as output:
                    output.write(text)
            print(json.dumps(result, indent=2))
            return
        decoder = Disassembler(table)
        frozen = decoder.frozen(elf)
        if args.command == 'diff':
            other = Cubin(args.other.read_bytes())
            for line in unified_diff(list(frozen), list(decoder.frozen(other)),
                                     str(args.input), str(args.other), lineterm=''):
                print(line)
            return
        if args.command == 'disasm':
            args.out.write_text('\n'.join(frozen) + '\n', encoding='utf-8')
        elif Assembler(table).rebuild(elf, frozen) != elf.data:
            raise ValueError('roundtrip mismatch: rebuilt cubin differs from input')
        else:
            print(f'roundtrip OK ({len(elf.data)} bytes)')
    except (OSError, EOFError, ValueError, LookupError, OverflowError, struct.error) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()

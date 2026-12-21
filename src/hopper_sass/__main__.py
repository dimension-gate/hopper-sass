"""Assemble and disassemble Hopper SASS."""
import argparse
import struct
from pathlib import Path

from .asm import Assembler
from .cubin import Cubin
from .disasm import Disassembler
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
    args = parser.parse_args()

    try:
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
        table = load()
        frozen = Disassembler(table).frozen(elf)
        if args.command == 'disasm':
            args.out.write_text('\n'.join(frozen) + '\n', encoding='utf-8')
        elif Assembler(table).rebuild(elf, frozen) != elf.data:
            raise ValueError('roundtrip mismatch: rebuilt cubin differs from input')
        else:
            print(f'roundtrip OK ({len(elf.data)} bytes)')
    except (OSError, ValueError, LookupError, OverflowError, struct.error) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()

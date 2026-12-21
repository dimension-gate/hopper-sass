# hopper-sass

An experimental Python assembler, disassembler and cubin rewriter for NVIDIA Hopper (`sm_90`, `sm_90a`) from [Dimension Gate](https://github.com/dimension-gate) (维度之门). Work with native SASS instructions and ELF metadata offline, without a GPU or a CUDA Toolkit installation.

## Try it from source

Use Python 3.10 or newer. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
hopper-sass asm examples/add_one.sass -o add_one.cubin
hopper-sass disasm add_one.cubin -o frozen.sass
hopper-sass asm frozen.sass -T add_one.cubin -o rebuilt.cubin
cmp add_one.cubin rebuilt.cubin
hopper-sass roundtrip add_one.cubin
python -m unittest discover -s tests
```

The example increments one unsigned 32-bit value in device memory. It assumes exactly one thread. None of the commands above loads or executes GPU code.

## Make a controlled edit

In `frozen.sass`, find `IADD3 R4, R4, 0x1, RZ` and change `0x1` to `0x2`. Keep the scheduling prefix intact. Then run:

```sh
hopper-sass asm frozen.sass -T add_one.cubin -o add_two.cubin
hopper-sass disasm add_two.cubin -o edited.sass
diff -u frozen.sass edited.sass
```

Expect the immediate to change. `diff` exits with status 1 when it finds a difference. This checks the edit, not its runtime safety.

## What is preserved?

* **Frozen disassembly** preserves scheduling fields in a bracketed prefix. Keep any `hidden` comments: they carry information not uniquely represented by instruction text, including some NaN payloads.
* **Template assembly** re-encodes the instructions while retaining the original ELF layout. Use it for same-size changes. It is not a linker.
* **Standalone assembly** builds a new ELF. It can omit debug sections and renumber symbols. Do not use it for inputs requiring external device linking or code relocations.

## Validation and limits

Development checks on a private corpus covered 32,688,152 distinct 128-bit words (4,359 required hidden annotations) and 3,833 code-bearing cubins that rebuilt byte-for-byte with their templates. These are corpus results, not exhaustive ISA coverage. The corpus is not distributed. The included tests exercise a small, self-contained example.

H20 smoke tests during development covered integer increment and bounded floating-point multiply-add. Correct round trips do not prove that newly written code is safe or correctly scheduled. There is no automatic register allocator or hardware-validated scheduler. Use only authorized inputs and test changes on isolated hardware.

This is an independent project, not an NVIDIA product. Inspired by [cubit](https://github.com/kacper-daftcode/cubit) for Blackwell.

## License

[MIT](LICENSE). Third-party SDKs retain their own licenses.

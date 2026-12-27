# hopper-sass

An experimental Python assembler, disassembler and cubin rewriter for NVIDIA Hopper (`sm_90`, `sm_90a`) from [Dimension Gate](https://github.com/dimension-gate) (维度之门). Work with native SASS instructions and ELF metadata offline, without a GPU or a CUDA Toolkit installation.

## Try it from source

Use Python 3.10 or newer. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
hopper-sass asm examples/add_one.sass -o add_one.cubin
hopper-sass info add_one.cubin
hopper-sass disasm add_one.cubin -o frozen.sass
hopper-sass asm frozen.sass -T add_one.cubin -o rebuilt.cubin
cmp add_one.cubin rebuilt.cubin
hopper-sass roundtrip add_one.cubin
python -m unittest discover -s tests
```

The example increments one unsigned 32-bit value in device memory. It assumes exactly one thread. None of the commands above loads or executes GPU code.

## Prioritize by recorded kernel time

```sh
hopper-sass hotspots a.cubin b.cubin --trace rank0.json.gz --trace rank1.json.gz
```

Reads trusted Kineto JSON or gzip files offline, one file in memory at a time. It sums complete `kernel` durations in microseconds and ranks **all** names, including unmatched events. `--aliases names.json` accepts a JSON map from mangled ELF symbols to full trace names. Matching is exact, not substring-based. Check `unique`, `ambiguous` and `unmatched` before choosing a kernel for `review`. A name match cannot establish binary identity; retain build fingerprints. Times across devices or overlapping streams are additive, not wall-clock time. Do not publish private traces or output names.

Add `--overlap` to see how much of each kernel's recorded duration coincides with kernels on **other streams**. For every call, `overlap_us` counts the union of those intervals once, `unoverlapped_us` counts the rest, and `overlap_pct` uses summed call duration as its denominator. Results are grouped by name. Each file and device has its own timeline. This requires `ts` and nonnegative integer `args.device` and `args.stream` for every kernel. Use traces with consistent device and stream IDs. Copies and CPU events are excluded. Overlap alone does not reveal dependencies, contention or time saved by a rewrite.

## Check which rank takes longest between collectives

```sh
hopper-sass skew --trace rank0.json.gz --trace rank1.json.gz --marker allreduce --focus expert_gemm --max-skew-us 3
```

Use one trusted, single-device Kineto trace per rank from the same capture. Both filters are case-sensitive substrings. Markers must be non-overlapping collective kernels with the same full names in the same order on every rank. The command requires a common `baseTimeNanoseconds` and rejects marker end times farther apart than the supplied tolerance. Verify the clocks and collectives independently: matching names alone cannot establish alignment.

For each interval from one marker's end to the next marker's start, the report compares elapsed time and the union of focus kernel intervals on each rank. `same_rank` counts how often both maxima belong to the same rank, out of `unique_pairs` (ties excluded). `trace_index` follows argument order. Empty intervals and unequal call counts are reported separately and excluded. `sum_max_minus_mean_us` sums the difference between the longest interval and the mean across ranks, including ties. This is **not** a prediction of savings; other work, overlap and synchronization can affect the result.

## Compare two builds before benchmarking

```sh
hopper-sass compare baseline.cubin candidate.cubin --kernel my_kernel --threads 128 --dynamic-shared 70000 --candidate-dynamic 56000
```

Use exact entry names and actual dynamic bytes per block, excluding static shared memory. The default adds 1024 reserved bytes beyond the ELF section. Use `--extra-reserved 0` only when independent launch evidence shows the reservation is already included. Check `allocated_shared_bytes` against the recorded allocation. Inspect `candidate_at_baseline_dynamic_blocks` to separate compiler effects from launch changes. `local_ops` counts static LDL/STL instructions, not executed spills. Never reduce a launch allocation without validating buffer requirements. The command does not execute code or predict speedup.

## Count what a loop costs

```sh
hopper-sass issue kernel.cubin --kernel my_kernel --anchor HMMA --per 8 --threads 128 --blocks-per-sm 4 --measured-cycles 1255
```

`--per` is the number of anchor opcodes in one source-level iteration. The tool takes every Nth anchor in listing order inside each reachable cyclic component, reports the median distance between them and averages the instruction mix over windows within 10% of that median. `window_sizes` shows all spacings used to select them. If a loop holds exactly N anchors it was not unrolled, and the whole body counts as one iteration (`whole_loop`). Branches and nested loops can make the listing unlike the executed path. `constant_multiplies` flags potential multiply pairs inside a basic block, not safe rewrites.

`register_copies` counts plain register moves, including `IMAD.MOV`, which `opcodes` reports under `IMAD`. A rewrite can remove arithmetic and gain nothing because the compiler adds copies to rebuild aligned register groups. Copies from uniform registers are not counted.

`half_repacks` flags a high-half extraction (`SHF.R.U32.HI` by 16) followed by a `PRMT` that reconstructs the original 32-bit value. The report includes example PC pairs. Inspect conversions between a packed word and two scalar fields at these sites. Only unguarded pairs within a single sampled window and basic block are matched. The temporary may have other uses: this counts patterns, not instructions safe to remove. `issue-diff` reports the change as `delta.half_repacks_per_iteration`.

`partially_decoded` counts instructions whose exact form is missing from the table. `issue` counts them by name without operands, so copies and immediates may be missed there. Unknown control flow is still an error, and `asm`, `disasm` and `roundtrip` never accept partial decoding.

`repeated_immediates` lists literal data operands found in every sampled iteration, with opcodes and example PCs. A mask or bias applied to data that never changes between launches is a candidate for preprocessing. Shift amounts, byte selectors and truth tables are left out, and so are constants held in registers or constant banks. The tool cannot tell whether an operand depends on fixed data. That needs the source.

Supply `--threads` and `--blocks-per-sm` together to model issue cycles on four schedulers. Use measured residency, not grid size. `--measured-cycles` is optional and should describe the same work at that residency. The ratio is not a utilization counter or a prediction of speedup.

## Compare two versions of a loop

```sh
hopper-sass issue-diff baseline.cubin candidate.cubin --kernel my_kernel --anchor HMMA --per 8
```

The JSON report shows `delta` (candidate minus baseline), `before` and `after`. The instruction percentage compares median window sizes; opcode, category and repeated-immediate changes compare per-window averages. Register, shared memory and code size changes refer to the entire section. When several loops match, inspect `issue` and specify `--before-pc` and/or `--after-pc` using each loop's `first_pc` (decimal or hex). PCs can move between builds. Confirm that the two windows represent the same work. No binary is executed or rewritten.

If a rewrite removes some of the anchor instructions themselves, set `--per` for the baseline and `--after-per` for the candidate. For example, `--anchor HMMA --per 24 --after-per 16` compares one tile with three matrix products against the same tile with two. The tool cuts windows independently; it does **not** rescale the candidate to 24 anchors. The report retains `per_iteration` for the baseline, adds `after_per_iteration` for the candidate, and flags a change between whole-loop and anchor-window counting in `warnings`. Check the loop boundaries before attributing a difference to the rewrite.

[This case study](docs/case-study-marlin-mxfp4.md) uses it to make an open-source Marlin MXFP4 kernel 10–15% faster on small batches with identical output.

## Analyze a cubin offline

```sh
hopper-sass info add_one.cubin --json
hopper-sass stats add_one.cubin --kernel add_one
hopper-sass cfg add_one.cubin
hopper-sass deps add_one.cubin
hopper-sass review add_one.cubin --kernel add_one
hopper-sass pipeline add_one.cubin
hopper-sass flow add_one.cubin
hopper-sass schedule add_one.cubin --latency FMUL=3 --latency FFMA=4
hopper-sass occupancy add_one.cubin --threads 1 --dynamic-shared 0
hopper-sass analyze add_one.cubin --threads 1 > report.json
```

`analyze` combines the reports as JSON. Select one code section by its exact symbol with `--kernel NAME` (including mangling). `info` defaults to a short text summary. All PCs are byte offsets within a section.

* Start with `review` for a short list of checks per kernel. Each reason has a total count and up to three examples with a byte PC, loop index (if known), supporting evidence and a suggested next check. For `add_one`, the load at byte 48 is consumed at byte 64. This short distance is a reason to check profiler evidence, not a reason to remove its wait. `review` also accepts the same latency overrides as `schedule`.
* `pipeline.cross_block` extends the address review across known CFG edges. Check `limitations` before interpreting pairs. `pipeline.overlap` collects candidate copy, synchronization and matrix sequences with instruction spacing and review hints. Instruction proximity does not demonstrate shared buffer identity, runtime overlap or a speedup.
* `stats` counts encoded instructions, including NOPs and unreachable code. For example, `add_one` contains five memory instructions, one integer operation and two control instructions, including a branch after `EXIT`. Counts are not runtime frequencies or cost estimates.
* `cfg` reports basic blocks with exclusive end offsets. Indirect control flow may be unresolved. `deps` models register and barrier use **within** blocks; it cannot prove a schedule safe or a wait unnecessary. It does not model memory aliasing or instruction latencies.
* `pipeline` lists TMA, matrix and synchronization events by PC, with loop membership where known. For adjacent same-space accesses involving a store it compares simple immediate offsets against unchanged register bases. `address_counts` separates disjoint, overlapping and unknown pairs. `possible_conflicts` retains unknowns and overlaps (half-open byte ranges relative to the base). This is a same-lane estimate only, not proof of independence across threads. It also counts instructions between a modeled load and its first local register consumer. It never moves memory instructions. `analyze` includes `review_sites` sorted by immediate load uses then barrier hints. These are places to inspect with a profiler, **not measured bottlenecks**.
* `pipeline.async_links` groups explicit GMMA `gsb` operands up to the next same-token `WARPGROUP.DEPBAR.LE` in a basic block (`group_token`). `sources` lists new instructions since the previous wait. A nonzero, unknown or guarded threshold can leave earlier work pending; `possible_carry_from_wait` points to that earlier wait PC. An unconditional zero closes the chain. These are static associations, not measured completion counts. `barrier_operand` connects a phase check to the last matching simple arrival address without a known base change. `preceding_copy_only` marks lexical proximity to a copy, **not** the barrier that copy signals. `async_review` records missing local evidence, not synchronization errors. No matching across blocks, threads, or runtime barrier phases.
* `flow` propagates register liveness along known control-flow edges to a fixed point. Unknown exits and partially modeled operands are listed separately. An absent register is not proof that it is dead.
* `schedule` simulates single issue in straight-line scalar windows. Use repeatable `--latency OPCODE=N` with `schedule` or `analyze` to assign hypothetical positive integer result delays (default 1). The example values are illustrative, not Hopper measurements. A consumer waits for its RAW producers; WAR and WAW constrain issue order only. The scheduler prioritizes the longest weighted chain among ready instructions. Guards, barriers, unsupported forms and memory accesses split windows. `add_one` has no eligible multi-instruction window.
* Compare `before` and `after`: `steps` includes result completion, `idle_slots` counts gaps before issue, and `peak_live` counts explicit register names across register files, including known live-outs. `preferred` selects a candidate only when steps and peak pressure do not regress and at least one improves. Estimates are local, ignore stalls and yield, and do not establish hardware safety or speedup. The simulator checks that each register read and write sees the same preceding definition after reordering, including final writes. No code is rewritten.
* `occupancy` requires the launch block size (total threads, not warps). `--dynamic-shared` is additional bytes per block. The SM90 resource model assumes 64 warps, 32 blocks, 65,536 registers and 228 KiB shared memory per SM, 256-register allocation units per warp, and 1 KiB reserved shared memory per block. The lowest resource limit gives an optimistic bound, **not** a launch check or measured utilization. Launch bounds, partitions, clusters, register redistribution, shared memory carveout and other runtime restrictions may reduce it. Device functions have no independent occupancy.

## Allocate temporary registers (experimental)

```sh
hopper-sass allocate examples/scalar.sass --max-registers 16 -o allocated.sass
hopper-sass asm allocated.sass -o allocated.cubin
hopper-sass roundtrip allocated.cubin
```

`allocate` converts single-assignment `%name` temporaries into physical 32-bit registers. Use `.regcount auto` to size each entry. Explicit registers remain reserved. The allocator writes a new file, reports the allocation as JSON and rejects unsupported control flow or insufficient budgets instead of spilling. It is not a general allocator for existing cubins. It does not validate timing on a GPU.

## Generate and check a scalar candidate (experimental)

```sh
hopper-sass reorder add_one.cubin --latency FMUL=3 -o candidate.sass
hopper-sass verify add_one.cubin candidate.sass --latency FMUL=3
```

`reorder` writes a **new** frozen text file and prints a JSON report. It never patches the original cubin. `add_one` has no eligible window, so `changed_windows` should be zero. Use the same `--kernel` and `--latency` options with `verify`. This checks a constrained permutation, not arbitrary edited SASS or numerical equivalence on hardware. The latency model is hypothetical; no instruction is executed.

## Make a controlled edit

In `frozen.sass`, find `IADD3 R4, R4, 0x1, RZ` and change `0x1` to `0x2`. Keep the scheduling prefix intact. Then run:

```sh
hopper-sass asm frozen.sass -T add_one.cubin -o add_two.cubin
hopper-sass disasm add_two.cubin -o edited.sass
hopper-sass diff add_one.cubin add_two.cubin
```

Expect the immediate to change. `hopper-sass diff` compares frozen disassemblies, not all ELF bytes. A successful comparison exits with status 0, even when differences are printed. This checks the edit, not its runtime safety.

## What is preserved?

* **Frozen disassembly** preserves scheduling fields in a bracketed prefix. Keep any `hidden` comments: they carry information not uniquely represented by instruction text, including some NaN payloads.
* **Template assembly** re-encodes the instructions while retaining the original ELF layout. Use it for same-size changes. It is not a linker.
* **Standalone assembly** builds a new ELF. It can omit debug sections and renumber symbols. Do not use it for inputs requiring external device linking or code relocations.

## Validation and limits

Development checks on a private corpus covered 32,688,152 distinct 128-bit words (4,359 required hidden annotations) and 3,833 code-bearing cubins that rebuilt byte-for-byte with their templates. These are corpus results, not exhaustive ISA coverage. The corpus is not distributed. The included tests exercise a small, self-contained example.

H20 smoke tests during development covered integer increment and bounded floating-point multiply-add. Correct round trips do not prove that newly written code is safe or correctly scheduled. Register allocation is limited to supported straight-line code. Scheduling and register reuse have not been validated on hardware. Use only authorized inputs and test changes on isolated hardware.

This is an independent project, not an NVIDIA product. Inspired by [cubit](https://github.com/kacper-daftcode/cubit) for Blackwell.

## License

[MIT](LICENSE). Third-party SDKs retain their own licenses.

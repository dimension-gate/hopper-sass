# Case study: a faster Marlin MXFP4 loop

A mixture-of-experts kernel contained far more instructions for expanding 4-bit weights than for matrix multiplication. Counting the instructions in its main loop showed where to look. Two exact source changes removed 27% of the loop and made the kernel 10–15% faster on small batches, with bitwise identical output.

The kernel is the open-source Marlin MoE GEMM with E2M1 weights, E8M0 block scales and BF16 activations.

## 1. Measure before reading instructions

Cycle counters around each phase of an instrumented copy (one H20, 6 input rows) gave, per thread block:

| Phase | Share of block time |
|---|---|
| Main loop | 81% |
| of which waiting for weights to arrive | 2% |
| Setup and first fetch | 11% |
| Waiting for a neighbour's partial sum | 6% |

The timed wait sites accounted for only a small fraction of block time. This does not exclude memory stalls elsewhere, but it made reducing instruction count worth testing.

## 2. Count the loop

```sh
hopper-sass issue marlin.cubin --kernel "$KERNEL" --anchor HMMA --per 8 --threads 128 --blocks-per-sm 4 --measured-cycles 1255
```

One iteration does eight `HMMA` matrix multiplies. The report showed:

| Per iteration | Before | After |
|---|---|---|
| Instructions | 275 | 201 |
| `HMMA` share | 2.9% | 4.0% |
| `HMUL2` | 61 | 32 |
| Multiplies by a constant that feed another multiply | 29 | 0 |
| Issue-limited cycles | 1100 | 804 |

An SM has four schedulers, each issuing at most one instruction per cycle. Sixteen resident warps need at least 1100 cycles to issue 275 instructions each. The timer measured about 1255. This motivated testing a shorter loop; the model alone cannot establish the bottleneck.

To reproduce the static comparison with your own two builds, use the exact same entry symbol:

```sh
hopper-sass issue-diff marlin.cubin packed.cubin --kernel "$KERNEL" --anchor HMMA --per 8
```

For the gate/up specialization above, `delta.instructions_per_iteration` is −74 (−26.91%), `delta.registers` is −5 and `delta.opcodes.HMUL2` is −29. These are static changes, not runtime improvements. Compare the elapsed times separately below.

## 3. Remove work that cancels out

**Fold the constant.** Every weight was multiplied by 2^126 to fix its exponent, then by its block scale. E8M0 scales are powers of two, so the constant can move into the scale with one integer add. For this implementation require E8M0 codes 1–128 (powers of two up to 2) and BF16 subnormal support. Reject code 0: the original conversion maps it to zero and adding the exponent offset changes that behavior. The benchmark used codes 111–127. Check scale values after loading, including any padding.

**Rearrange the bits.** Expanding one 32-bit word took 16 instructions: a shift, two masks and a merge for most output registers. Three of the four values can instead be stored so that a rotate and a mask are enough. The fourth needs two rotates, a merge and a mask. That is 9 instructions. `examples/mxfp4_layout.py` searches for the layout and checks it on the CPU. Rearranging is a permutation of bits, done once after loading.

The full source change is in [marlin-mxfp4-decode.patch](marlin-mxfp4-decode.patch).

## 4. Check equality, then time

Outputs were bitwise equal for all sizes below. Lower quartile of alternating runs, synthetic weights, 48 experts:

| Input rows | Gate/up GEMM | Down GEMM |
|---|---|---|
| 6 | 43.5 → 38.3 µs (−12%) | 28.7 → 25.7 µs (−10%) |
| 12 | 83.5 → 71.6 µs (−14%) | 47.5 → 41.7 µs (−12%) |
| 30 | 139.7 → 118.7 µs (−15%) | 75.8 → 65.0 µs (−14%) |
| 96 | 471 → 418 µs (−11%) | 251 → 220 µs (−12%) |
| 1024 | 1813 → 1776 µs (−2%) | 995 → 964 µs (−3%) |

Large batches gain little: one expansion there serves many more rows, so it is a small part of the loop.

## Limits

- These are single-kernel times on one GPU that was also running other work. They are not end-to-end speedups.
- A faster kernel shortens a model step only if it is on the critical path.
- The issue bound counts every instruction in the unrolled body, including paths a guard may skip. Treat a high share as a reason to look, not as proof.
- The rearranged weights only work with the changed kernel. Mixing them with the stock kernel gives wrong results.

"""Static A/B resource screening for two builds of an entry point."""
from .analysis import occupancy, resources, stats
from .disasm import Disassembler
from .table_decode import load


def compare(baseline, candidate, kernel, threads, dynamic, candidate_dynamic=None, *, extra_reserved=1024):
    decoder = Disassembler(load())

    def measure(elf, shared):
        matches = [s for s in elf.texts if elf.primary(s).name == kernel]
        if len(matches) != 1:
            raise ValueError('expected one matching entry per input')
        text, = matches
        info = resources(elf, text)
        if info['kind'] != 'kernel' or not info['registers']:
            raise ValueError('expected a kernel with a register count')
        counts = stats(decoder.block(elf, text))
        return dict(info, instructions=counts['instructions'],
                    local_ops=sum(counts['opcodes'][op] for op in ('LDL', 'STL')),
                    limits=occupancy(info['registers'], info['static_shared_bytes'], threads, shared,
                                     extra_reserved=extra_reserved))

    if baseline.arch != candidate.arch:
        raise ValueError('architecture mismatch')
    before = measure(baseline, dynamic)
    after = measure(candidate, dynamic if candidate_dynamic is None else candidate_dynamic)
    fixed = occupancy(after['registers'], after['static_shared_bytes'], threads, dynamic,
                      extra_reserved=extra_reserved)
    return dict(before=before, after=after,
                candidate_at_baseline_dynamic_blocks=fixed['blocks_per_sm_upper_bound'],
                delta={k: after[k] - before[k] for k in ('registers', 'instructions', 'local_ops')},
                scope='Static upper bounds only. Verify launch memory requirements, spills, correctness and timing separately.')

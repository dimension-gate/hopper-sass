"""Block-local overlap candidates, not a proof of asynchronous data flow."""
import re

from .flow import SCALAR
from .forms import split
from .sass_text import PREFIX

_GMMA = {'HGMMA', 'QGMMA', 'IGMMA'}
_GDESC = re.compile(r'gdesc\[UR(?:\d+|Z)\](?:\.\w+)*')


def _copy(name):
    return name.partition('.')[0] == 'UTMALDG' or name == 'UBLKCP.G.S' or name.startswith('UBLKCP.G.S.')


def _args(line):
    return split(PREFIX.sub('', line, count=1).partition(';')[0])[2]


def _gaps(block, code):
    """Prefix counts for open intervals, even when many sources share a wait."""
    connected = {e[key] for e in block['dependencies'] for key in ('src', 'dst')}
    # deps treats unknown opcodes (including GMMA) as reads only. Exclude their
    # explicit registers too, since an unmodeled destination may be a producer.
    opaque = {r for ins in block['instructions'] if 'unknown_opcode' in ins['limitations']
              for r in ins['reads']}
    before = {}
    copies = gmmas = scalars = 0
    for ins in block['instructions']:
        pc, name = ins['pc'], ins['mnemonic']
        before[pc] = copies, gmmas, scalars
        copies += _copy(name)
        gmmas += name.partition('.')[0] in _GMMA
        if (name in SCALAR and pc not in connected and ins['writes'] and not ins['guard']
                and not ins['limitations'] and not ins['waits'] and ins['read_barrier'] is None
                and ins['write_barrier'] is None and opaque.isdisjoint(ins['reads'] + ins['writes'])
                and not any(m in code[pc // 16].partition(']')[2] for m in ('[', '`', '/*', '.reuse'))):
            scalars += 1

    def gap(src, dst):
        c, m, s = before[src + 16]
        cc, mm, ss = before[dst]
        return dict(intervening=(dst - src) // 16 - 1, copies=cc - c, gmmas=mm - m,
                    isolated_scalars=ss - s)
    return gap


def _chains(block, code, copy_links, arrivals, waits):
    instructions = {i['pc']: i for i in block['instructions']}
    gap = _gaps(block, code)
    previous, descriptors = {}, {}
    pending = []
    copy = phase = arrival = span = None
    count, conditional = 0, False
    for pc, ins in instructions.items():
        name = ins['mnemonic']
        if _copy(name):
            pending.append(pc)
            for arg in _args(code[pc // 16]):
                if arg.startswith('desc['):
                    descriptors[pc] = arg, previous.get(arg)
                    previous[arg] = pc
        elif name == 'SYNCS.PHASECHK' or name.startswith('SYNCS.PHASECHK.'):
            phase = pc
            link = arrivals.get(pc)
            arrival = link['src'] if link and block['start'] <= link['src'] < pc else None
            conditional = bool(ins['guard'] or (arrival is not None and link['conditional'])
                               or any(instructions[p]['guard'] for p in pending))
            # preceding_copy_only names just the last copy, not a unique producer.
            count = len(pending)
            span = [pending[0], pending[-1]] if count > 1 else None
            copy = pending[0] if count == 1 and copy_links.get(pc) == pending[0] else None
            pending.clear()
        elif name.partition('.')[0] in _GMMA:
            args = _args(code[pc // 16])
            gdesc = next((a for a in args if _GDESC.fullmatch(a)), None)
            if not gdesc:
                continue
            group = next((a for a in args if re.fullmatch(r'gsb[0-9]+', a)), None)
            link = waits.get(pc)
            if not (link and group and link['group'] == group and pc < link['dst'] < block['end']):
                link = None
            wait = link['dst'] if link else None
            desc, prior = descriptors.get(copy, (None, None))
            chain = dict(block=block['start'], copy=copy, copy_count=count, copy_span=span,
                         desc=desc, same_desc_text_as=prior, arrival=arrival, phase=phase,
                         mma=pc, gdesc=gdesc, same_gdesc_text_as=previous.get(gdesc),
                         group=group, wait=wait, data_relation='unknown', gaps={},
                         conditional=bool(conditional or ins['guard'] or (link and link['conditional'])))
            previous[gdesc] = pc
            if copy is not None:
                chain['gaps']['copy_to_phase'] = gap(copy, phase)
            if phase is not None:
                chain['gaps']['phase_to_mma'] = gap(phase, pc)
            if link:
                chain['gaps']['mma_to_wait'] = gap(pc, wait)
                guard, threshold = instructions[wait]['guard'], link['threshold']
                chain.update(threshold=threshold, wait_guard=guard,
                             wait_may_carry=bool(guard or not re.fullmatch(r'(?:0[xX])?0+', threshold)))
                if 'possible_carry_from_wait' in link:
                    chain['possible_carry_from_wait'] = link['possible_carry_from_wait']
            chain['missing'] = [k for k in ('copy', 'arrival', 'phase', 'group', 'wait') if chain[k] is None]
            yield chain


def _review(chain, hints):
    def hint(pc, reason, action):
        hints[pc, reason] = dict(pc=pc, reason=reason, action=action)

    phase, mma, wait = chain['phase'], chain['mma'], chain['wait']
    if phase is None:
        hint(mma, 'no_local_phase_check', 'Check producer and predecessor blocks for phase synchronization.')
    else:
        if chain['copy_count'] > 1:
            hint(phase, 'multiple_copies', 'Trace each shared destination and barrier phase separately.')
        elif chain['copy'] is None:
            hint(phase, 'no_local_copy_link', 'Locate the producer and verify its shared buffer and phase.')
        elif not chain['gaps']['copy_to_phase']['intervening']:
            hint(phase, 'adjacent_copy_check', 'Profile phase retries and check for independent work before the check.')
        if chain['arrival'] is None:
            hint(phase, 'no_local_arrival_operand', 'Trace the barrier address and arrival in the producer path.')
        if chain['gaps']['phase_to_mma']['copies']:
            hint(mma, 'interleaved_copy', 'Check buffer rotation; a later copy may target another tile.')
    if not chain['group']:
        hint(mma, 'no_explicit_group', 'Inspect group assignment before associating a wait.')
    elif wait is None:
        hint(mma, 'no_following_local_group_wait', 'Check successor paths for a same-token wait.')
    elif chain['wait_may_carry']:
        hint(wait, 'wait_may_carry', 'Check predicates and later same-token waits before assuming completion.')
    elif not chain['gaps']['mma_to_wait']['intervening']:
        hint(wait, 'adjacent_group_wait', 'Profile group stalls and inspect independent work before this wait.')


def analyze(graph, deps, code, links):
    """Return one candidate per explicit-gdesc GMMA. All PCs are section byte offsets.

    code[pc // 16] is a stripped frozen instruction. Only direct async_links
    sources are indexed; a carry references a wait PC, never an expanded batch.
    """
    if not code:
        return dict(chains=[], hints=[], limitations=['No frozen instructions to inspect for explicit descriptors.'])
    copies, arrivals, waits = {}, {}, {}
    for link in links:
        if link['kind'] == 'preceding_copy_only':
            copies[link['dst']] = link['src']
        elif link['kind'] == 'barrier_operand':
            arrivals[link['dst']] = link
        elif link['kind'] == 'group_token':
            for pc in link['sources']:
                waits[pc] = link
    loops = {pc: i for i, group in enumerate(graph['loops']) for pc in group}
    chains, hints = [], {}
    for block in deps['blocks']:
        for chain in _chains(block, code, copies, arrivals, waits):
            chain['loop'] = loops.get(block['start'])
            chains.append(chain)
            _review(chain, hints)
    return dict(chains=chains, hints=list(hints.values()), limitations=[
        'Block-local lexical candidates only. No path, loop iteration, thread or runtime phase matching.',
        'Copies since the previous check and the latest check before GMMA are proximity only. '
        'A matching arrival operand does not prove a copy signal or successful check.',
        'desc and gdesc are distinct. Repeated operand text does not establish register values or memory aliasing.',
        'Group links are not completion proofs. Guarded or nonzero/unknown waits may leave work pending.',
        'Gaps count instructions, not cycles or actual overlap. Isolated scalars lack modeled local register '
        'edges; implicit operands and scheduling safety are not established.',
    ])

"""Block-local evidence for reviewing Hopper asynchronous pipelines."""
import re
from collections import defaultdict

from .forms import split
from .sass_text import PREFIX

_GSB = re.compile(r'gsb[0-9]+')
_BARRIER = re.compile(r'\[((?:U?R)(?:[0-9]+|Z))(?:(?:\+|(?=-))(-?0x[0-9a-fA-F]+))?\]')
_MMA = {'HGMMA', 'QGMMA', 'IGMMA'}


def trace(block, code):
    """Match explicit group tokens and simple barrier operands, never runtime phases."""
    groups = defaultdict(list)
    pending_wait = {}
    arrivals = {}
    links, review = [], []
    last_copy = None
    for ins in block['instructions']:
        pc = ins['pc']
        name = ins['mnemonic']
        op = name.partition('.')[0]
        guarded = bool(ins['guard'])
        if op in _MMA or op in ('WARPGROUP', 'SYNCS', 'UTMALDG', 'UBLKCP'):
            _, _, args = split(PREFIX.sub('', code[pc // 16]).partition(';')[0])
            group = next((a for a in args if _GSB.fullmatch(a)), None)
            if op in _MMA:
                if group:
                    groups[group].append((pc, guarded))
                else:
                    review.append(dict(pc=pc, reason='no_explicit_group'))
            elif name == 'WARPGROUP.DEPBAR.LE':
                sources = groups.pop(group, [])
                prior = pending_wait.pop(group, None)
                if not sources and prior is None:
                    review.append(dict(pc=pc, reason='no_local_group_source'))
                    continue
                # Link batches by wait PC instead of copying every prior source.
                # LE N is a threshold, not an exact number of unfinished MMAs.
                threshold = args[-1]
                link = dict(kind='group_token', group=group, dst=pc,
                            sources=[src for src, _ in sources], threshold=threshold,
                            conditional=guarded or any(g for _, g in sources))
                if prior is not None:
                    link['possible_carry_from_wait'] = prior[0]
                    link['conditional'] |= prior[1]
                links.append(link)
                if guarded or not re.fullmatch(r'(?:0[xX])?0+', threshold):
                    pending_wait[group] = pc, link['conditional']
            elif op == 'UTMALDG' or name.startswith('UBLKCP.G.S'):
                last_copy = pc
            elif op == 'SYNCS':
                addr = next((m for a in args if (m := _BARRIER.fullmatch(a))), None)
                key = (addr[1], int(addr[2] or '0', 16)) if addr else None
                if name.startswith('SYNCS.ARRIVE') and key:
                    arrivals[key] = (pc, guarded)
                elif name.startswith('SYNCS.PHASECHK'):
                    if key in arrivals:
                        src, conditional = arrivals[key]
                        links.append(dict(kind='barrier_operand', src=src, dst=pc,
                                          conditional=conditional or guarded, base=key[0], offset=key[1]))
                    else:
                        review.append(dict(pc=pc, reason='no_local_arrival_operand'))
                    if last_copy is not None:
                        links.append(dict(kind='preceding_copy_only', src=last_copy, dst=pc))
                        last_copy = None
                elif name.startswith(('SYNCS.CCTL', 'SYNCS.EXCH')):
                    arrivals.clear()
        # Undecoded writes may invalidate the base. SYNCS destinations are not
        # modeled by deps, so conservatively drop a matching destination too.
        if arrivals:
            if op == 'SYNCS':
                writes = args[:1]
            elif 'unknown_opcode' in ins['limitations']:
                arrivals.clear()
                continue
            else:
                writes = ins['writes']
            if writes:
                arrivals = {k: value for k, value in arrivals.items() if k[0] not in writes}
    for group, sources in groups.items():
        review.extend(dict(pc=pc, group=group, reason='no_following_local_group_wait') for pc, _ in sources)
    return links, review

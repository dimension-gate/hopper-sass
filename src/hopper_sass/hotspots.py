"""Join existing Kineto kernel durations to exact cubin symbols offline."""
import gzip
import json
import math
from collections import Counter, defaultdict

from .analysis import resources
from .cubin import Cubin


def hotspots(paths, traces, aliases=None):
    aliases = {} if aliases is None else aliases
    if not isinstance(aliases, dict) or not all(isinstance(v, str) and v for v in aliases.values()):
        raise ValueError('expected a JSON map from ELF symbols to trace names')
    index = defaultdict(list)
    for i, path in enumerate(paths):
        elf = Cubin(path.read_bytes())
        for text in elf.texts:
            row = resources(elf, text)
            if row['kind'] == 'kernel':
                name = row['name']
                index[aliases.get(name, name)].append(dict(row, cubin_index=i, section=text.index))
    times, calls = Counter(), Counter()
    for path in traces:
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf8') as stream:
            data = json.load(stream)
        events = data.get('traceEvents') if isinstance(data, dict) else data
        if not isinstance(events, list):
            raise ValueError('expected a traceEvents array')
        count = 0
        for e in events:
            if not isinstance(e, dict) or e.get('cat') != 'kernel' or e.get('ph', 'X') != 'X':
                continue
            name, dur = e.get('name'), e.get('dur')
            if not isinstance(name, str) or not name or type(dur) not in (int, float) or not math.isfinite(dur) or dur < 0:
                raise ValueError('invalid kernel name or duration')
            times[name] += dur
            calls[name] += 1
            count += 1
        if not count:
            raise ValueError('trace has no complete kernel events')
        del events, data
    total = sum(times.values())
    if not total or not math.isfinite(total):
        raise ValueError('invalid total kernel duration')
    rows = []
    for name, duration in times.most_common():
        candidates = index.get(name, [])
        status = 'unique' if len(candidates) == 1 else 'ambiguous' if candidates else 'unmatched'
        rows.append(dict(name=name, calls=calls[name], duration_us=duration,
                         share_pct=100*(duration/total), status=status, candidates=candidates))
    return dict(kernel_us=total, kernels=rows,
                scope='Summed kernel durations, not wall time. Names do not identify binary versions.')

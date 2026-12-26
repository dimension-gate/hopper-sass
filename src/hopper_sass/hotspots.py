"""Join existing Kineto kernel durations to exact cubin symbols offline."""
import gzip
import json
import math
from collections import Counter, defaultdict

from .analysis import resources
from .cubin import Cubin


def _interval(event, name, duration, index):
    args, start = event.get('args'), event.get('ts')
    if not isinstance(args, dict) or any(type(args.get(k)) is not int or args[k] < 0 for k in ('device', 'stream')):
        raise ValueError('--overlap requires nonnegative integer args.device and args.stream for every kernel')
    if type(start) not in (int, float) or not math.isfinite(start) or not math.isfinite(start + duration):
        raise ValueError('--overlap requires finite kernel timestamps and end times')
    if duration and start + duration == start:
        raise ValueError('kernel duration lost at this timestamp precision')
    return args['device'], (start, start + duration, args['stream'], name, index)


def _alone(intervals, totals):
    """Sweep one device. A stream's clock advances only while no other stream is active."""
    edges = []
    for start, end, stream, name, index in intervals:
        if start < end:
            edges.append((start, True, index, stream, name))
            edges.append((end, False, index, stream, name))
    active, clocks, starts = Counter(), Counter(), {}
    previous = 0
    for ts, entering, index, stream, name in sorted(edges):
        if len(active) == 1:
            clocks[next(iter(active))] += ts - previous
        previous = ts
        if entering:
            active[stream] += 1
            starts[index] = clocks[stream]
        else:
            totals[name] += clocks[stream] - starts.pop(index)
            active[stream] -= 1
            if not active[stream]:
                del active[stream]


def hotspots(paths, traces, aliases=None, *, overlap=False):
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
    times, calls, alone = Counter(), Counter(), Counter()
    for path in traces:
        devices = defaultdict(list)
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
            if overlap:
                device, interval = _interval(e, name, dur, count)
                devices[device].append(interval)
            times[name] += dur
            calls[name] += 1
            count += 1
        if not count:
            raise ValueError('trace has no complete kernel events')
        del events, data
        for device in devices:
            _alone(devices[device], alone)
    total = sum(times.values())
    if not total or not math.isfinite(total):
        raise ValueError('invalid total kernel duration')
    rows = []
    for name, duration in times.most_common():
        candidates = index.get(name, [])
        status = 'unique' if len(candidates) == 1 else 'ambiguous' if candidates else 'unmatched'
        row = dict(name=name, calls=calls[name], duration_us=duration,
                   share_pct=100*(duration/total), status=status, candidates=candidates)
        if overlap:
            solo = min(duration, max(0, alone[name]))
            row.update(unoverlapped_us=solo, overlap_us=duration - solo,
                       overlap_pct=100 * ((duration - solo) / duration) if duration else None)
        rows.append(row)
    scope = 'Summed kernel durations, not wall time. Names do not identify binary versions.'
    if overlap:
        scope += ' Other-stream kernel overlap per trace and device, not critical-path attribution.'
    return dict(kernel_us=total, kernels=rows, scope=scope)

"""Compare intervals between aligned collective kernels in one trace per rank."""
from collections import Counter
import gzip
import json
import math
from statistics import mean, median


def _trace(path, marker, focus):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf8') as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get('traceEvents'), list):
        raise ValueError('expected a traceEvents array')
    base = data.get('baseTimeNanoseconds')
    if type(base) is not int:
        raise ValueError('expected integer baseTimeNanoseconds for clock alignment')
    devices, marks, work = set(), [], []
    for event in data['traceEvents']:
        if not isinstance(event, dict) or event.get('cat') != 'kernel' or event.get('ph', 'X') != 'X':
            continue
        args = event.get('args')
        if not isinstance(args, dict) or type(args.get('device')) is not int or args['device'] < 0:
            raise ValueError('expected a device ID on each kernel')
        devices.add(args['device'])
        name = event.get('name')
        if not isinstance(name, str) or not name:
            raise ValueError('invalid kernel name')
        if marker not in name and focus not in name:
            continue
        if marker in name and focus in name:
            raise ValueError('marker and focus match the same event')
        start, duration = event.get('ts'), event.get('dur')
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, duration))
                or duration <= 0 or not math.isfinite(start + duration) or start + duration <= start):
            raise ValueError('invalid kernel interval')
        if marker in name:
            marks.append((start, start + duration, name))
        else:
            work.append((start, start + duration))
    if len(devices) != 1 or len(marks) < 2:
        raise ValueError('need a single device and at least two markers per trace')
    marks.sort()
    work.sort()
    if any(a[1] > b[0] for a, b in zip(marks, marks[1:])):
        raise ValueError('overlapping markers')
    # Only compare complete intervals. Never silently clip cross-boundary work.
    intervals = []
    pos = 0
    for (_, start, _), (end, _, _) in zip(marks, marks[1:]):
        while pos < len(work) and work[pos][1] <= start:
            pos += 1
        covered, last, count = 0, start, 0
        while pos < len(work) and work[pos][0] < end:
            a, b = work[pos]
            if a < start or b > end:
                raise ValueError('focus kernel crosses a marker boundary')
            covered += max(0, b - max(last, a))
            last = max(last, b)
            count += 1
            pos += 1
        intervals.append((end-start, covered, count))
    return base, marks, intervals


def skew(paths, marker, focus, max_skew_us):
    if len(paths) < 2 or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError('provide distinct trace files for at least two ranks')
    if not marker or not focus or not math.isfinite(max_skew_us) or max_skew_us < 0:
        raise ValueError('expected nonempty filters and a finite, nonnegative skew limit')
    traces = [_trace(path, marker, focus) for path in paths]
    if len({base for base, _, _ in traces}) != 1:
        raise ValueError('clock bases differ')
    names = [name for _, _, name in traces[0][1]]
    if any([name for _, _, name in marks] != names for _, marks, _ in traces[1:]):
        raise ValueError('marker counts or names differ across ranks')
    spread = [max(ends)-min(ends) for ends in zip(*[[end for _, end, _ in marks] for _, marks, _ in traces])]
    if max(spread) > max_skew_us:
        raise ValueError(f'marker end skew {max(spread):g} us exceeds limit')
    leaders, heaviest, margins, gaps = Counter(), Counter(), [], []
    missing = ties = agree = empty = 0
    for group in zip(*(intervals for _, _, intervals in traces)):
        elapsed, busy, count = zip(*group)
        if not any(count):
            empty += 1
            continue
        if len(set(count)) != 1:
            missing += 1
            continue
        gaps.append(max(elapsed)-mean(elapsed))
        margins.append(max(elapsed)-sorted(elapsed)[-2])
        if elapsed.count(max(elapsed)) != 1 or busy.count(max(busy)) != 1:
            ties += 1
            continue
        slow, heavy = elapsed.index(max(elapsed)), busy.index(max(busy))
        leaders[slow] += 1
        heaviest[heavy] += 1
        agree += slow == heavy
    if not gaps:
        raise ValueError('no nonempty intervals with matching focus counts')
    ranks = [dict(trace_index=i, longest_interval=leaders[i], most_focus_time=heaviest[i])
             for i in range(len(paths))]
    return dict(markers=len(names), max_end_skew_us=max(spread), compared=len(gaps), empty=empty,
                unequal_counts=missing, tied=ties, same_rank=agree, unique_pairs=len(gaps)-ties,
                sum_max_minus_mean_us=sum(gaps), median_last_two_gap_us=median(margins), ranks=ranks,
                scope='Local time from marker end to next marker start. Focus time is a union of kernel intervals. '
                      'Shared clock and corresponding collectives required. Association, not causal attribution or savings.')

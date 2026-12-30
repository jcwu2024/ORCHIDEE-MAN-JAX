"""Read a short JAX trace, separating device streams from overlapping host waits.

Only physical stream events count as device time. HLO, source and synthetic
aggregate tracks may repeat the same work, so they must not be counted again.
"""

import argparse
import gzip
import hashlib
import json
import re
import socket
from collections import Counter, defaultdict
from pathlib import Path


def occupied(intervals):
    """Union of intervals in trace microseconds. Concurrent lanes count once."""
    right = None
    elapsed = 0.0
    for a, b in sorted(intervals):
        elapsed += max(0, b - (a if right is None else max(a, right)))
        right = max(b, right) if right is not None else b
    return elapsed


def analyze(events):
    processes, tracks = {}, {}
    for e in events:
        if e.get("ph") != "M":
            continue
        name = e.get("args", {}).get("name", "")
        if e["name"] == "process_name":
            processes[e["pid"]] = name
        if e["name"] == "thread_name":
            tracks[e["pid"], e["tid"]] = name
    calls, times = Counter(), Counter()
    intervals = defaultdict(list)
    for e in events:
        if e.get("ph") != "X" or e.get("dur", 0) <= 0:
            continue
        name = e["name"]
        args = e.get("args", {})
        track = tracks.get((e["pid"], e["tid"]), "")
        proc = processes.get(e["pid"], "")
        if "gpu" in proc.lower() and re.match(r"^stream\s*#?\s*\d+", track, re.I):
            kind = "transfer" if re.search(r"(memcpy|memset)", name, re.I) else "kernel"
            label = args.get("hlo_op") or args.get("tf_op") or name
        elif re.match(r"^(cu|cuda)[A-Z]", name):
            # A stream wait can enqueue a dependency without blocking the host.
            kind = "host_sync" if "Synchronize" in name else "host_api"
            label = name
        else:
            continue
        k = (kind, label)
        calls[k] += 1
        times[k] += e["dur"]
        intervals[kind].append((e["ts"], e["ts"] + e["dur"]))
    device = intervals.get("kernel", []) + intervals.get("transfer", [])
    span = max(b for _, b in device) - min(a for a, _ in device) if device else None
    result = {}
    for kind, active in intervals.items():
        top = [
            dict(op=label, calls=calls[group, label], sum_us=duration)
            for (group, label), duration in times.most_common()
            if group == kind
        ]
        result[kind] = dict(count=len(active), busy_us=occupied(active), top=top[:15])
    return dict(
        device_streams_observed=bool(device),
        device_span_us=span,
        device_active_us=occupied(device) if device else None,
        groups=result,
        gpu_tracks=sorted({v for (p, _), v in tracks.items() if "gpu" in processes.get(p, "").lower()}),
    )


def read(path):
    limit = 128 if re.fullmatch("ibtest0[1-4]", socket.gethostname().split(".")[0]) else 32
    with gzip.open(path, "rb") as source:
        raw = source.read(limit * 2**20 + 1)
    if len(raw) > limit * 2**20:
        raise ValueError("trace exceeds inspection limit on this host")
    with path.open("rb") as source:
        pin = hashlib.file_digest(source, "sha256").hexdigest()
    return dict(sha256=pin, **analyze(json.loads(raw)["traceEvents"]))


def locations(path, trace):
    """Match r03 kernel labels to the separate r05 compile. Keep ambiguous labels unresolved."""
    top = trace["groups"]["kernel"]["top"]
    wanted = {x["op"] for x in top}
    matches = defaultdict(list)
    with gzip.open(path, "rb") as f:
        raw = f.read(32 * 2**20 + 1)
    if len(raw) > 32 * 2**20:
        raise ValueError("unexpected HLO size")
    for line in raw.decode().splitlines():
        m = re.match(r"^\s*(?:ROOT )?%(\S+) =", line)
        if not m:
            continue
        label = m.group(1)
        for key in {label, label.replace(".", "_")} & wanted:
            src = re.search(r'source_file="([^"]+)" source_line=(\d+)', line)
            if src:
                matches[key].append((label, Path(src.group(1)).name, int(src.group(2))))
    for x in top:
        options = matches[x["op"]]
        name, module, line = options[0] if len(options) == 1 else ("", "", "")
        yield dict(**x, matches=len(options), hlo=name, source=module, line=line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    report = read(args.trace)
    with args.dest.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("device active/span (us)", report["device_active_us"], report["device_span_us"])

"""A small, ordered I/O pipeline. No trajectory, gradient or RNG work here."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from .split import require


def pending(keys, load, width=1):
    """Yield (key, result callable) in source order, forwarding failures at the right slot.

    At most two unfinished/unconsumed items are scheduled. No executor per
    station for single-reader probes. The outer pipeline can still overlap a
    single next batch with the device. Keep callers responsible for failures.
    """
    require(width in (1, 2), "one or two readers")
    if width == 1:
        for key in keys:
            yield key, partial(load, key)
        return
    todo = iter(keys)
    with ThreadPoolExecutor(max_workers=width) as pool:
        ready = deque()
        for _ in range(width):
            try:
                key = next(todo)
            except StopIteration:
                break
            ready.append((key, pool.submit(load, key)))
        while ready:
            key, job = ready.popleft()
            yield key, job.result
            try:
                key = next(todo)
            except StopIteration:
                continue
            ready.append((key, pool.submit(load, key)))

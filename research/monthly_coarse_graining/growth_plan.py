"""D4. Continue the exact P3 joint random streams, including incomplete five-arm rotations."""

import json
from collections import Counter
from pathlib import Path

from . import large_data as data
from . import large_schedule as plan
from .delivery_capture import sha, verify

HERE = Path(__file__).resolve().parent
D3 = "a37c63d5ca4b648da468eb88832564bed205af522152beaa0f1255b5f9eef84c"
PREFIX = "bed391be910216a1f60cea969c2c675a14d5c26be944cdf59158e67e36516b42"
MODELS = ("m96", "lstm")
PASSES = 9


def manifest():
    body = (HERE / "LARGE_MANIFEST.json").read_bytes()
    verify(sha(body) == D3, "unexpected D3 manifest")
    return json.loads(body)


def continued(roster):
    """Recreate the first nine passes too, checking exact identity before taking the suffix."""
    kind = "joint"
    n = plan.PASSES[kind]
    verify(n == PASSES and len(roster) > 0, "joint pass count")
    order = {}
    for site, spec in roster.items():
        rng = plan.rng(kind, "config/" + site)
        arms = data.arms(spec)
        seq = []
        while len(seq) < n + PASSES:
            seq.extend(arms[i] for i in rng.permutation(len(arms)))
        order[site] = seq[: n + PASSES]
        c = Counter(order[site])
        verify(set(c) == set(arms) and max(c.values()) - min(c.values()) <= 1, "configuration balance")
    rng = plan.rng(kind, "station")
    sites = tuple(roster)
    steps = []
    for k in range(n + PASSES):
        for idx in rng.permutation(len(sites)):
            site = sites[idx]
            steps.append((k + 1, site, order[site][k]))
    first = plan.schedule(roster, kind)
    verify(steps[: len(first)] == first, "D3 prefix mismatch")
    return first, steps[len(first) :]


def extension(roster):
    first, extra = continued(roster)
    verify(len(roster) == 78 and plan.fingerprint(first) == PREFIX, "P3 station order")
    verify(len(extra) == 702 and sum(roster[s]["last"] - 1960 for _, s, _ in extra) == 23526, "window")
    return extra

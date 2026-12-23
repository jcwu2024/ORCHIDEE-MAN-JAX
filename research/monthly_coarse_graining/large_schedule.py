"""A balanced pass visits every admitted station once and rotates its parameter configurations."""

import json
from collections import Counter

import numpy as np

from . import large_cost as cost
from . import large_data as data
from .delivery_capture import sha, verify

SEED = cost.SEED
PASSES = {"conditional": 18, "joint": 9}
MODELS = {"P1": ("m48",), "P3": tuple(cost.COUNTS)}
STAGES = ("check", *PASSES)


def rng(kind, scope):
    verify(kind in PASSES, "unknown training phase")
    token = sha(f"ORCHIDEE-MAN/D3/{SEED}/{kind}/{scope}".encode("ascii"))
    return np.random.Generator(np.random.PCG64(int(token[:32], 16)))


def rotation(spec, site, kind):
    random = rng(kind, "config/" + site)
    choices = data.arms(spec)
    order = []
    while len(order) < PASSES[kind]:
        order.extend(choices[i] for i in random.permutation(len(choices)))
    return order[: PASSES[kind]]


def validate(roster, kind, steps):
    n = len(roster)
    verify(n > 0 and len(steps) == PASSES[kind] * n, "incomplete training schedule")
    seen = {site: [] for site in roster}
    for i in range(PASSES[kind]):
        batch = steps[i * n : (i + 1) * n]
        verify(sorted(s for k, s, _ in batch if k == i + 1) == sorted(roster), "station omission or duplicate")
        for _, site, arm in batch:
            seen[site].append(arm)
    for site, order in seen.items():
        allowed = data.arms(roster[site])
        counts = Counter(order)
        verify(
            set(counts) == set(allowed) and max(counts.values()) - min(counts.values()) <= 1,
            "unbalanced configurations",
        )
        for i in range(0, len(order), len(allowed)):
            chunk = order[i : i + len(allowed)]
            verify(len(set(chunk)) == len(chunk), "repeated arm before cycle ends")


def schedule(roster, kind):
    stations = tuple(roster)
    shuffle = rng(kind, "station")
    order = {site: rotation(spec, site, kind) for site, spec in roster.items()}
    steps = []
    for i in range(PASSES[kind]):
        for j in shuffle.permutation(len(stations)):
            site = stations[j]
            steps.append((i + 1, site, order[site][i]))
    validate(roster, kind, steps)
    return steps


def fingerprint(steps):
    return sha(json.dumps(steps, ensure_ascii=True, separators=(",", ":")).encode("ascii"))


def describe(roster, kind):
    steps = schedule(roster, kind)
    return dict(
        phase=kind,
        passes=PASSES[kind],
        steps=len(steps),
        batch=1,
        schedule=fingerprint(steps),
        years=sum(roster[site]["last"] - 1960 for _, site, _ in steps),
        exposures=dict(Counter(arm for _, _, arm in steps)),
    )

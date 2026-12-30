"""D15. Deterministic, single-lane experiment. No trained parameters enter the plan."""

import json
import math
from dataclasses import replace
from statistics import fmean

from . import canopy_data as data
from . import forge_pool as pool
from . import sapling_plan as old
from .delivery_capture import verify

TAG = "hybrid-d15-20261230"
RT = old.RT
TP, WP, OUT = RT / "transfer" / TAG, RT / "worktrees" / TAG, RT / "outputs/research" / TAG
CONTRACT = "39aca4690bb813e7bfb19522bc237796b025a1b1bed9f124434a740e1ad030a1"
INIT = 101
ARM = "intraday"
RATES = {
    "P": (0.002, 0.0015, 0.001, 0.0006, 0.0003),
    "A": (1e-4,) * 15,  # Base scale only. The optimizer holds the continuous schedule counter.
}
STAGES = {
    f"{phase}{i + 1}": replace(old.stage(phase), epoch=i + 1, batch=8, rate=r, shuffle=old.stage(phase).shuffle + i)
    for phase, rates in RATES.items()
    for i, r in enumerate(rates)
}
TRIAL = {"P1": ([1], 50), "A1": ([1, 46], 10)}
TOTAL = sum(s.opportunities for s in STAGES.values() if s.phase == "A")


def learning_rate(count):
    return 1e-5 + 4.5e-5 * (1 + math.cos(math.pi * min(count, TOTAL - 1) / (TOTAL - 1)))


class Cosine:
    """Optax increments this counter only when the entire update was accepted."""

    def __call__(self, count):
        import jax.numpy as jnp

        ratio = jnp.minimum(count, TOTAL - 1).astype(jnp.float64) / (TOTAL - 1)
        return 1e-5 + 4.5e-5 * (1 + jnp.cos(jnp.pi * ratio))

    def __str__(self):
        return "D15-cosine-" + str(TOTAL)


SCALES = {"mae_AGB": 7.5, "mae_BGB": 3.35, "late_net_abs_AGB": 10.43, "late_net_abs_BGB": 3.02}


def prev(key, pilot):
    keys = list(TRIAL if pilot else STAGES)
    i = keys.index(key)
    return keys[i - 1] if i else None


def schedule(key, pilot=False):
    spec = STAGES[key]
    order = spec.order()
    verify(list(map(len, order)) == [8] * 45 + [3] and sorted(sum(order, [])) == sorted(pool.pool()), "coverage")
    if pilot:
        i, years = TRIAL[key]
        return replace(spec, years=years), [order[j - 1] for j in i]
    return spec, order


def selection(rows):
    """Failure has unit risk per item and stays in the separate /68 rate."""
    frame = {r["site"]: r for r in rows if r["reference"] == "compact" and r["mode"] == "strict"}
    verify(len(frame) == 68 and set(frame) == set(data.plan.DEV), "incomplete development set")
    n = sum(int(r["success"]) for r in frame.values())
    refs = [s for s in sorted(frame) if not frame[s]["missing"]]
    verify(len(refs) == 63, "wrong set of Compact references")
    risk = []
    for s in refs:
        r = frame[s]
        verify(int(r["success"]) == int(r["paired"]), "missing score")
        if not int(r["paired"]):
            risk.append(1.0)
        else:
            xs = [float(r[k]) for k in SCALES]
            verify(all(math.isfinite(x) and x >= 0 for x in xs), "invalid MAE")
            risk.append(fmean(x / (x + q) for x, q in zip(xs, SCALES.values(), strict=True)))
    return dict(
        strict=n,
        paired=sum(int(frame[s]["paired"]) for s in refs),
        error=fmean(risk),
        score=fmean(risk) + (68 - n) / 68,
    )


def rank(candidates):
    verify(bool(candidates), "no completed evaluation")
    return min(candidates, key=lambda v: (v["score"], list(STAGES).index(v["key"])))


def deteriorating(candidates):
    f = [r["score"] for r in candidates if r["key"].startswith("A")]
    return len(f) >= 8 and min(f[-4:]) > min(f[:-4]) + 0.01 and all(x <= y for x, y in zip(f[-4:-1], f[-3:]))


def jread(path):
    return json.loads(path.read_bytes())


def publish(path, obj):
    import time

    verify(path.resolve() == path and not path.exists(), "immutable receipt")
    tmp = path.with_name(f"pending-{time.time_ns()}-{path.name}")
    with tmp.open("xb") as stream:
        stream.write(data.encoded(obj))
    verify(data.encoded(jread(tmp)) == data.encoded(obj), "publication")
    tmp.rename(path)
    return pool.digest(path)

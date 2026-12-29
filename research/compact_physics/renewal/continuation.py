"""Small, native replays of leaf-decline years. No re-establishment or cold cache fabrication."""

import jax
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, daily_labels
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity, phase_long
from ..readiness import raw
from ..supply import portable
from . import annual, records, witness


def select(x, pilot=False):
    """First occurrence of each stock regime, in an archived year with its own predecessor."""
    verify(np.isfinite(x).all() and (x >= 0).all() and len(x) % 365 == 0, "leaf series")
    if pilot:
        verify(len(x) == 730, "pilot duration")
        return {1962: ["readback"]}
    events = {}
    for key, mask in (("tiny", (x > 0) & (x < 1e-8)), ("absent", x == 0)):
        days = np.flatnonzero(mask)
        if days.size and days[0] >= 365:
            events.setdefault(1961 + int(days[0]) // 365, []).append(key)
    return events


def year_check(home, log, start, days, history, ends, prototype, year):
    """A pair of independent replays of the same saved annual inlet. Never used as a forward endpoint."""
    idx = year - 1961
    n = 365
    lo = idx * n
    take = slice(lo, lo + n)
    original = {k: v[idx - 1] for k, v in ends.items()}
    expected = {k: v[idx] for k, v in ends.items()}
    segment = annual.frame(days, lo, lo + n)
    before = activity.restore(original, lo * 48, prototype)
    modes = {}
    for mode in ("plain", "witness"):
        msg, result, parts = annual.kernel(start["site"], before, start["params"], segment, log, mode=mode)
        verify(not msg, ("continuation", year, msg))
        result = jax.device_get(result)
        daily, edge, _, _, extra, dawn = parts
        modes[mode] = dict(
            day=daily,
            final=result,
            dawn=dawn,
            carbon=edge["carbon"],
            liquid=edge["liquid"],
            frozen=edge["frozen"],
            us=edge["us"],
        )
    controls = dict(
        switches=annual.compare(modes["plain"], modes["witness"]),
        endpoint=witness.control.delta(expected, pkg.flatten(result)),
        continuous=witness.control.delta(
            dict(obs=history["days"][take, :6], carbon=history["carbon"][take]),
            dict(obs=daily.obs, carbon=edge["carbon"]),
        ),
    )
    z = records.save(home, log, f"late-{year}", dict(**pkg.flatten(daily), **phase_long.split(edge)))
    verify(len(z) == 54, "continuation mother")
    np.testing.assert_array_equal(z["clock"], np.arange(lo + 1, lo + n + 1) * 48)
    np.testing.assert_array_equal(z["lai"][0], before.column.plant.lai)
    np.testing.assert_array_equal(z["veget"][0], before.column.plant.veget)
    daily_labels.validate(z, segment.end_clock, before.column)
    closure = compact_run.audit(pkg.flatten(daily), before.column, result.column, 0, year)
    entering = {k: float(getattr(before.column.fast, k)) for k in ("humrel", "qsurf")}
    last = raw.validate(portable.codec(witness.DATA), z, n, entering)
    for k, v in last.items():
        np.testing.assert_array_equal(v, getattr(result.column.fast, k))
    balance = witness.balance(z, extra, start["site"], before.column, segment)
    leaf = z["carbon"][:, 0]
    return dict(
        year=year,
        controls=controls,
        exact=all(v["bits_different"] == 0 for v in controls.values()),
        initial=records.tree_signature(original),
        final=records.tree_signature(expected),
        first=int(z["clock"][0] - 47),
        last=int(z["clock"][-1]),
        tiny=int(((leaf > 0) & (leaf < 1e-8)).sum()),
        absent=int((leaf == 0).sum()),
        no_area=int((z["veget"] == 0).sum()),
        nonzero_gpp=int((z["obs"][:, 0] != 0).sum()),
        inlet_leaf=float(before.column.plant.carbon[0]),
        end_leaf=float(leaf[-1]),
        end_root=float(z["carbon"][-1, 5]),
        end_live=float(z["carbon.live_carbon"][-1]),
        zero_seed=True,
        closure=closure["closure"],
        balance=balance,
        schema=True,
        registered=False,
    )


def replay(home, log, start, days, prototype):
    verify(log["input"]["role"] == "train" and log["input"]["group"] == "leaf" and not log["release"], "scope")
    history = records.load(home, log, "history")
    ends = records.load(home, log, "dec")
    requested = select(history["carbon"][:, 0], pilot=log["scope"] == "pilot")
    log["late"] = {}
    for year, triggers in requested.items():
        report = year_check(home, log, start, days, history, ends, prototype, year)
        report["triggers"] = triggers
        log["late"][str(year)] = report
        print("continuation", log["key"], year, triggers, report["exact"], flush=True)

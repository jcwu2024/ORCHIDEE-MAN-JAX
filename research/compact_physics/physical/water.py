"""Disposition of finite water warnings without altering a single flux or carry.

The solver always runs all native/finite/linear-system checks. Only a
year whose warnings have recognized source actions may seed the next.
See explicitsnow_gone 1330-1364 and hydrol_soil 5959-6053.
"""

from functools import partial
from unittest.mock import patch

import jax
import numpy as np

from research.monthly_coarse_graining import compact_run, multisoil_physical
from research.monthly_coarse_graining.delivery_capture import verify

from .. import phase_scan
from ..global_validation.routes import when
from ..renewal import annual, events, records, snow_loss
from ..source_water import bottom, contract, guard, ledger, trial


def explain(x, table):
    """Use the actual step, no site, calendar, previous decision or label."""
    limit = contract.LIMIT
    soil, snow, both = (float(x[k]) for k in contract.CHANNELS)
    verify(all(np.isfinite(v).all() for v in x.values()), "nonfinite observation")
    verify(abs(both - (soil + x["canopy_balance"] + snow)) < 1e-12, "combined water ledger")
    verify(abs(both) >= limit and abs(x["canopy_balance"]) < limit, "unrecognized combined event")
    if snow <= -limit and abs(soil) < limit:
        # Only the previously witnessed fresh, disappearing, zero-melt branch.
        tap = {k[5:]: v for k, v in x.items() if k.startswith("gone_")}
        loss = snow_loss.gone_read(dict(tap, snow_balance=snow))
        verify(
            loss["tiny"]
            and loss["before"] > 0
            and loss["after"] == tap["out_snowmelt"] == x["melt"] == x["previous_snow"] == x["snow_mass"] == 0
            and not np.any(tap["out_snowliq"])
            and x["vevapsno"] == 0
            and abs(x["snowfall"] + snow) < 1e-12
            and abs(loss["unexplained"]) < 1e-12,
            "not the observed thin-snow removal",
        )
        return "thin_snow"
    verify(soil >= limit and abs(snow) < limit, "unexplained water event")
    j = int(x["bin"][-1])
    a, b = float(x["a"]), float(x["b"])
    verify(
        j in (2, 50)
        and table["root_k"][0, -1] == 1
        and a == table["a_lin"][j - 1, -1, 0]
        and b == table["b_lin"][j - 1, -1, 0]
        and not np.any(x["ice"])
        and x["liquid"][-1] == x["mc"][-1]
        and x["check_tr"] > x["init_drain"] >= 0
        and x["correction"] == -x["init_drain"]
        and x["corrected"] == x["drainage"] == 0,
        "unsupported drainage correction",
    )
    geo = bottom.geometry(x["mcr"], x["mcs"], x["mc"][-1], x["tri"][-1], a, b, j)
    verify(
        geo["crossed"]
        and geo["implicit_mm"] < 0
        and abs(geo["linear_in_mm"] - x["init_drain"]) < 1e-12
        and abs(geo["implicit_mm"] + soil) < 1e-11
        and abs(x["check_tr"] - x["init_drain"] - soil) < 1e-11,
        "unexplained implicit bottom flux",
    )
    return "mineral_bin_" + str(j)


def snow_evidence(start, days, year, prev, expected, end, policy):
    """Isolated, non-advancing observer of the pre-removal depth, only on a snow exception.

    The one-process audit compiles separately. Reuse the already checked
    observer from the nine-site audit. Its arrays can never feed the model.
    """
    lo = max(1, (year - 1961) * 365)
    seg = annual.frame(days, lo, (year - 1960) * 365)
    site = start["site"]
    fn = partial(events.solve, mode="events", water_audit=policy)
    args = jax.device_put((site, prev, start["params"], seg))
    if int(site.heat.njsc[0]) == 2:
        fn = multisoil_physical.bind2(fn)
    with patch.object(contract, "observations", guard.extended), patch.object(phase_scan, "interval", snow_loss.probe):
        exe, build = compact_run.compile_checked(fn, *args)
    (z, out), timing = compact_run.execute(exe, *args)
    actual = jax.device_get(out)
    extra = actual[4]
    obs = {k: v for k, v in extra["system"].items() if k.startswith("gone_")}
    extra["system"] = {k: v for k, v in extra["system"].items() if k not in obs}

    def compare(q, part):
        return dict(final=q, daily=part[0], edge=part[1], stats=part[2], water=part[3], extra=part[4])

    delta = annual.compare(compare(z, actual), compare(end, expected))
    verify(delta["bits_different"] == 0, "snow observer changed trajectory")
    return obs, dict(build=build, timing=timing, control=delta)


class Monitor(trial.Trial):
    """Host-side classification before accepting an annual exit. Strict by default."""

    def __init__(self, home, deck, start, days, *, source=False):
        super().__init__(deck, source=source)
        self.home, self.start, self.days = home, start, days
        self.table = trial.tables(start["site"])
        self.mechanisms = []

    def failure(self, msg, part, previous):
        if not self.policy.source:
            return annual.diagnose(msg, part, previous)
        return super().failure(msg, part, previous)

    def review(self, year, part, prev, end, daily, stats, extra, log):
        begin = 1 + (year - 1961) * 17520
        bits = stats["bits"]
        sys = extra["system"]
        log.setdefault("infiltration", {})[str(year)] = guard.bounds(sys["infilt_tot"], sys["flux_infilt"])
        bad = ledger.warnings(extra["balances"], bits)
        if bad.any():
            rows = trial.select(extra, bits, begin)
            k = int(rows["clock"][0])
            try:
                verify(self.policy.source, "unexpected strict continuation")
                if np.any(abs(rows["snow_balance"]) >= contract.LIMIT):
                    verify(not (year == 1961 and k <= 48), "unverified cold-day snow event")
                    tap, proof = snow_evidence(self.start, self.days, year, prev, part, end, self.policy)
                    log.setdefault("snow_proof", {})[str(year)] = proof
                    mask = bad[1:] if year == 1961 else bad
                    rows.update({name: v[mask] for name, v in tap.items()})
                    records.save(self.home, log, "gone-" + str(year), {name: rows[name] for name in tap})
                for i, clock in enumerate(rows["clock"]):
                    k = int(clock)
                    mode = explain({name: v[i] for name, v in rows.items()}, self.table)
                    self.mechanisms.append(dict(k=k, reason=mode))
            except (AssertionError, ValueError, KeyError, FloatingPointError) as exc:
                records.save(self.home, log, "unrecognized", rows)
                return dict(
                    unsupported_water=dict(
                        lo=begin, hi=begin + 17519, k=k, reason="unrecognized_water", message=str(exc), **when(k)
                    )
                )
        return super().review(year, part, prev, end, daily, stats, extra, log)

    def finish(self, home, log, fields, first, end, amount):
        if self.systems:
            records.save(home, log, "tables", self.table)
        result = super().finish(home, log, fields, first, end, amount)
        log["water_events"] = [e for e in self.mechanisms if e["k"] <= result["last_clock"]]
        verify(log["audit"]["warnings"] == len(log["water_events"]), "water vote count")
        return result

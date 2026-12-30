"""Paper water experiment. The only advancing state belongs to the source-mode arm."""

import jax
import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, multisoil_control
from research.monthly_coarse_graining.delivery_capture import verify

from ..renewal import annual, records
from . import contract, ledger


def tables(site):
    wt = site.water
    tab = wt.tables
    verify(int(tab.imin) == 1 and int(tab.imax) == 51, "CWRR bins")
    return dict(
        dz=wt.dz,
        root_k=wt.root_k,
        njsc=site.heat.njsc,
        **{k: getattr(tab, k) for k in ("a_lin", "b_lin", "d_lin", "k_lin")},
    )


def compare_prefix(reference, actual, count):
    """Compare only valid days, pre-trigger half-hours and the inlet to that one step."""
    verify(0 < count <= len(actual[0].clock) * 48, "prefix")
    day, step = divmod(count - 1, 48)

    def before(x):
        return np.asarray(x)[:day]

    def row(x):
        return np.asarray(x)[day]

    def read(part):
        extra = part[4]
        verify(int(extra["selected"][day]) == step + 1, "wrong diagnostic phase")
        fields = dict(inlet=jax.tree.map(row, extra["before"]))
        if day:
            fields.update(daily=jax.tree.map(before, part[0]), edge=jax.tree.map(before, part[1]))
        sliced = {k: v for k, v in extra.items() if k not in ("selected", "before")}
        fields["steps"] = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:])[:count], sliced)
        return fields

    a, b = read(reference), read(actual)
    return dict(
        before=annual.compare(a["inlet"], b["inlet"]),
        through=annual.compare(a, b),
        inlet_hash=records.tree_signature(pkg.flatten(b["inlet"])),
        prior_complete_days=day,
        observed_steps=count,
    )


def first_comparison(start, state, segment, result, log, deck, original, *, vanilla=False):
    """Re-evaluate from the identical December. Never return a strict exit state."""
    k = original["exit"]["k"]
    result_clock = int(result[0].clock[0])
    count = k - result_clock + 48
    verify(int(state.clock) + 48 == result_clock and int(segment.end_clock[0]) == result_clock, "prefix origin")
    comparison = dict(k=k, december=records.tree_signature(pkg.flatten(state)))
    policies = [("observed", contract.PaperWater(deck, source=False))]
    if vanilla:
        policies.append(("default", None))
    for mode, policy in policies:
        msg, _, ref = annual.kernel(start["site"], state, start["params"], segment, log, water_audit=policy)
        verify(msg is not None, "strict violation missing")
        error = annual.diagnose(msg, ref, state)
        verify(error["k"] == k and error["reason"] == original["exit"]["reason"], "strict trigger")
        receipt = multisoil_control.delta(original["exit"]["terms"], error["terms"])
        source_receipt = multisoil_control.delta(
            original["exit"]["terms"], {name: annual.scalar(x[(count - 1) // 48]) for name, x in result[3].items()}
        )
        delta = dict(old_terms=receipt, source_terms=source_receipt, message=msg)
        if policy is not None:
            delta.update(compare_prefix(ref, result, count))
        comparison[mode] = delta
    return comparison


def select(extra, bits, begin):
    """Return all offending rows, retaining the sign of every component."""
    mask = ledger.warnings(extra["balances"], bits)
    verify(mask.shape == extra["system"]["defect"].shape, "solve audit shape")
    values = dict(
        clock=np.flatnonzero(mask) + begin,
        **{k: v[mask] for group in ("balances", "system", "terms") for k, v in extra[group].items()},
        snowfall=extra["snowfall"][mask],
    )
    verify(all(np.isfinite(v).all() for v in values.values()), "invalid diagnostic values")
    return values


class Trial:
    def __init__(self, deck, old=None, *, source=True):
        self.deck = deck
        self.policy = contract.PaperWater(deck, source=source)
        self.old = old
        self.year = old["through"] + 1 if old is not None else None
        self.recheck = {self.year, self.year + 1} if self.year is not None else set()
        self.water = []
        self.bits = []
        self.systems = []
        self.inlet = None

    @staticmethod
    def failure(msg, part, previous=None):
        # A water warning can precede a real error. Do not mistake it for the cause.
        clocks = np.asarray(part[0].clock)
        return dict(message=msg, reason="fatal_check", k=None, lo=int(clocks[0]) - 47, hi=int(clocks[-1]))

    def review(self, year, part, prev, end, daily, stats, extra, log):
        fields = pkg.flatten(part[0])
        if fields["ledger.soil"].max() >= contract.LIMIT:
            check = ledger.physical(fields, prev.column, end.column)
        else:
            check = compact_run.audit(fields, prev.column, end.column, int(year == 1961), year)
        raw = extra["balances"]
        begin = 1 + (year - 1961) * 17520
        bits = stats["bits"]
        verify(bits.shape == (365, 48), "annual half-hour scope")
        report = ledger.describe_all(raw, bits, begin)
        for key, peak in (
            ("soil_balance", daily.ledger.soil),
            ("snow_balance", stats["snow_error"]),
            ("combined_balance", stats["water_peak"]),
        ):
            np.testing.assert_array_equal(abs(raw[key]).max(axis=1), peak)
        report["solve_defect"] = float(extra["system"]["defect"].max())
        verify(report["solve_defect"] < contract.LIMIT, "linear solve")
        log.setdefault("annual_water", {})[str(year)] = report
        self.water.append(raw)
        self.bits.append(bits)
        if report["warnings"]:
            rows = select(extra, bits, begin)
            self.systems.append(rows)
            if self.inlet is None:
                day = int((rows["clock"][0] - begin) // 48)
                self.inlet = pkg.flatten(jax.tree.map(lambda a: a[day], extra["before"]))
                print("first warning", log["key"], year, report["first"], report["warnings"], flush=True)
        return check

    def restart(self, start, copy, segment, part, rerun, year, log):
        delta = annual.compare(dict(water=part[3], extra=part[4]), dict(water=rerun[3], extra=rerun[4]))
        verify(delta["bits_different"] == 0, "restart changed raw water record")
        log.setdefault("water_restarts", {})[str(year - 1)] = delta
        if year == self.year:
            # An unexpected comparison failure cannot change the source-mode trajectory.
            try:
                log["strict_replay"] = first_comparison(start, copy, segment, part, log, self.deck, self.old)
            except (ValueError, AssertionError) as exc:
                log["strict_replay_error"] = str(exc)

    def finish(self, home, log, fields, first, end, amount):
        raw = records.save(
            home, log, "water", {k: np.concatenate([r[k] for r in self.water]) for k in contract.CHANNELS}
        )
        log["audit"] = ledger.describe_all(raw, np.concatenate(self.bits))
        if self.systems:
            records.save(
                home, log, "events", {k: np.concatenate([s[k] for s in self.systems]) for k in self.systems[0]}
            )
            records.save(home, log, "inlet", self.inlet)
        verify(log["restarts"].keys() == log.get("water_restarts", {}).keys(), "restart pairing")
        if log["audit"]["soil_balance"]["count"]:
            return ledger.closure(fields, first, end, amount)
        return cold.audit("physical", fields, first, end, amount)

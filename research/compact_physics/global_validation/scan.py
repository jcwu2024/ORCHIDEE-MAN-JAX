"""Unmodified 1+364+49x365 scans. Memoize compiled functions, never initial states or trajectories."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from research.monthly_coarse_graining import compact_carbon as carbon
from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_physical as physical
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import domain, phase_scan
from .. import phase_long as base
from ..atlas import forward
from ..supply import stream
from . import routes

_POOL = {}


def scalar(x):
    return float(x) if np.isfinite(x) else str(x)


def diagnose(daily, edge, previous, message):
    """First observed daily excess, explicitly bounded in time. No half-hour inferred from a peak."""
    a = {
        "clock": np.asarray(daily.clock),
        "obs": np.asarray(daily.obs),
        "carbon.valid": np.asarray(daily.carbon.valid),
        "carbon.balance": np.asarray(daily.carbon.balance),
    }
    for field in ("soil", "canopy", "evaporation", "energy", "heat_min"):
        a["ledger." + field] = np.asarray(getattr(daily.ledger, field))
    single = a["clock"].ndim == 0
    if single:
        a = {k: v[None] for k, v in a.items()}
    clocks = a["clock"]
    c = np.atleast_2d(np.asarray(edge["carbon"]))
    findings = []
    for field in ("soil", "canopy", "evaporation", "energy", "heat_min"):
        v = a["ledger." + field]
        mask = v <= 273.15 if field == "heat_min" else v >= (1e-7 if field == "energy" else 1e-8)
        times = np.flatnonzero(mask | ~np.isfinite(v))
        if len(times):
            d = int(times[0])
            k = int(clocks[d])
            findings.append(
                dict(
                    reason=("soil_at_or_below_zero" if field == "heat_min" else field + "_balance"),
                    from_k=k - 47,
                    to_k=k,
                    year=routes.when(k)["year"],
                    day=routes.when(k)["day"],
                    value=scalar(v[d]),
                )
            )
    bad = np.flatnonzero(~a["carbon.valid"] | ~(np.abs(a["carbon.balance"]) < 1e-8))
    if len(bad):
        d = int(bad[0])
        k = int(clocks[d])
        before = c[d - 1] if d else np.asarray(previous)
        name = "carbon_transition"
        if before[0] > carbon.FLOOR and 0 < c[d, 0] <= carbon.FLOOR:
            name = "leaf_floor"
        elif not np.isfinite(c[d]).all():
            name = "carbon_nonfinite"
        elif c[d].min() < 0:
            name = "negative_pool"
        elif abs(a["carbon.balance"][d]) >= 1e-8:
            name = "carbon_balance"
        findings.append(
            dict(
                reason=name,
                **routes.when(k),
                from_k=k,
                to_k=k,
                leaf=scalar(c[d, 0]),
                prior_leaf=scalar(before[0]),
                minimum_pool=scalar(c[d].min()),
                min_index=int(np.argmin(c[d])),
                gpp=scalar(a["obs"][d, 0]),
                valid=bool(a["carbon.valid"][d]),
                balance=scalar(a["carbon.balance"][d]),
            )
        )
    return dict(
        check=message,
        from_k=int(clocks[0]) - 47,
        to_k=int(clocks[-1]),
        observed=sorted(findings, key=lambda x: x["from_k"]),
    )


class Cache(physical.Kernels):
    """Rank-local reuse of the exact AOT, keyed by water dispatch, label mode and scan length."""

    def __call__(self, key, fn, args):
        physical.check_texture(args[0], self.cls)
        first = key == "first"
        trace = self.report["labels"]
        verify(
            fn.func is (phase_scan.first if first else phase_scan.integrate)
            and fn.keywords == dict(labels=trace)
            and (first or key in ("364", "365")),
            "scan specialization",
        )
        cache = (self.cls == 2, trace, key)
        if cache not in _POOL:
            _POOL[cache], self.report["builds"][key] = compact_run.compile_checked(
                physical.bind2(fn) if self.cls == 2 else fn, *args
            )
        exe = _POOL[cache]
        (err, out), cost = compact_run.measured(lambda: jax.block_until_ready(exe(*args)))
        self.report["calls"].append(dict(kernel=key, clock=int(out[0].clock), **cost))
        if err.get() is not None:
            daily, _, edges, _, _ = out[1]
            self.report["evidence"] = diagnose(
                jax.device_get(daily), jax.device_get(edges), args[1].column.plant.carbon, err.get()
            )
        err.throw()
        return out


def cause(r):
    for mode, row in r.get("runs", {}).items():
        if "evidence" in row:
            e = row["evidence"]
            observed = e["observed"]
            if observed and any(x in e["check"] for x in ("invalid carbon transition", "water or energy imbalance")):
                return dict(mode=mode, **observed[0])
            return dict(mode=mode, reason="checked_kernel_exit", from_k=e["from_k"], to_k=e["to_k"], check=e["check"])
    return None


def thermal_event(exc):
    e = dataclasses.asdict(exc.event)
    t = e["details"]
    if e["clock"] is not None:
        return dict(reason=e["reason"], **routes.when(e["clock"]), details=t)
    end = (t["year"] - 1961) * 17520 + 48 * t["day"]
    return dict(reason=e["reason"], year=t["year"], day=t["day"], from_k=end - 47, to_k=end, details=t)


def run(home, r, start, days, n):
    verify(n in (2, 50), "span")
    r.update(stage="scan", first_clock=1, runs={})
    case = SimpleNamespace(weather=dict(njsc=r["njsc"], seed_gC=r["seed_gC"]))
    begin = stream.timer()
    try:
        with patch.object(physical, "Kernels", Cache):
            if n == 50:
                base.produce(home, r, case, start, days)
            else:
                days = jax.tree.map(lambda x: x[:730], days)
                for mode in ("plain", "labels"):
                    row = r["runs"][mode] = dict(njsc=r["njsc"], amount=r["seed_gC"])
                    stream.annual(home / mode, start, days, n, mode, row, None)
                r["control"] = stream.compare(home, r["runs"], n)
    except domain.OutOfDomain as exc:
        r["stop"] = thermal_event(exc)
        raise
    r.update(integrations=store.elapsed(begin), stage="audit")
    for mode, row in r["runs"].items():
        verify(
            [v["clock"] for v in row["calls"]] == [48] + list(range(17520, n * 17520 + 1, 17520))
            and [v["kernel"] for v in row["calls"]] == ["first", "364"] + ["365"] * (n - 1)
            and row["labels"] == (mode == "labels")
            and row["audit"]["last_clock"] == 17520 * n,
            "integration coverage",
        )
        row["timing"] = stream.duration(row)
    verify(
        r["control"]["bits_different"] == 0
        and r["control"]["passed"]
        and (n == 2 or r["control"]["values"] == 3275529),
        "instrumentation effect",
    )
    r.update(last_clock=17520 * n)
    if n == 50:
        r["signed"] = forward.signed(home, r, start, days)
        verify(r["signed"]["passed"] and r["signed"]["days"] == 18250, "signed carbon")
    else:
        block = base.read(home / "labels", r["runs"]["labels"], "labels-1962")
        r["signed"] = stream.signed(block, start, days)
    return diagnostics(home, r, n)


def diagnostics(home, r, n):
    """Keep the physical series and extrema. Half-hour supervision is transient and never exported."""
    subdaily = []
    row = r["runs"]["labels"]
    for y in [1962] if n == 2 else store.ENDS:
        z = base.read(home / "labels", row, "labels-" + str(y))
        verify(len(z) == 54, "observation count")
        subdaily.append(
            dict(
                leaf=z["carbon"][:, 0],
                root=z["carbon"][:, 5],
                veget=z["veget"],
                minimum_humrel=z["humrel"].min(1),
                maximum_humrel=z["humrel"].max(1),
                no_supply=(z["humrel"] <= 1e-8).sum(1),
                assimilating=z["active"].sum(1),
                negative_intervals=(z["gpp"] < 0).sum(1),
                transpir_sum=z["transpir"].sum(1),
                minimum_surface_K=z["temp_sol"].min(1),
                max_gs=z["gsmean"].max(1),
            )
        )
    obs = base.combine(subdaily)
    plain = r["runs"]["plain"]
    a = base.read(home / "plain", plain, "daily")
    rates = a["obs"]
    gpp = rates[:, 0]
    low = a["ledger.heat_min"]
    verify(len(gpp) == 365 * n and all(b.shape == gpp.shape for b in obs.values()), "daily scope")
    end = rates[364::365, 2:4]
    dry = a["ledger.water_available"] == 0
    roots = a["ledger.active_roots"]
    years = list(plain["years"].values())
    r["metrics"] = dict(
        endpoints=end.tolist(),
        season_totals=rates[:, [0, 1, 4, 5]].reshape(n, 365, 4).sum(1).tolist(),
        negative_days=int((gpp < 0).sum()),
        first_negative=int(np.argmax(gpp < 0) + 1) if (gpp < 0).any() else None,
        min_gpp=scalar(gpp.min()),
        zero_days=int((gpp == 0).sum()),
        first_zero_after_establishment=int(np.argmax(gpp[1:] == 0) + 2) if (gpp[1:] == 0).any() else None,
        min_leaf=scalar(obs["leaf"].min()),
        min_root=scalar(obs["root"].min()),
        min_soil_K=scalar(low.min()),
        min_surface_K=scalar(obs["minimum_surface_K"].min()),
        dry_days=int(dry.sum()),
        dry_flips=int((dry[1:] != dry[:-1]).sum()),
        inactive_roots=int((roots == 0).sum()),
        min_active=int(roots.min()),
        root_switches=int((roots[1:] != roots[:-1]).sum()),
        zero_supply_intervals=int(obs["no_supply"].sum()),
        closure={k: max(x["closure"][k] for x in years) for k in years[0]["closure"]},
        **{k: sum(x["summary"][k] for x in years) for k in ("thermal_steps", "hydro_steps", "surface_steps")},
    )
    return obs

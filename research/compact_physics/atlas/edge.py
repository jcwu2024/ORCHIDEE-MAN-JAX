"""Measure the first cold exclusion, never a new domain or a state to resume."""

from functools import partial

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment, phase_long
from . import census, native, screen, source

PLAN = "ac5382f89b95a433e3e7a26f9bfe04bb59d5b693de18adddfecd326a120d0582"
SITE = "249.0-115.0"
FIELDS = "temperature bare_temperature frozen liquid moisture roots us growth gpp humrel qsurf pcapa_en soilflx soilcap surface stempdiag shumdiag".split()


def plan(root):
    src = source.checked(root / source.OUT / "provenance/cold-scope.json", PLAN)
    verify(src["snapshot"] == source.PIN and src["full_check"] == SITE and src["limit_clock"] == 18483, "cold study")
    return src


def marker(data):
    """Use the actual two profiles and newly written water ice, not just air or surface."""
    at = data["clock"]
    pft, bare = data["temperature"], data["bare_temperature"]
    verify(
        pft.shape == bare.shape == (len(at), 32)
        and np.array_equal(np.diff(at), np.ones(len(at) - 1))
        and data["frozen"].shape == (len(at), 11),
        "incomplete measures",
    )

    def first(mask):
        idx = np.flatnonzero(mask)
        return int(at[idx[0]]) if len(idx) else None

    t = min(pft[-1].min(), bare[-1].min())
    gap = data["moisture"][-1] - data["liquid"][-1]
    return dict(
        clock=int(at[-1]),
        temp_K=float(t),
        pft14_K=float(pft[-1].min()),
        bare_K=float(bare[-1].min()),
        pft14_first=first(pft.min(1) <= 273.15),
        bare_first=first(bare.min(1) <= 273.15),
        pft14_layers=(np.flatnonzero(pft[-1] <= 273.15) + 1).tolist(),
        bare_layers=(np.flatnonzero(bare[-1] <= 273.15) + 1).tolist(),
        frozen_now=float(data["frozen"][-1].max()),
        gap_now=float(gap.max()),
        surface_K=float(data["surface"][-1]),
        air_K=float(data["temp_air"][-1]),
        window_ice_first=first(data["frozen"].max(1) > 0),
        window_peak_ice=float(data["frozen"].max()),
    )


def capture(folder, report, case, met, offset, k, prior, fields, traced, detail):
    # Two preceding days and the steps up to and including the first out-of-envelope value.
    j = k // 48
    verify(j >= 2 and offset == len(prior) * 365 and 365 <= offset <= 4 * 365, "initial five-year probe")
    lo = (j - 2) * 48
    clock = offset * 48 + np.arange(lo + 1, k + 2)

    def cut(v):
        return v.reshape(-1, *v.shape[2:])[lo : k + 1]

    a = {key: v[:j] for key, v in fields.items()}
    b = {key: v[:j] for key, v in pkg.flatten(traced).items()}
    baseline = control.delta(a, b)
    verify(not baseline["bits_different"], "observation changed the accepted days")
    verify((a["ledger.heat_min"] > 273.15).all(), "earlier rejected day")
    weather = met.air.temp_air[offset : offset + 365]
    trace = {name: cut(detail["mc" if name == "moisture" else name]) for name in FIELDS}
    trace.update(
        clock=clock,
        temp_air=cut(weather),
        entering=cut(detail["entering"]),
        thermal_ice=cut(detail["thermal_ice"]),
        supp=cut(detail["supp"]),
    )
    for key in ("snow", "flood"):
        np.testing.assert_array_equal(cut(detail[key]), 0)
    obs = marker(trace)
    verify(
        min(x for x in [obs["pft14_first"], obs["bare_first"]] if x is not None) == obs["clock"],
        "different cold crossing",
    )
    # Never publish a partial day's aggregate or a suffix. Keep only days before the failed day.
    previous = phase_long.combine([*prior, a])
    ledger = cold.ledger(previous, case.weather["seed_gC"])
    verify(len(ledger) == j + offset and previous["clock"][-1] == 48 * (j + offset), "prefix dates")
    report.update(
        **obs,
        control=baseline,
        year=1961 + offset // 365,
        day=j + 1,
        step=k % 48 + 1,
        max_entering_at_exit=float(trace["entering"][-1].max()),
        pft14_thermal_at_exit=float(trace["thermal_ice"][-1].max()),
        pft14_latent_at_exit=float(trace["supp"][-1].max()),
        observations=store.saved(folder / (case.site + ".npz"), dict(**trace, days=ledger)),
    )


def run(args, record):
    db = source.Snapshot(args.root, record)
    proof = plan(args.root)
    record.update(plan=PLAN, sites={}, diagnostic=True, usable_for_restart=False, builds={})
    cache = {}
    for s, src in proof["selection"].items():
        key, pin = src["screen"]
        base = store.sealed(args.root / source.OUT / key, pin)[0]
        prev = base["sites"][s]
        case = source.Input(db, s)
        verify(
            s in db.failed
            and base["snapshot"] == source.PIN
            and base["diagnostic"]
            and not base["usable_for_restart"]
            and base["runtime"] == record["runtime"]
            and prev["input"] == src["input"] == case.pins["input"]
            and prev["event"]["reason"] == "soil_at_or_below_zero"
            and all(
                base["sources"][k] == record["sources"][k]
                for k in ("phase_scan.py", "transition.py", "phase_long.py", "domain.py")
            ),
            "original cold exclusion",
        )
        report = record["sites"][s] = dict(identity=case.identity, source=src, room=native.budget())
        met, weather = case.forcing(days=True)
        measure = partial(capture, args.output, report, case, met)
        log = {}
        screen.station(case, case.start, met, log, cache, record["builds"], paired=False, cold_observer=measure)
        verify(
            all(log[k] == prev[k] for k in ("identity", "input", "through", "event", "legacy", "years", "material"))
            and weather == prev["forcing"]
            and report["clock"] == src["clock"]
            and report["temp_K"] == src["K"],
            "failed to reproduce original rejection",
        )
        print(s, report["clock"], report["pft14_K"], report["bare_K"], report["frozen_now"], flush=True)
        del measure, met, case
    rows = [
        dict(
            site=s, **{k: v for k, v in x.items() if k not in ("identity", "source", "room", "observations", "control")}
        )
        for s, x in record["sites"].items()
    ]
    census.write(args.output / "boundary.tsv", rows)
    record["table"] = sha((args.output / "boundary.tsv").read_bytes())
    db.finish()


if __name__ == "__main__":
    experiment.execute(run)

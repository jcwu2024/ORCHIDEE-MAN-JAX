"""First observed hydrological ice after the 253 thermal-only legacy rejection."""

from unittest.mock import patch

import jax
import numpy as np

from research.monthly_coarse_graining import compact_run
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_scan, sand_native, transition
from . import binding, inlet, journal, source, trace

SITE = "253.0-111.0"
PLAN = "136e4e4a60e8a921354f760efddf39583d054a114a8c9422649027668bef3a20"
FIELDS = (
    "old_mc old_liquid old_roots old_us plant_lai plant_vcmax "
    "moisture liquid frozen roots us humrel growth exit_humrel qsurf exit_qsurf transpir wet bare sink "
    "bottom runoff temperature bare_temperature surface soilflx soilcap pcapa_en shumdiag stempdiag gpp"
).split()


def transfers(data):
    """Resets are outside this interval. Compare writes with next reads inside either engine."""
    names = [
        ("liquid", "old_liquid"),
        ("moisture", "old_mc"),
        ("roots", "old_roots"),
        ("us", "old_us"),
        ("exit_humrel", "humrel"),
        ("exit_qsurf", "qsurf"),
    ]
    write = {w: data[w][:-1] for w, _ in names}
    read = {w: data[r][1:] for w, r in names}
    verify(all(x.shape[0] == len(data["clock"]) - 1 for x in read.values()), "transfer span")
    return control.delta(write, read)


def reconstruct(site, ptn, old, total):
    """hydrol_soil 5673–5684, 6316–6327, 6884–6897. Replay a measured state, without feedback."""
    ice, temp = jax.vmap(transition.entering, (None, 0, 0))(site, ptn, old)
    rate = transition.water._threshold(transition.hy.USDA_MCR, site.heat.njsc, total.dtype)
    liquid = transition.hy.hydrol_mc_to_mcl(total, ice, rate)
    post = jax.vmap(transition.refresh, (None, 0, 0))(site, temp, total)
    return dict(entering=ice, liquid=liquid, frozen=post)


def measured(site, fields):
    args = jax.device_put((site, fields["thermal_ptn"], fields["old_mc"], fields["moisture"]))
    exe, build = compact_run.compile_checked(reconstruct, *args)
    out, run = compact_run.execute(exe, *args)
    result = jax.device_get(out)
    ordinary = {k: fields[k] for k in result if k in fields}
    compare = pairs.state_score(ordinary, {k: result[k] for k in ordinary})
    enter = result["entering"]
    total = fields["moisture"]
    gap = total - fields["liquid"]
    observed = journal.times(fields)
    return dict(
        build=build,
        call=run,
        computed_inlet_clocks=fields["clock"][enter.max(axis=1) > 0].tolist(),
        max_computed_inlet=float(enter.max()),
        max_liquid_shortfall=float(gap.max()),
        liquid_shortfall_clocks=fields["clock"][gap.max(axis=1) > 0].tolist(),
        replay=compare,
        observed=observed,
        handoff=transfers(fields),
    )


def run(args, record):
    """Full JAX day-one restart and Compact December restart, both from their own 50-year runs."""
    plan = source.checked(args.root / source.OUT / "provenance" / "phase-follow.json", PLAN)
    case = binding.Bound(args.root, args.case, args.candidate)
    case.annotate(record)
    home, data = binding.sealed(args.root, plan["forward"], "forward", SITE)
    year = plan["year"]
    lo, n = plan["days"]
    verify(
        plan["site"] == case.site == SITE
        and plan["snapshot"] == source.PIN
        and plan["identity"] == data["identity"] == case.identity
        and plan["forward"] == list(journal.PINS[SITE])
        and not data["control"]["bits_different"]
        and data["usda"] == 3
        and plan["expected"] == data["runs"]["plain"]["years"][str(year)]["summary"]
        and (year, lo, n) == (1974, 37, 42),
        "changed phase follow-up",
    )
    for key in ("phase_scan.py", "transition.py"):
        verify(data["sources"][key] == record["sources"][key], "different Compact physics")
    record.update(
        site=SITE,
        identity=case.identity,
        plan=PLAN,
        year=year,
        days=[lo, n],
        native=args.candidate,
        forward=plan["forward"],
        diagnostic=True,
        usable_for_restart=False,
    )
    reference = case.full()
    _, weather = case.inputs(2010)
    cfg, ctx, first, annual, _ = sand_native.boundary(args.root, case, year)
    record["first"] = annual["first_sha"]
    offset = (year - 1961) * 365
    span = ((offset + lo - 1) * 48 + 1, (offset + n) * 48)
    raw = trace.blocks(record, cfg, ctx, first, year, span, expected=weather, inlets=True)
    record["native_control"] = control.delta(
        dict(days=reference.days[offset + 1 : offset + 1 + record["count"]]), dict(days=raw["days"])
    )
    verify(
        not record["native_control"]["bits_different"]
        and not raw["snow"].any()
        and not raw["snowdz"].any()
        and not raw["exit_snowdz"].any(),
        "native replay or snow",
    )
    del weather, first, ctx
    record["reference_fields"] = store.saved(args.output / "trace.npz", raw)
    with patch.object(phase_scan, "interval", inlet.compact(phase_scan.interval)):
        _, daily, _, _, observed = journal.observed(case, home, data, year, lo - 1, n, record)
    np.testing.assert_array_equal(observed["clock"], raw["clock"])
    record["candidate_fields"] = store.saved(args.output / "compact.npz", observed)
    verify(
        not record["daily"]["bits_different"] and not record["half"]["bits_different"],
        "Compact observer changed outputs",
    )
    a, b = ({k: d[k] for k in FIELDS} for d in (raw, observed))
    ref = measured(case.start["site"], raw)
    compact = measured(case.start["site"], observed)
    match = {k: ref["observed"][k] == compact["observed"][k] for k in ("thermal", "hydro", "negative")}
    count = {k: len(compact["observed"][k]) for k in ("thermal", "hydro")}
    verify(all(count[k] == plan["expected"][k + "_steps"] for k in count), "window misses observed phase")
    record.update(
        half_hour=pairs.state_score(a, b),
        day=pairs.state_score(dict(obs=raw["days"][lo - 2 : n - 1, :6]), dict(obs=daily.obs[lo - 1 : n])),
        full_checks=ref,
        compact_checks=compact,
        clocks_match=match,
    )
    print(SITE, year, match, count, record["half_hour"]["beyond"], ref["observed"]["peak_ice"], flush=True)
    case.db.finish()


if __name__ == "__main__":
    experiment.execute(run, cases=(SITE,), candidate=True)

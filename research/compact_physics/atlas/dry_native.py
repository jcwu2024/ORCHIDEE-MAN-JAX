"""Replay registered dry spells on each station's independent full-JAX trajectory."""

from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, sand_native
from . import binding, inlet, trace

WINDOWS = {
    ("247.0-113.0", 1964): (154, 165, (159, 160, 161, 164, 165)),
    ("273.0-101.0", 1982): (68, 96, (93, 94)),
    ("273.0-101.0", 1995): (65, 117, (70, 71, 77, 78, 110, 112, 116)),
    ("273.0-101.0", 1997): (55, 102, (60, 63, 101)),
    ("273.0-101.0", 2007): (32, 48, (36, 37, 47)),
}
SITES = sorted({s for s, _ in WINDOWS})
PREFIX = {("247.0-113.0", 1964): (26, 165, (28, 31, 133, 139, 159, 160, 161, 164, 165))}


def registered(site, year, first, last):
    """Allow only the declared clocks, preserving the original short-window reproduction."""
    for panels in (WINDOWS, PREFIX):
        window = panels.get((site, year))
        if window:
            lo, hi, _ = window
            begin = (year - 1961) * 17520
            if first == begin + (lo - 1) * 48 + 1 and last == begin + hi * 48:
                return window
    raise ValueError("unregistered half-hour window")


def run(args, record, *, panels=WINDOWS):
    year = args.year
    verify((args.case, year) in panels, "unregistered station-year")
    low, high, _ = panels[args.case, year]
    case = binding.Bound(args.root, args.case, args.candidate)
    case.annotate(record)
    native = case.full()
    _, weather = case.inputs(2010)
    y0 = (year - 1961) * 365
    cfg, ctx, first, annual, _ = sand_native.boundary(args.root, case, year)
    record.update(
        site=args.case,
        year=year,
        identity=case.identity,
        reference=args.candidate,
        first=annual["first_sha"],
        diagnostic=True,
    )
    span = ((y0 + low - 1) * 48 + 1, (y0 + high) * 48)
    fields = trace.blocks(record, cfg, ctx, first, year, span, expected=weather, inlets=True)
    record["control"] = control.delta(
        dict(days=native.days[y0 + 1 : y0 + 1 + record["count"]]), dict(days=fields["days"])
    )
    verify(
        not record["control"]["bits_different"] and not fields["snow"].any() and not fields["frozen"].any(),
        "native replay or phase",
    )
    inlet.warm(fields)
    record["trace"] = store.saved(args.output / "trace.npz", fields)
    case.db.finish()


if __name__ == "__main__":
    experiment.execute(run, cases=SITES, years=sorted({y for _, y in WINDOWS}), candidate=True)

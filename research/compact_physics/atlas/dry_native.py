"""Replay four isolated dry periods on the independent 273 full-JAX trajectory."""

from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, sand_native
from . import binding, trace

SITE = "273.0-101.0"
WINDOWS = {
    1982: (88, 96, (93, 94)),
    1995: (65, 117, (70, 71, 77, 78, 110, 112, 116)),
    1997: (55, 102, (60, 63, 101)),
    2007: (32, 48, (36, 37, 47)),
}


def run(args, record):
    year = args.year
    low, high, _ = WINDOWS[year]
    case = binding.Bound(args.root, args.case, args.candidate)
    case.annotate(record)
    native = case.full()
    _, weather = case.inputs(2010)
    y0 = (year - 1961) * 365
    cfg, ctx, first, annual, _ = sand_native.boundary(args.root, case, year)
    record.update(
        site=SITE,
        year=year,
        identity=case.identity,
        reference=args.candidate,
        first=annual["first_sha"],
        diagnostic=True,
    )
    span = ((y0 + low - 1) * 48 + 1, (y0 + high) * 48)
    fields = trace.blocks(record, cfg, ctx, first, year, span, expected=weather)
    record["control"] = control.delta(
        dict(days=native.days[y0 + 1 : y0 + 1 + record["count"]]), dict(days=fields["days"])
    )
    verify(
        not record["control"]["bits_different"] and not fields["snow"].any() and not fields["frozen"].any(),
        "native replay or phase",
    )
    record["trace"] = store.saved(args.output / "trace.npz", fields)
    case.db.finish()


if __name__ == "__main__":
    experiment.execute(run, cases=(SITE,), years=tuple(WINDOWS), candidate=True)

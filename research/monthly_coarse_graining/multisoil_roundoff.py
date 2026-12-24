"""Diagnostic only: change one boundary by one float64 neighbour per water layer.

1974 is the first failed year boundary in the sand pilot. Test both directions
on sand and the original USDA 2 control with no subsequent state replacement.
The target of all contrasts here is the compact control itself.
"""

import numpy as np

from . import compact_package as pkg
from . import compact_run
from . import multisoil_common as common
from . import multisoil_control as control
from . import multisoil_input as inputs
from . import multisoil_localize as localize
from . import multisoil_physical as physical
from .delivery_capture import verify

SOURCES = (*localize.SOURCES, "multisoil_roundoff")
START = 1974


def variants(snapshot):
    source = snapshot[localize.MC]
    verify(source.dtype == np.float64 and source.size == 11 and np.isfinite(source).all(), "11-layer water profile")
    return {
        "replay": snapshot,
        "minus_ulp": {**snapshot, localize.MC: np.nextafter(source, -np.inf)},
        "plus_ulp": {**snapshot, localize.MC: np.nextafter(source, np.inf)},
    }


def run(args, report):
    import jax

    from . import compact_model

    site = args.site
    verify(site in common.SITES and common.SITES[site] in (1, 2), "registered sand and control only")
    parent = args.output.parent
    match, pin = common.verified(parent / "pairs-02", site, "pairs")
    verify(match["full"] and match["trace_and_regression"], "completed baseline")
    start, weather, _, token = inputs.load(parent / "input-01", site, digest=match["inputs"])
    _, _, daily, states = physical.load(parent / "physical-02", site, token, pin=match["physical"])
    physical.check_texture(start["site"], common.SITES[site])
    snapshot = states[str(START - 1)]
    report.update(pairs=pin, inputs=token, from_year=START, obs=compact_run.OBS, series={}, purpose="diagnostic_only")
    engine = physical.Kernels(report)
    for name, initial in variants(snapshot).items():
        prior = pkg.rebuild(initial)["column"]
        result = report["series"][name] = dict(
            mc_change=float(np.max(abs(initial[localize.MC] - snapshot[localize.MC]))),
            annual={},
        )
        for year in range(START, 2011):
            offset = (year - 1961) * 365
            verify(int(prior.clock) == 48 * offset, "state carry")
            days = compact_run.interval(weather, 48 * offset, offset, 365)
            baseline = {k: v[offset : offset + 365] for k, v in daily.items()}
            end, samples = engine(
                "365", compact_model.integrate, jax.device_put((start["site"], prior, start["params"], days))
            )
            end, samples = jax.device_get((end, samples))
            fields = pkg.flatten(samples)
            audit = compact_run.audit(fields, prior, end, 0, year)
            if name == "replay":
                zero = control.delta(baseline, fields)
                carry = control.delta(states[str(year)], pkg.flatten({"column": end}))
                verify(zero["bits_different"] == carry["bits_different"] == 0, "replay changed")
                result.update(per_year_values=zero["values"] + carry["values"])
            stats = localize.stats(fields["obs"], baseline["obs"])
            result["annual"][str(year)] = dict(
                **stats,
                closure=audit["closure"],
                water_days=int(
                    np.count_nonzero(fields["ledger.water_available"] != baseline["ledger.water_available"])
                ),
                root_days=int(np.count_nonzero(fields["ledger.active_roots"] != baseline["ledger.active_roots"])),
            )
            prior = end
            if year % 10 == 0 or year == START:
                print(site, name, year, stats["max_abs"][0], stats["end"], flush=True)
        verify(int(prior.clock) == 876000, "last clock")


if __name__ == "__main__":
    common.job(common.parser(__doc__).parse_args(), "roundoff", SOURCES, run)

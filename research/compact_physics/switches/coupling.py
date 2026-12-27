"""Read the day-178 decoder at fixed dawn. No state is advanced by this diagnostic."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import daily_boundary, large_boundary, large_model
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import eco_case, experiment
from . import brackets, inputs


def decoder(site, days, p, norm, memory, roots, leaf, vc, temp, inundation, h):
    day = inputs.portion(large_model.encode(p, norm, days), 0)
    lai = 0.0153 * leaf
    features = daily_boundary.canopy(lai, 1.0 - jnp.exp(-lai), vc, temp, site.arjv, site.salt, inundation, day.new_year)

    def target(x):
        _, pred = large_boundary.decode(
            p, norm, memory, roots, x, features, day.code, day.air.qair, njsc=site.heat.njsc
        )
        return pred.wet[7, 10]

    return jax.jvp(target, (h,), (jnp.float64(1.0),))


def run(args, record):
    """Isolate the effect of the previous humrel on each observed branch, holding everything else fixed."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    case = src.case(inputs.DRY)
    name, pin = args.candidate
    verify(name == "roots-01", "local replay")
    receipt = store.sealed(args.output.parent / name, pin)[0]
    data = inputs.load(SimpleNamespace(output=args.output, candidate=receipt["prefix"]), record, inputs.DRY)
    verify(
        receipt["network"] == record["network"] and receipt["isolated"]["dry_root_33"]["delta"] == -0.0033,
        "same controlled inputs",
    )
    evidence = pkg.read_npz(args.output.parent / name / "dry_root_33.npz", receipt["files"]["dry_root_33"])
    record.update(replay=[name, pin], effects={})
    hs = [float(evidence[k + ".h"][16, -1]) for k in ("side", "forced")]
    # At this clock the growth-temperature relaxation sees the same air alone.
    temp = data["state.plant.temp_growth"][176]
    days = inputs.portion(case.days, slice(177, 178))
    for i, k in enumerate(("side", "forced")):
        values = eco_case.device(
            case.site,
            days,
            p,
            norm,
            evidence[k + ".memory"][16],
            evidence[k + ".roots"][16],
            evidence[k + ".plant"][16, 0],
            evidence[k + ".vc"][17],
            temp,
            evidence[k + ".inundation"][17],
        )

        def value(h):
            return tuple(float(x) for x in invoke("decoder", decoder, f"{k}/{h}", *values, np.float64(h)))

        x, dy = value(hs[i])
        actual = float(evidence[k + ".used_wet"][17, 7, 10])
        verify(abs(x - actual) < 1.0e-11, "unchanged morning")
        values_at_h = [value(h)[0] for h in hs]
        crossing = []
        if (values_at_h[0] > 0) != (values_at_h[1] > 0):
            crossing = list(brackets.locate(lambda h: value(h)[0], lambda z: z > 0, *hs))
        slopes = []
        for d in (1.0e-4, 1.0e-5, 1.0e-6):
            slopes.append((value(hs[i] + d)[0] - value(hs[i] - d)[0]) / (2 * d))
        info = record["effects"][k] = dict(
            h=hs, observed=actual, error=x - actual, wet=values_at_h, jvp=dy, central=slopes, crossing=crossing
        )
        print(k, info, flush=True)
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)

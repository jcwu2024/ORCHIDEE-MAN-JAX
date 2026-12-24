"""One-year sensitivity diagnostics, never teacher generation or acceptance.

Only reads an audited training-site pair. At each named boundary replay the
compact year with identical weather and parameters. Exchanging state groups
or nudging moisture is for attribution only. No daily corrections are made.
"""

import io
import json

import numpy as np

from . import bridge_cold_audit as check
from . import compact_package as pkg
from . import compact_run
from . import multisoil_common as common
from . import multisoil_control as control
from . import multisoil_input as inputs
from . import multisoil_pairs as pairs
from . import multisoil_physical as physical
from .delivery_capture import verify

SOURCES = (*pairs.SOURCES, "multisoil_localize")
MC = "column.fast.soil.soil.mc"


def variants(original, other, frac):
    verify(set(check.carried(original)) == set(other) and 1e-8 < frac <= 1, "paired state")

    # The full packet retains grid AE only. All primary interventions leave
    # the compact tile AE alone. A separate sensitivity uses the known area
    # from the compact dawn, which may differ from the native dawn.
    def change(predicate):
        return {
            k: np.asarray(other[k], dtype=x.dtype).reshape(x.shape)
            if k in other and k != pairs.AE and predicate(k)
            else x
            for k, x in original.items()
        }

    same_ae = change(lambda k: True)
    projected = {**same_ae, pairs.AE: np.asarray(other[pairs.AE] / frac, dtype=original[pairs.AE].dtype)}
    mc = original[MC]
    return dict(
        replay=original,
        minus_ulp={**original, MC: np.nextafter(mc, -np.inf)},
        plus_ulp={**original, MC: np.nextafter(mc, np.inf)},
        water=change(lambda k: k.startswith("column.fast.soil.")),
        fast=change(lambda k: k.startswith("column.fast.")),
        vegetation=change(lambda k: k.startswith("column.plant.")),
        same_ae=same_ae,
        projected=projected,
    )


def stats(obs, reference):
    gap = obs - reference
    peak = abs(gap).max(axis=1)

    def first(x):
        ids = np.flatnonzero(x)
        return 1 + int(ids[0]) if ids.size else None

    return dict(
        max_abs=abs(gap).max(axis=0).tolist(),
        first_1e8=first(peak > 1e-8),
        first_1e4=first(peak > 1e-4),
        first_1e2=first(peak > 1e-2),
        peak_day=1 + int(np.argmax(peak)),
        end=gap[-1, 2:4].tolist(),
        flux_sum=gap[:, [0, 1, 4, 5]].sum(0).tolist(),
        zero_mismatch=int(np.sum((obs[:, 0] == 0) != (reference[:, 0] == 0))),
    )


def run(args, report):
    import jax

    from . import compact_model

    parent = args.output.parent
    a, pin = common.verified(parent / args.pairs, args.site, "pairs")
    verify(a["trace_and_regression"] and len(set(args.years)) == len(args.years), "verified control and unique years")
    verify(all(1962 <= y <= a["through"] for y in args.years), "audited years only")
    start, met, _, token = inputs.load(parent / "input-01", args.site, digest=a["inputs"])
    _, _, all_days, snap = physical.load(parent / args.physical, args.site, token, pin=a["physical"])
    ctl, _ = common.verified(parent / args.control, args.site, "control", a["control"])
    report.update(pairs=pin, through=a["through"], years={}, obs=list(compact_run.OBS), purpose="diagnostic_only")
    engine = physical.Kernels(report)
    for year in args.years:
        t = (year - 1961) * 365
        native = parent / args.native

        def sealed(y):
            return json.loads(check.checked(native / str(y) / "year.json", a["annual"][str(y)]["pin"]))

        prev = sealed(year - 1)
        row = sealed(year)
        record = pairs.checkpoint(native / str(year - 1), "final", prev["final"], t * 48, 17519, report["njsc"])
        other = check.packet_fields(record)
        ref = np.load(io.BytesIO(check.checked(native / str(year) / "days.npy", row["daily"])), allow_pickle=False)[
            :, :6
        ]
        original = snap[str(year - 1)]
        base = {k: v[t : t + 365] for k, v in all_days.items()}
        day = jax.tree.map(lambda x: x[t : t + 365], met)
        runs = report["years"][str(year)] = {}
        for kind, data in variants(original, other, ctl["area"][str(year - 1)]).items():
            initial = pkg.rebuild(data)["column"]
            end, series = engine(
                "365", compact_model.integrate, jax.device_put((start["site"], initial, start["params"], day))
            )
            end, series = jax.device_get((end, series))
            current = pkg.flatten(series)
            audit = compact_run.audit(current, initial, end, 0, year)
            if kind == "replay":
                zero = control.delta(base, current)
                stocks = control.delta(snap[str(year)], pkg.flatten({"column": end}))
                verify(zero["bits_different"] == stocks["bits_different"] == 0, ("invalid zero control", zero, stocks))
            wet = current["ledger.water_available"]
            root = current["ledger.active_roots"]
            obs = current["obs"]
            result = runs[kind] = dict(
                native=stats(obs, ref),
                compact=stats(obs, base["obs"]),
                water_events=int(np.sum(wet != base["ledger.water_available"])),
                root_events=int(np.sum(root != base["ledger.active_roots"])),
                changed_mc=float(abs(data[MC] - original[MC]).max()),
                closure=audit["closure"],
            )
            if kind == "replay":
                result.update(zero_daily=zero["values"], zero_end=stocks["values"])
            print(year, kind, result["native"]["max_abs"][0], result["compact"]["max_abs"][0], flush=True)


if __name__ == "__main__":
    p = common.parser(__doc__)
    for stage in ("native", "pairs", "control", "physical"):
        p.add_argument("--" + stage, required=True, choices=[stage + f"-{k:02}" for k in range(1, 6)])
    p.add_argument("--years", type=int, nargs="+", required=True)
    common.job(p.parse_args(), "localize", SOURCES, run)

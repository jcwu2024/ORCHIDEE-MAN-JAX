"""Check the apparent snow storage residual against actual sublimation in the original three days."""

import numpy as np

from jax_orchidee.driver import orchestration as d
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from . import native, source, trace

SITE = "319.0-057.0"
PLAN = "21ae386290dba9af2a7d74a3962ad0d99558cf06e3acc624a15459b4e2fe8509"


def observe(original, row, inputs):
    """Read HYDROL's actual limited snow debit, not potential sublimation or the soil sink."""
    prior = d._previous_state_component_fields(inputs["previous_state"], "hydrol_previous_step_state")

    def tap(**kw):
        closure = kw["hydrol_module"]
        x, snow = closure.module_inputs, closure.snow_step
        verify(snow is not None and closure.bucket_snow_step is None, "explicit snow required")
        row.update(
            old_snow=prior["snow"][0],
            vegetated=x["vegtot"][0],
            rain=x["precip_rain"][0],
            vevapsno=snow.vevapsno[0],
            nonveg=snow.subsnownobio[0],
            extra_melt=snow.snowmelt_from_maxmass[0],
            total_melt=x["tot_melt"][0],
            soil_sink=x["subsinksoil"][0],
        )
        return original(**kw)

    return tap


def ledger(v):
    """explicitsnow_main 251–323, 325–336 and 512–516. This is a short, fully vegetated column."""
    clock, before, after = (v[k] for k in ("clock", "old_snow", "snow"))
    verify(len(clock) >= 2 and (np.diff(clock) == 1).all(), "clock gap")
    verify((v["vegetated"] == 1).all() and not v["nonveg"].any(), "other snow fraction")
    verify(np.array_equal(before[1:], after[:-1]), "snow carry")
    verify(not v["extra_melt"].any() and np.array_equal(v["total_melt"], v["melt"]), "other melt")
    snow, melt, debit = (v[k] for k in ("precip_snow", "melt", "vevapsno"))
    verify(all(x.shape == clock.shape and np.isfinite(x).all() for x in (before, after, snow, melt, debit)), "series")
    unexplained = snow - melt - (after - before)
    residual = unexplained - debit
    overlap = (before > 0) | (after > 0) | (snow > 0)
    return dict(
        incoming=float(snow.sum()),
        melt=float(melt.sum()),
        storage=float(after[-1] - before[0]),
        before_sublimation=float(unexplained.sum()),
        measured_sublimation=float(debit.sum()),
        debit_clocks=clock[debit != 0].tolist(),
        max_abs=float(abs(residual).max()),
        residual=float(residual.sum()),
        rain_at_snow=float(v["rain"][overlap].sum()),
        soil_sink=float(v["soil_sink"].sum()),
    )


def run(args, record):
    root = args.root / source.OUT
    plan = source.checked(root / "provenance" / "snow-screen.json", PLAN)
    case = plan["inputs"][SITE]
    name, token = case["reference"]
    home = root / name
    prior = store.sealed(home, token)[0]
    verify(
        prior["site"] == args.case == SITE
        and prior["snapshot"] == plan["snapshot"] == source.PIN
        and prior["trace"] == case["trace"]
        and prior["diagnostic"]
        and sha((home / "step1.pkl").read_bytes()) == prior["initial"]["first_half_hour_sha"]
        and all(prior[k] == record[k] for k in ("physics", "runtime"))
        and not prior["delta"]["bits_different"]
        and prior["plain"]["digests"] == prior["observed"]["digests"],
        "snow reference",
    )
    baseline = pkg.read_npz(home / "trace.npz", prior["trace"])
    record.update(plan=PLAN, reference=case["reference"], room=native.budget(), usable_for_restart=False)
    trace.snow(args, record, monitor=observe)
    fields = pkg.read_npz(args.output / "trace.npz", record["trace"])
    record["control"] = control.delta(baseline, {k: fields[k] for k in baseline})
    verify(
        not record["control"]["bits_different"]
        and sha((args.output / "step1.pkl").read_bytes()) == record["initial"]["first_half_hour_sha"]
        and record["plain"]["digests"] == prior["plain"]["digests"]
        and all(record[k] == prior[k] for k in ("checks", "effective", "paper", "warning", "initial", "start", "stop")),
        "changed snow experiment",
    )
    record["balance"] = ledger(fields)
    np.testing.assert_allclose(record["balance"]["before_sublimation"], case["unallocated"], rtol=0, atol=1e-14)
    print(SITE, record["balance"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=(SITE,))

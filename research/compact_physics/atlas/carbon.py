"""Independent source-kernel controls at the first D9 plant rejection, with no changed meteorology."""

import jax
import numpy as np

from research.monthly_coarse_graining import leaf_tail, leaf_tail_check, negative_gpp, negative_gpp_check
from research.monthly_coarse_graining.delivery_capture import verify
from research.monthly_coarse_graining.fit_water import scripts

from .. import experiment
from . import mechanism, source


def detail(plant, f, params, geometry):
    updated, diag = negative_gpp.carbon_step(plant, f, params, geometry)
    direct = negative_gpp_check.source_fold(f.gpp)
    full, stages = leaf_tail_check.native_day(plant, f, params, geometry, diag.resource)
    # The historical leaf research candidate is an isolated diagnostic. Never
    # call its time integrator or hand off the result as a restart.
    tail, other = leaf_tail.carbon_step(plant, f, params, geometry)
    return (
        direct,
        full,
        stages,
        leaf_tail_check.values(updated, diag),
        diag.valid,
        leaf_tail_check.values(tail, other),
        other.valid,
    )


def score(ref, test):
    verify(ref.keys() == test.keys(), "carbon fields")
    errors = {k: float(np.max(abs(ref[k] - test[k]))) for k in ref}
    rel = float(abs(test["carbon"][0] - ref["carbon"][0]) / ref["carbon"][0])
    return dict(absolute=errors, leaf_relative=rel, max_abs=max(errors.values()))


def run(args, record):
    db = source.Snapshot(args.root, record)
    folder, rows = mechanism.legacy(db, args.candidate)
    record.update(
        conditional_on_dawn_and_forcing=True,
        source=scripts(
            ("leaf_tail", "leaf_tail_check", "negative_gpp", "negative_gpp_check", "compact_carbon", "carbon_pilot")
        ),
    )
    calculate = jax.jit(detail)
    for s, row in rows.items():
        if row["kind"] == "transition":
            continue
        case = source.Input(db, s)
        col, f = mechanism.observation(folder, case, row)
        verify(row["day"] > 1, "year reset requires a different dawn")
        direct, ref, stages, result, valid, alt, ok = jax.device_get(
            calculate(col.plant, f, case.start["params"], case.start["site"].geometry)
        )
        np.testing.assert_allclose(direct, row["gpp"], rtol=0, atol=1e-13)
        verify((direct == 0) == (row["kind"] == "zero") and ref["carbon"][0] > 0, "fold or leaf")
        record["sites"][s] = r = dict(
            clock=row["clock"],
            gpp=float(direct),
            pre_lai=float(col.plant.lai),
            post_lai=float(ref["lai"]),
            leaf_in=float(col.plant.carbon[0]),
            leaf_npp=float(stages["npp_stock"][0]),
            leaf_post_gap=float(stages["post_gap_stock"][0]),
            leaf_post_turnover=float(stages["post_fall_stock"][0]),
            npp=float(ref["npp"]),
            maintenance=float(ref["maintenance"]),
            growth=float(ref["growth"]),
            native_exit=ref["carbon"].tolist(),
            valid=bool(valid),
            unified=score(ref, result),
        )
        if direct == 0:
            r["isolated_tail"] = dict(valid=bool(ok), **score(ref, alt))
        print(
            s,
            r["valid"],
            r["unified"]["max_abs"],
            r["unified"]["leaf_relative"],
            r.get("isolated_tail", {}).get("valid"),
        )
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)

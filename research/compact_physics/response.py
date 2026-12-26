"""Compare the two independently cold-started 50-year responses to one parameter change.

Absolute daily, state, profile, zero-GPP and instrumentation gates are
unchanged. A difference of responses is reported separately. This does
not register an intervention as a teacher or as gradient evidence.
"""

from types import SimpleNamespace

import numpy as np

from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_labels as labels
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, phase_long, phase_pair, phase_reader, phase_window, unified
from . import native_response as arm
from .evidence import audit


def contrast(full0, full1, compact0, compact1):
    verify(
        all(a.shape == (18250, 10) and np.isfinite(a).all() for a in (full0, full1, compact0, compact1)),
        "four complete trajectories",
    )
    truth = full1 - full0
    estimate = compact1 - compact0
    difference = estimate - truth
    return dict(
        native_peak=np.abs(truth).max(0).tolist(),
        unified_peak=np.abs(estimate).max(0).tolist(),
        max_abs_difference=np.abs(difference).max(0).tolist(),
        native_end=truth[-1, 2:4].tolist(),
        unified_end=estimate[-1, 2:4].tolist(),
        end_delta=difference[-1, 2:4].tolist(),
        growth=phase_pair.growth(truth, estimate),
        gpp_mask_changes=[
            int(np.sum((a[:, 0] == 0) != (b[:, 0] == 0))) for a, b in ((full0, full1), (compact0, compact1))
        ],
    )


def run(args, record):
    """Original physical and label runs. No nominal rescue and no state or label imports."""
    case, weather, _ = arm.prepare(args, record)
    sources, years, path, _ = arm.chain(args, record, case)
    paired = SimpleNamespace(identity=record["identity"], weather=weather, ref=dict(years=years))
    controls = dict(runtime=record["runtime"], physics=record["physics"])
    base, initial, days = phase_window.prepare(args.root, case.site, controls, last=2010)
    verify(base.identity == case.identity, "wrong cold source")
    start = dict(initial, params=initial["params"] * np.array(labels.ARMS[args.case]))
    np.testing.assert_array_equal(start["params"], record["parameters"])
    np.testing.assert_array_equal(start["site"].arjv, record["arjv"])
    record.update(
        first_clock=1,
        last_clock=876000,
        through=2010,
        fields=list(hybrid_run.FIELDS),
        input_identity=record["identity"],
        full=True,
        nominal_inputs=controls,
    )
    physical = args.output / "physical"
    physical.mkdir()
    phase_long.produce(physical, record, paired, start, days)
    record["trace_and_regression"] = record["control"]["bits_different"] == 0
    trial, reference = phase_pair.compare(physical, record, paired, start, record, intervention_folders=sources)
    trial.check("compact", paired.identity)
    verify(record["daily"]["days"] == 18250, "complete response")
    anchor = unified.selected(path, record["station"][1])
    native = case.full()
    record["response"] = contrast(native.days, reference, anchor.days, trial.days)
    record["trajectory_passed"] = bool(record["passed"] and not record["phase_beyond"])
    if record["trajectory_passed"]:
        # D5 keeps the original parameters in the common Case, and the
        # effective arm-specific vector in the Example consumed by the loss.
        direct, fields = phase_reader._read_targets(physical, record, initial, days, start["params"], 2010)
        np.testing.assert_array_equal(direct.obs, trial.days[:, :6])
        np.testing.assert_array_equal(direct.params, record["parameters"])
        record["batch"] = phase_reader.check_example(direct, fields)
        del direct, fields
    # D6 archived this single matching warm perturbation. It is a
    # comparison only and never supplies an initial state to either run.
    if case.site == phase_window.WARM and args.case == "vcmax25_plus":
        old = case.read("labels")
        names = ("obs", "carbon.live_carbon", "carbon.death", "carbon.turnover")
        blocks = labels.read(case.paths["labels"], old, initial["params"], arm=args.case)
        parts = [{k: block[k] for k in names} for _, _, block, _, _ in blocks]
        history = cold.ledger(cache.join(parts), case.weather["seed_gC"])
        record["legacy"] = dict(
            pin=case.pins["labels"],
            audit=hybrid_run.audit(history, 0.0),
            versus_full=audit.ten(reference, history),
            versus_unified=audit.ten(history, trial.days),
        )
    print(
        case.site,
        args.case,
        record["trajectory_passed"],
        record["invalid_years"],
        record["response"]["native_end"],
        record["response"]["end_delta"],
        flush=True,
    )


if __name__ == "__main__":
    experiment.execute(run, sites=arm.PILOTS, cases=arm.ARMS, candidate=True)

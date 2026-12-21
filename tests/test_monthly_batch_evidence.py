"""Small file fixtures for receipt integrity and interrupted CPU accounting."""

import json

import pytest

from research.monthly_coarse_graining import batch_evidence as audit


def put(path, data=b"checked"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return audit.sha(path)


def test_costs_from_processes_already_include_all_batches_and_builds(tmp_path):
    build = dict(lower=dict(cpu_s=1, wall_s=2), compile=dict(cpu_s=3, wall_s=4))
    first = dict(
        offset=1450,
        mode="more",
        starting={},
        contract={},
        completed=1452,
        history=[1, 2],
        builds={"6": dict(build=build)},
        cpu_s=11,
        wall_s=13,
        peak_mib=2500,
    )
    path = tmp_path / "run.json"
    digest = put(path, json.dumps(first).encode())
    next_run = dict(
        first,
        history=[1, 2, 3],
        completed=1453,
        cpu_s=17,
        wall_s=18,
        peak_mib=2000,
        resume=dict(step=1452, folder=str(tmp_path), report=digest),
    )
    proof = {}
    out = audit.process_costs(next_run, proof)
    assert proof == {str(tmp_path): digest}
    assert out["training_cpu_s"] == 28 and out["training_wall_s"] == 31
    assert out["prefix_processes"] == 1 and out["training_peak_mib"] == 2500
    assert out["build_cpu_s"] == 8 and out["build_wall_s"] == 12
    with pytest.raises(ValueError, match="different training prefix"):
        audit.process_costs(dict(next_run, history=[1, 3, 2]), {})
    with pytest.raises(ValueError, match="duplicate"):
        audit.process_costs(next_run, proof)
    put(path)
    with pytest.raises(ValueError, match="changed"):
        audit.process_costs(next_run, {})


def test_successful_predictions_of_partial_sites_and_failed_attempts_are_bound(tmp_path):
    paths = {k: tmp_path / k for k in ("validation", "long")}
    development, long = {}, {}
    reference = put(paths["long"] / "L" / "reference.npz")
    for b in ("strict", "signed"):
        folder = paths["validation"] / "V" / b
        base = dict(status="ok", daily=put(folder / "base.npz"), final=put(folder / "base-end.npz"))
        arms = {arm: base if arm == "base" else dict(status="failed") for arm in audit.window_assess.ARMS}
        development[b] = dict(arms=arms)
        attempt = paths["long"] / "L" / b / "attempt.json"
        long[b] = dict(status="failed", attempt_receipt=put(attempt))
    records = dict(
        validation=dict(sites={"V": development}), long=dict(sites={"L": dict(backends=long, reference=reference)})
    )
    expected = dict(validation=2, long=0)
    assert audit.archive_checks(paths, records, expected)["forecast_files"] == 7
    with pytest.raises(ValueError, match="number"):
        audit.archive_checks(paths, records, dict(validation=3, long=0))
    for file in (attempt, folder / "base.npz", folder / "base-end.npz", paths["long"] / "L" / "reference.npz"):
        put(file, b"changed")
        with pytest.raises(ValueError, match="forecast file"):
            audit.archive_checks(paths, records, expected)
        put(file)

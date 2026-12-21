from copy import deepcopy

import pytest

from research.monthly_coarse_graining import bridge_soil_training_report as report


def sample(mode="carry"):
    return dict(
        mode=mode,
        seed=43,
        initial="init",
        pilot=False,
        source="code",
        archive="shared",
        protocol="plan",
        physics="original",
        runtime="cpu",
        parameters=16391,
        learning_rate=0.002,
        sites=["a"],
        arms=["base"],
        batch=232,
        fields=["total"],
        completed=1825,
        warm=dict(history="updates", state="state", repeats=[{}, {}, {}]),
        control=dict(
            gradient=[1.0, 2.0], finite_difference=[1.0, 2.0], root_support=True, masked_invariant=True, max_error=0.0
        ),
        epochs=[
            dict(
                epoch=1,
                order="common",
                steps=1825,
                exposures=423400,
                checkpoint=dict(weights=mode),
                cpu_s=108.0,
                wall_s=110.0,
                step_wall_s=103.0,
                extract_wall_s=2.0,
                stats=dict(clipped=3),
            )
        ],
        cpu=14,
        cpu_s=130.0,
        wall_s=135.0,
        peak_mib=3100.0,
        private_mib=640.0,
        compile=dict(cpu_s=5.0),
        test=dict(cpu_s=12.0),
    )


def test_reject_changed_pairs():
    left, right = sample(), sample("masked")
    report.paired(left, right)
    for field in ("initial", "archive", "seed", "learning_rate"):
        with pytest.raises(ValueError):
            report.paired(left, dict(right, **{field: "changed"}))
    right["epochs"][0]["order"] = "different"
    with pytest.raises(ValueError):
        report.paired(left, right)


def test_warmup_cannot_substitute_for_updates_or_change_results():
    a = sample()
    p = dict(deepcopy(a), pilot=True, completed=0, epochs=[])
    report.pilot_check(p, a)
    assert report.costs(p, "sha")["days"] == 0
    p["warm"]["state"] = "changed"
    with pytest.raises(ValueError):
        report.pilot_check(p, a)


def test_control_and_cost_bounds():
    r = sample()
    row = report.costs(r, "sha")
    assert row["days_per_epoch_cpu_s"] == 423400 / 108
    assert row["clipped"] == 3
    with pytest.raises(ValueError):
        report.costs(dict(r, wall_s=109.0), "sha")
    with pytest.raises(ValueError):
        report.gradient_check(dict(r["control"], finite_difference=[1.1, 2.0]))
    with pytest.raises(ValueError):
        report.gradient_check(dict(r["control"], masked_invariant=False))

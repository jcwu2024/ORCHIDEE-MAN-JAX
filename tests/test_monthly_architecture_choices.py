"""Only matching final development predictions can enter the architecture explanation."""

import pytest

from research.monthly_coarse_graining import architecture_choices as study


@pytest.mark.parametrize("variant", ["timescale", "attention"])
def test_report_identity_fixed_for_each_candidate(variant):
    r = dict(
        variant=variant,
        task="core29",
        mode="short",
        kind="validation",
        group="validation",
        arms=list(study.ARMS),
        roster=["original"],
        source=study.scripts(study.comparison.assess.SOURCES),
        fit=dict(network=study.comparison.pred.config(variant)),
    )

    def check(data):
        study.validate_report(data, variant, "core29_short", ["original"], "abc", "abc")

    check(r)
    for field, value in (
        ("mode", "extended"),
        ("task", "matched"),
        ("variant", "control"),
        ("group", "test"),
        ("roster", []),
        ("fit", dict(network=study.comparison.pred.config("control"))),
    ):
        with pytest.raises(ValueError, match="wrong development"):
            check({**r, field: value})
    with pytest.raises(ValueError, match="wrong development"):
        study.validate_report(r, variant, "core29_short", ["original"], "abc", "changed")


def test_explanation_binds_existing_numerical_code():
    assert study.PROTOCOL == study.sha(study.PLAN)
    assert set(study.choices.SOURCES) <= set(study.SOURCES)
    assert set(study.comparison.SOURCES) <= set(study.SOURCES)

"""Coverage of the 60 weights and protection against cross-wired readback."""

from pathlib import Path

import pytest

from research.monthly_coarse_graining import batch_review as check


def test_experiment_modes_and_reference_paths_are_fixed():
    assert len(set(check.GRID)) == len(check.GRID) == 60
    assert len({check.suffix(k) for k in check.GRID}) == 60
    assert sum(map(check.historical, check.GRID)) == 28
    assert not check.historical(("attention", "expanded", 17, "more"))
    assert check.historical(("m96", "expanded", 17, "extended"))
    assert not check.historical(("timescale", "expanded", 43, "extended"))
    for key in (("m96", "core29", 17, "extended"), ("m48", "expanded", 35, "short"), ("m96", "core29", 43, "unknown")):
        with pytest.raises(ValueError):
            check.suffix(key)


def trial():
    folder = Path("stored/fit")
    key = ("m48", "expanded", 43, "more")
    ck = {"step": 2175, "weights": "matched"}
    ident = {"x64": True}
    rows = {
        kind: dict(
            kind=kind,
            mode="more",
            fit=ck,
            fit_path=str(folder),
            runtime=ident,
            precision="float64",
            backend="cpu",
            physics=check.parents.replay.PHYSICS,
            task="expanded",
            seed=43,
            variant="m48",
        )
        for kind in check.KINDS
    }
    return rows, ck, folder, ident, key


@pytest.mark.parametrize(
    "key,value",
    [
        ("fit", {"step": 1450, "weights": "other"}),
        ("fit_path", "elsewhere"),
        ("mode", "short"),
        ("kind", "validation"),
        ("precision", "float32"),
        ("backend", "cuda"),
        ("seed", 17),
        ("variant", "m96"),
        ("task", "core29"),
        ("runtime", {"x64": False}),
        ("physics", "other"),
    ],
)
def test_two_evaluations_must_have_same_identity(key, value):
    args = trial()
    check.verify_pair(*args)
    args[0]["long"][key] = value
    with pytest.raises(ValueError, match="different assessment"):
        check.verify_pair(*args)

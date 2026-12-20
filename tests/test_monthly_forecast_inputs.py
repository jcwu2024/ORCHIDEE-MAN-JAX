from pathlib import Path

import pytest

from research.monthly_coarse_graining import forecast_inputs as probe


def test_forecast_scope_and_origins():
    assert probe.sha(probe.PLAN) == probe.PROTOCOL
    assert set(probe.network_comparison.SOURCES) < set(probe.SOURCES)
    folders = set()
    for family in probe.FAMILIES:
        paths = probe.paths(Path("r"), family)
        assert set(paths) == {"fit", "weak", "validation"}
        assert all(p.parts[-2:] == ("expanded", "short") for p in paths.values())
        assert not folders & set(paths.values())
        folders.update(paths.values())
    with pytest.raises(ValueError):
        probe.paths(Path("r"), "control")


@pytest.mark.parametrize("family", probe.FAMILIES)
def test_no_lookalike_or_multiple_seed_fit(family):
    network = probe.expected(family)
    meta = dict(
        network=network,
        parameters=probe.network_comparison.SIZE[family],
        task="expanded",
        mode="short",
        completed=1450,
        starting=dict(step=2900),
        physics=probe.replay.PHYSICS,
        roster=dict(group="train"),
        contract=dict(years=dict.fromkeys(range(58), 6)),
    )
    probe.verify_meta(family, meta)
    for change in (
        dict(parameters=11),
        dict(network=dict(network, seed=43)),
        dict(task="matched"),
        dict(completed=100),
        dict(starting=dict(step=1460)),
        dict(mode="extended"),
        dict(contract=dict(years=dict.fromkeys(range(58), 24))),
        dict(roster=dict(group="validation")),
    ):
        with pytest.raises(ValueError):
            probe.verify_meta(family, dict(meta, **change))

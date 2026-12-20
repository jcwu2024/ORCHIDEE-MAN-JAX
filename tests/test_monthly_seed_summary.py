"""Verify the scope of the seed-17 archives and new repeats without any scientific outputs."""

from pathlib import Path

import numpy as np
import pytest

from research.monthly_coarse_graining import seed_summary as audit


def test_frozen_grids_and_protocol():
    assert audit.original.FAMILIES == audit.seed_compare.FAMILIES == tuple(audit.fit.COUNTS)
    assert audit.original.SIZE == audit.fit.COUNTS
    assert audit.SEEDS == audit.seed_compare.SEEDS
    assert audit.sha(audit.choices.PLAN) == audit.choices.PROTOCOL
    assert set(audit.fit.SOURCES) | set(audit.original.SOURCES) <= set(audit.scripts(audit.SOURCES))


def test_distinct_folders_for_all_three_seeds():
    folders = set()
    for task in audit.fit.SITES:
        for family in audit.original.FAMILIES:
            for seed in audit.SEEDS:
                paths = audit.locations(Path("r"), family, task, seed)
                assert set(paths) == {"pre", "fit", "validation", "long"}
                assert not (folders & set(paths.values()))
                folders.update(paths.values())
                assert all(("seed_d83a828f" in p.parts) == (seed != 17) for p in paths.values())
    assert len(folders) == 96
    old = audit.locations(Path("r"), "m48", "core29", 17)
    assert old["pre"].name == "roots_pre" and old["fit"].parts[-2:] == ("fit", "short")


@pytest.mark.parametrize("task,seed", [("core29", 17), ("expanded", 71)])
def test_reconstructed_joint_order_detects_swaps_and_changed_duration(task, seed):
    sites = [f"s{i}" for i in range(audit.fit.SITES[task])]
    seq = audit.shared_fit.steps(audit.SimpleNamespace(rows=sites), 10, seed, 2)
    history = [
        dict(step=i, epoch=epoch, examples=[dict(key=list(k), years=6) for k in keys])
        for i, (epoch, keys) in enumerate(seq, 1)
    ]
    r = dict(history=history, completed=len(history))
    values = audit.training_stream(r, sites, task, "short", seed)
    assert values["examples"] == len(sites) * 50 and values["singletons"] == (10 if task == "core29" else 0)
    history[0]["examples"].reverse()
    with pytest.raises(ValueError, match="unpaired"):
        audit.training_stream(r, sites, task, "short", seed)
    history[0]["examples"].reverse()
    history[-1]["examples"][-1]["years"] = 24
    with pytest.raises(ValueError, match="unpaired"):
        audit.training_stream(r, sites, task, "short", seed)


def test_initial_values_and_normalization_must_be_exact():
    cache = {}
    a = {"w": np.array([0.0, -1.0])}
    assert audit.exact(cache, 1, a) == audit.exact(cache, 1, dict(a)) == 2
    with pytest.raises(ValueError, match="unmatched normalization"):
        audit.exact(cache, 1, {"w": np.array([1e-12, -1.0])})


def test_failed_long_records_keep_denominator_and_do_not_get_a_stock_average():
    rows = {}
    for site in audit.window_long.SITES:
        role = (
            "main"
            if site in audit.window_long.MAIN
            else "additional"
            if site == audit.window_long.EXTRA
            else "original_physical_failure"
        )
        rows[site] = dict(status="model_failed", role=role, backends={})
    results, mae = audit.endpoints(dict(sites=rows), dict(future={}), "strict", {})
    assert len(results) == 10 and all(item["T"] is None for item in results)
    assert mae == {"AGB_mae": None, "BGB_mae": None}
    with pytest.raises(ValueError, match="unmatched future"):
        audit.endpoints(dict(sites=rows), dict(future={"missing": 0.3}), "strict", {})

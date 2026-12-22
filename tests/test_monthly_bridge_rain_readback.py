"""B20 synthetic independent forecast identity and sealed score tables."""

import pytest

from research.monthly_coarse_graining import bridge_rain_readback as read


def failed_tables(mode, seed):
    pair = read.assess.pair
    tables = {name: [] for name in read.TABLES}
    for backend in pair.dev.BACKENDS:
        prefix = dict(objective=mode, seed=seed, backend=backend)
        for site in (*pair.original.DEVELOPMENT, pair.original.DEV_FAILURE):
            status = "physical_failed" if site == pair.original.DEV_FAILURE else "failed"
            for arm in pair.dev.ARMS:
                tables["attempts"].append(
                    dict(
                        **prefix,
                        domain="development",
                        site=site,
                        arm=arm,
                        status=status,
                        reason="synthetic",
                        last_clock=None,
                    )
                )
            tables["development"].append(dict(**prefix, site=site, status=status))
        for site in pair.long.SITES:
            status = "physical_failed" if site == pair.long.OLD_FAILURE else "failed"
            tables["attempts"].append(
                dict(**prefix, domain="long", site=site, arm="base", status=status, reason="synthetic", last_clock=None)
            )
            tables["endpoints"].append(dict(**prefix, site=site, status=status))
        tables["overview"].append(dict(**prefix, development_n=0))
    tables["work"] = [dict(objective=mode, seed=seed, stage=s) for s in ("fit", *read.KINDS)]
    return tables


def test_same_checkpoint_and_mode_required_for_independent_readback(tmp_path):
    mode, seed = "weather", 43
    ck = dict(report="rain", step=232, weights="rain", network=read.assess.network(mode, seed))
    entry = dict(
        objective=mode,
        feedback=mode,
        fit_objective="joint",
        seed=seed,
        fit=ck,
        fit_path=str(read.assess.fit_path(tmp_path, mode, seed)),
        joint_fit={"report": "joint"},
        starting={"step": 1450},
        source={"rain": "source"},
        network=ck["network"],
        training_protocol=read.assess.PROTOCOL,
        training_roster={"group": "train"},
        training_windows={"s": 6},
    )
    records = {kind: dict(entry, kind=kind) for kind in read.KINDS}
    assert read.paired_records(records, mode, seed) == records["validation"]
    assert read.readback_path(tmp_path, mode, seed) == tmp_path / read.assess.ASSESS / "weather/43/summary"
    for changes in (
        {"joint_fit": {"report": "other"}},
        {"fit": ck | {"weights": "changed"}},
        {"feedback": "today"},
        {"source": {"different": "source"}},
        {"seed": 71},
    ):
        altered = dict(records, long=records["long"] | changes)
        with pytest.raises(ValueError):
            read.paired_records(altered, mode, seed)


def test_sealed_failed_trajectory_grid_and_tamper_rejection(tmp_path):
    mode, seed = "today", 71
    tables = failed_tables(mode, seed)
    counts = dict(validation=0, long=0)
    read.check_tables(tables, mode, seed, counts)
    folder = tmp_path / "summary"
    hashes = read.seed_summary.scale.export(folder, {k: v for k, v in tables.items() if v})
    record = dict(counts={k: len(v) for k, v in tables.items()}, successful=counts)
    seal = dict(run="synthetic", **hashes)
    restored = read.sealed_tables(folder, record, seal, mode, seed)
    assert len(restored["attempts"]) == 68
    assert sum(r["status"] == "physical_failed" for r in restored["attempts"]) == 8
    with (folder / "attempts.tsv").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="table"):
        read.sealed_tables(folder, record, seal, mode, seed)
    tables["attempts"].pop()
    with pytest.raises(ValueError, match="grid"):
        read.check_tables(tables, mode, seed, counts)

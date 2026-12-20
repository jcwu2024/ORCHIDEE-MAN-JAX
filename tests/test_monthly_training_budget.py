import json

import pytest

from research.monthly_coarse_graining import training_budget as budget


@pytest.mark.parametrize("epochs,steps,singles", [(20, 26800, 100), (10, 13400, 50)])
def test_architecture_schedule(epochs, steps, singles):
    cases = [budget.workload(n, epochs) for n in budget.GROUPS.values()]
    assert 5 * sum(s["updates"] for s in cases) == steps
    assert 5 * sum(s["singles"] for s in cases) == singles
    for row in cases:
        assert row["exposures"] == 2 * row["pairs"] + row["singles"]


def test_projections_keep_startup_and_singleton():
    groups = {key: list(range(n)) for key, n in budget.GROUPS.items()}
    sites = groups["core29"]
    rows = [dict(site=i, status="admitted") for i in sites] + [dict(site=100, status="failed")]
    samples = [dict(key=[i, arm]) for i in sites for arm in budget.ARMS]
    history = [
        dict(epoch=1, examples=samples[i : i + 2], cpu_s=2 if i != 144 else 1, wall_s=2 if i != 144 else 1)
        for i in range(0, 145, 2)
    ]
    history[0]["cpu_s"] += 3
    obj = dict(
        completed=73,
        parameters=34512,
        epochs=1,
        batch=2,
        arms=budget.ARMS,
        days=2190,
        history=history,
        roster=dict(group="train", rows=rows),
        cpu_s=150,
        wall_s=160,
    )
    r = budget.budget_phase(obj, 1, groups, 1)
    assert r["cost"]["cpu_s"]["fixed"] == 5
    assert r["cost"]["cpu_s"]["estimates"] == dict(core29=150, expanded=295, **{"10A": 55, "10B": 55})
    assert r["cost"]["wall_s"]["estimates"]["core29"] == 160
    history[0]["examples"][0] = samples[-1]
    with pytest.raises(ValueError, match="incomplete training epoch"):
        budget.budget_phase(obj, 1, groups, 1)


def test_same_station_comparison_uses_matching_windows():
    rows = [
        dict(
            run=f"serial{y}b{b}",
            years=y,
            batch=b,
            step_s=y * b,
            step_cpu_s=y * b / 2,
            cpus="10",
            mode="serial",
            block=0,
            status="passed",
        )
        for b in (1, 2)
        for y in (6, 24)
    ]
    r = budget.long_examples(dict(retained=9), rows)
    assert r["work"] == dict(pairs=22, singles=1, updates=23, exposures=45)
    assert r["simulated_years_added"] == 810
    assert r["windows"]["24"]["step_s"] == 24 * 45
    rows[0]["block"] = 365
    with pytest.raises(ValueError, match="shape"):
        budget.long_examples(dict(retained=9), rows)


def test_extending_only_matched_sites_keeps_shuffle_and_updates():
    sites = [f"s{i}" for i in range(29)]
    before = budget.calendar(sites, [])
    after = budget.calendar(sites, sites[:9])
    assert before["schedule"] == after["schedule"]
    assert before["updates"] == after["updates"] == 730
    assert before["shapes"] == {"6+6": 720, "6": 10}
    assert after["years"] - before["years"] == 9 * 5 * 10 * 18
    assert after["shapes"]["6+24"] > 0
    with pytest.raises(ValueError, match="long sites"):
        budget.calendar(sites, ["unknown"])


def test_cost_uses_only_catalogued_pairs_and_verifies_long_prefixes(tmp_path, monkeypatch):
    folder = tmp_path / "catalog"
    folder.mkdir()
    groups = {"expanded": ["a", "b"]}
    info = dict(sites=["a"], trajectories=5, receipt="x", original="y", training_years=[1963, 1986])
    evidence = dict(extension="x", original_long="y")
    index = {}
    lines = ["site\tarm\tyears\tsource\tcase\tlabel\treport"]
    pairs = []
    for site, years in [("a", 6), ("a", 24), ("b", 6)]:
        data = dict(case="case", arms={arm: arm for arm in budget.ARMS}, report="report")
        index[site, years] = ("inputs", None, None, data)
    for site in groups["expanded"]:
        for arm in budget.ARMS:
            for years in [6, 24] if site == "a" else [6]:
                lines.append(f"{site}\t{arm}\t{years}\tinputs\tcase\t{arm}\treport")
                if years == 24:
                    pairs.append(
                        dict(
                            site=site,
                            arm=arm,
                            initial=dict(elements=3753, max_abs=0),
                            forcing=dict(elements=2527260, max_abs=0),
                            target=dict(elements=2689320, max_abs=0),
                        )
                    )
    monkeypatch.setattr(budget.catalog, "index", lambda *args: (groups, index, evidence))
    monkeypatch.setattr(budget, "scripts", lambda names: {})
    item = dict(
        groups=groups,
        inputs=evidence,
        physics=budget.review.PHYSICS,
        protocol=budget.review.sha(budget.catalog.NOTE.read_bytes()),
        source={},
        training_years=[1963, 1986],
        extended=["a"],
        comparisons=pairs,
        records=15,
        cpu_s=2,
        wall_s=3,
        peak_mib=5,
    )

    def seal():
        raw = json.dumps(item).encode()
        table = "\n".join(lines).encode()
        (folder / "run.json").write_bytes(raw)
        (folder / "training.tsv").write_bytes(table)
        (folder / "complete.json").write_text(
            json.dumps(dict(run=budget.review.sha(raw), table=budget.review.sha(table)))
        )

    seal()
    assert budget.catalog_receipt(tmp_path, groups, info)["paired"] == 5
    pairs[-1]["forcing"]["max_abs"] = 1e-14
    seal()
    with pytest.raises(ValueError, match="prefix changed forcing"):
        budget.catalog_receipt(tmp_path, groups, info)
    pairs[-1]["forcing"]["max_abs"] = 0
    lines[2] = lines[2].replace("24", "48")
    seal()
    with pytest.raises(ValueError, match="membership"):
        budget.catalog_receipt(tmp_path, groups, info)
    (folder / "training.tsv").write_text("")
    with pytest.raises(ValueError, match="seal"):
        budget.catalog_receipt(tmp_path, groups, info)

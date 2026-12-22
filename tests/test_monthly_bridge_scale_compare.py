"""Paired coverage, yearly definitions, and parameter decision accounting for C1."""

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_compare as compare


def test_same_reference_and_leave_one_out():
    assert compare.same([{"a": 1}] * 3) == {"a": 1}
    with pytest.raises(ValueError, match="unmatched"):
        compare.same([{"a": 1}, {"a": 2}])
    v = compare.difference([1.0, 2.0, 3.0], [0.0, 2.0, 5.0])
    assert v["change"] == pytest.approx(1 / 3)
    assert v["wins"] == v["ties"] == v["losses"] == 1
    assert v["omit_min"] == -0.5 and v["omit_max"] == 1
    assert compare.difference([0.0], [0.0])["relative_change"] is None
    assert compare.difference([1.0], [2.0])["omit_max"] is None


def test_late_year_recomputation_and_signed_offset():
    ref = np.full((48, 6), 4.0)
    pred = ref.copy()
    pred[:24] += 5
    pred[24::2] -= 1
    pred[25::2] += 1
    rows = [
        dict(
            year=str(y),
            **{
                f"{k}_{v}": str(a[j, i])
                for k, a in (("ref", ref), ("model", pred))
                for i, v in enumerate(compare.review.OBS)
            },
        )
        for j, y in enumerate(compare.review.YEARS)
    ]
    periods = {
        r["variable"]: {k: str(v) for k, v in r.items()}
        for r in compare.review.site_records({}, ref, pred)
        if r["window"] == "future24"
    }
    np.testing.assert_array_equal(compare.checked_years(rows, periods), ref)
    with pytest.raises(ValueError, match="missing"):
        compare.checked_years(rows[1:], periods)
    periods["BGB"]["mae"] = "0"
    with pytest.raises(AssertionError):
        compare.checked_years(rows, periods)


def test_never_lose_a_failure_or_change_common_denominator():
    attempts, scores = {}, {}
    for i, m in enumerate(compare.MODELS):
        attempts[m], scores[m] = {}, {}
        for b in compare.review.BACKENDS:
            for j, s in enumerate(["a", "b", "c"]):
                ok = j == 0 or (j == 1 and (i != 3 or b == "signed"))
                attempts[m][b, s] = dict(
                    model=m,
                    site=s,
                    backend=b,
                    group="dev7",
                    physical=str(j != 2),
                    status="ok" if ok else ("physical_failed" if j == 2 else "failed"),
                )
                if ok:
                    scores[m][b, s] = {v: dict.fromkeys(compare.STATS, str(j * 20 + i + 1)) for v in compare.review.OBS}
    out = compare.long_scores(attempts, scores)
    (a,) = [r for r in out["coverage"] if r["model"] == "m48x20" and r["backend"] == "strict"]
    assert (a["planned"], a["physical"], a["ok"], a["common"]) == (3, 2, 2, 1)
    assert len(out["failures"]) == 9
    cols = [r for r in out["scores"] if r["model"] == "m48x20" and r["variable"] == "AGB"]
    assert {(r["backend"], r["scope"]): r["mae"] for r in cols} == {
        ("strict", "common"): 1,
        ("strict", "available"): 11,
        ("signed", "available"): 11,
        ("signed", "common"): 11,
    }
    assert all(r["common"] == (1 if r["backend"] == "strict" else 2) for r in out["pairs"])


def test_missing_dev_forecast_does_not_fix_a_wrong_move():
    data = {}
    for i, m in enumerate(compare.MODELS):
        sites, rows = [], []
        for b in compare.review.BACKENDS:
            for j, s in enumerate(compare.review.cross.SITES):
                status = (
                    "physical_failed" if j == 7 else ("model_failed" if b == "strict" and i == 1 and j == 0 else "ok")
                )
                sites.append(
                    dict(
                        site=s,
                        backend=b,
                        status=status,
                        successful_arms="3" if status == "ok" else "0",
                        reference_informative_signs="12",
                        eligible_signs="12",
                        right_signs="11",
                        A=".3",
                        B=".2",
                        D=".1",
                        AGB_response=".1",
                        BGB_response=".2",
                    )
                )
                if status != "ok":
                    continue
                for target in compare.review.dev.ARMS:
                    problem = not j and target == "base"
                    rows.append(
                        dict(
                            backend=b,
                            site=s,
                            target=target,
                            own="mixed_hi" if problem else target,
                            shared=target,
                            own_fit_delta="0",
                            own_future_delta="4" if problem else "0",
                            shared_fit_delta="0",
                            shared_future_delta="0",
                        )
                    )
        data[m] = dict(dev_sites=sites, dev_choices=rows)
    choices = compare.development(data)["decisions"]
    orig = {
        (r["scope"], r["model"]): r
        for r in choices
        if r["backend"] == "strict" and r["target"] == "original" and r["method"] == "own"
    }
    assert orig["available", "m48x20"]["wrong_move"] == orig["available", "m48x20"]["future_worse"] == 1
    assert orig["available", "m96x20"]["scored"] == 6 and orig["available", "m96x20"]["planned"] == 7
    assert orig["common", "m48x20"]["scored"] == orig["common", "m96x20"]["correct"] == 6


def test_history_rejects_duplicate_and_substituted_short_examples():
    keys = [(f"s{i}", str(j)) for i in range(58) for j in range(5)]
    years = {f"s{i}": 24 if i < 20 else 6 for i in range(58)}
    examples = [dict(key=k, years=years[k[0]], parts=[1.0] * 5 + [2.0] * 10) for k in keys]
    rows = [
        dict(
            epoch=i // 145 + 1,
            step=i + 1,
            examples=examples[2 * (i % 145) : 2 * (i % 145) + 2],
            loss=0.3,
            norm=1.0,
            update=0.01,
            cpu_s=1.0,
            wall_s=2.0,
        )
        for i in range(1450)
    ]
    fit = dict(
        arms=[str(i) for i in range(5)], history=rows, completed=1450, contract=dict(years=years, total_years=35400)
    )
    result, order = compare.epochs("m48x20", fit)
    assert order == keys * 10 and all(r["carbon"] == 1.0 and r["water_heat"] == 2.0 for r in result)
    examples[0]["years"] = 6
    with pytest.raises(ValueError, match="exposure"):
        compare.epochs("m48x20", fit)
    examples[0]["years"] = 24
    rows[200]["examples"] = rows[201]["examples"]
    with pytest.raises(ValueError, match="exposure"):
        compare.epochs("m48x20", fit)


def test_restart_cost_joins_process_counters_but_not_duplicate_updates(tmp_path):
    folder = tmp_path / "interrupted/m96x20/43"
    folder.mkdir(parents=True)
    run = folder / "run.json"
    w, opt = compare.batch_fit.window_fit.ck_files(2)
    for name in (w, opt):
        (folder / name).write_bytes(name.encode())
    ck = dict(file=w, sha=compare.sha(folder / w), optimizer=opt, optimizer_sha=compare.sha(folder / opt))
    old = dict(
        name="m96x20",
        cpu=8,
        network={"memory": 96},
        contract={"seed": 43},
        initial={},
        starting={},
        source={},
        runtime={},
        physics="fixed",
        completed=2,
        history=[dict(cpu_s=1, wall_s=2)] * 2,
        checkpoints={"2": ck},
        cpu_s=4,
        wall_s=6,
        peak_mib=60,
        peak_private_mib=55,
    )
    run.write_text(json.dumps(old), encoding="utf8")
    fit = dict(
        old,
        completed=3,
        history=old["history"] + [dict(cpu_s=1, wall_s=2)],
        resume=dict(folder=str(folder), report=compare.sha(run), step=2),
        cpu_s=3,
        wall_s=4,
        peak_mib=50,
        peak_private_mib=57,
    )
    assert compare.recorded_cost(fit, tmp_path) == dict(
        segments=2, resume_steps="2", cpu_s=7, wall_s=10, peak_mib=60, peak_private_mib=57
    )
    for changed in (dict(network={"memory": 48}), dict(history=[fit["history"][-1] | {"cpu_s": 2}] * 3)):
        with pytest.raises(ValueError, match="prefix"):
            compare.recorded_cost(fit | changed, tmp_path)
    with pytest.raises(ValueError, match="timing"):
        compare.recorded_cost(fit | {"wall_s": 1}, tmp_path)
    with pytest.raises(ValueError, match="archive"):
        compare.recorded_cost(fit, tmp_path / "other")
    (folder / opt).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        compare.recorded_cost(fit, tmp_path)
    run.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="SHA-256"):
        compare.recorded_cost(fit, tmp_path)

from itertools import product

import pytest

from research.monthly_coarse_graining import bridge_expand_time_report as report
from research.monthly_coarse_graining import bridge_expand_times as trial


def synthetic(added=6):
    sites = {}
    for group, n in (("transfer", 4), ("added", added), ("other_control", 2), ("unavailable", 1)):
        for i in range(n):
            s = f"{group}-{i}"
            sites[s] = dict(site=s, rank=len(sites) + 1, group=group, physical_verified=group != "unavailable")
    rows = []
    for b, seed, kind, (site, spec) in product(report.BACKENDS, trial.SEEDS, trial.KINDS, sites.items()):
        value = 2.0 if kind == "historical" else 1.0
        rows.append(
            dict(
                backend=b,
                seed=seed,
                kind=kind,
                site=site,
                group=spec["group"],
                status="physical_unavailable" if spec["group"] == "unavailable" else "ok",
                reason="",
                training_years=24 if kind == "expand" and spec["group"] == "added" else 6,
                **dict.fromkeys(report.METRICS, value),
            )
        )
    return sites, rows


def select(data, table, **keys):
    return next(row for row in data[table] if all(row[k] == v for k, v in keys.items()))


def test_both_seed_gates_and_diagnostic_groups_separate():
    sites, rows = synthetic()
    data, gate = report.aggregate(sites, rows)
    assert gate["transfer"]["strict_with_signed_support"] and gate["added"]["strict_with_signed_support"]
    other = select(data, "groups", backend="strict", group="other_control")
    unavailable = select(data, "groups", backend="strict", group="unavailable")
    assert other["status"] == "diagnostic_only" and other["passed"] is None
    assert (
        unavailable["status"] == "unavailable" and unavailable["n_planned"] == 1 and unavailable["n_common_sites"] == 0
    )
    # Both backend families keep 2 seeds × 2 model options × every site.
    assert len(data["sites"]) == 8 * len(sites)
    assert len(data["pairs"]) == 4 * len(sites)


def test_strict_missing_seed_cannot_pass_on_available_pairs_or_signed():
    sites, rows = synthetic()
    for r in rows:
        if (r["backend"], r["seed"], r["kind"], r["site"]) == ("strict", 43, "expand", "transfer-3"):
            r.update(status="failed", reason="negative GPP")
    data, gate = report.aggregate(sites, rows)
    one = select(data, "seeds", backend="strict", group="transfer", seed=43)
    group = select(data, "groups", backend="strict", group="transfer")
    assert one["n_paired"] == 3 and one["delta_T"] == -1.0 and not one["passed"]
    assert group["seeds_complete"] == group["seeds_passed"] == 1 and group["n_common_sites"] == 3
    assert not gate["transfer"]["strict"] and gate["transfer"]["signed"]
    assert not gate["transfer"]["strict_with_signed_support"]
    pair = select(data, "pairs", backend="strict", seed=43, site="transfer-3")
    assert not pair["paired"] and pair["expand_reason"] == "negative GPP" and "delta_T" not in pair
    deletion = select(data, "loo", backend="strict", seed=43, excluded="transfer-3")
    assert not deletion["full_original"] and not deletion["removed_paired"]


def test_added_requires_four_admitted_and_more_than_half_improved():
    sites, rows = synthetic(added=3)
    data, gate = report.aggregate(sites, rows)
    assert not gate["added"]["strict"]
    assert select(data, "seeds", backend="strict", group="added", seed=43)["status"] == "insufficient_coverage"
    sites, rows = synthetic(added=6)
    for r in rows:
        if r["kind"] == "expand" and r["group"] == "added" and int(r["site"].split("-")[-1]) >= 3:
            r["T"] = 2.1
    data, gate = report.aggregate(sites, rows)
    one = select(data, "seeds", backend="strict", group="added", seed=43)
    assert one["n_better_T"] == 3 and one["required_better_T"] == 4 and one["delta_T"] < 0 and not one["passed"]
    assert not gate["added"]["strict_with_signed_support"]


def test_full_group_stock_bad_even_if_other_seed_and_t_improve():
    sites, rows = synthetic()
    for r in rows:
        if r["kind"] == "expand" and r["group"] == "transfer" and r["seed"] == 71:
            r["AGB_abs_error"] = 2.1
    data, gate = report.aggregate(sites, rows)
    one = select(data, "seeds", backend="strict", group="transfer", seed=71)
    assert one["n_better_T"] == 4 and one["delta_AGB_abs_error"] == pytest.approx(0.1)
    assert not one["passed"] and not gate["transfer"]["strict"]


def test_readback_failure_has_raw_entry_status_and_no_score(monkeypatch, tmp_path):
    raw = dict(
        status="model_failed",
        physical={"daily": "p"},
        backends={
            "strict": {"status": "failed", "attempt_receipt": "s"},
            "signed": {"status": "ok", "attempt_receipt": "g"},
        },
    )
    refs = {"sites": {"site": {"group": "added", "physical_verified": True}}}
    monkeypatch.setattr(trial, "load_input", lambda *args: ("case", "target", raw["physical"]))

    def fail(*args):
        raise ValueError("archive checksum changed")

    monkeypatch.setattr(report.original, "readback_site", fail)
    out, control = report.review_site(tmp_path, {}, refs, "site", raw, tmp_path, None)
    assert control is None
    assert out["strict"]["raw_status"] == "failed" and out["signed"]["raw_status"] == "ok"
    assert {r["status"] for r in out.values()} == {"readback_failed"}
    assert out["signed"]["attempt"] == "g" and "archive checksum" in out["signed"]["reason"]
    assert all("T" not in r for r in out.values())


def test_run_time_verification_failure_stays_excluded_even_if_readback_now_passes(monkeypatch, tmp_path):
    entry = dict(
        status="verification_failed",
        forecast_status="ok",
        verification_reason="original audit failed",
        physical={"daily": "p"},
        backends={b: {"status": "ok", "attempt_receipt": b} for b in report.BACKENDS},
    )
    refs = {"sites": {"site": {"group": "added", "physical_verified": True}}}
    monkeypatch.setattr(trial, "load_input", lambda *args: ("case", "target", entry["physical"]))
    monkeypatch.setattr(report.original, "readback_site", lambda *args: {})
    out, _ = report.review_site(tmp_path, {}, refs, "site", entry, tmp_path, None)
    assert {v["status"] for v in out.values()} == {"verification_failed"}
    assert {v["readback"] for v in out.values()} == {"original_failure_retained"}
    assert all("T" not in v for v in out.values())


def test_strict_failed_signed_score_remains_separate(monkeypatch, tmp_path):
    import numpy as np

    reference = np.ones((report.long.DAYS, 6))
    forecast = reference.copy()
    forecast[:, 2] += 1
    forecast[:, 3] -= 0.1
    target = {"obs": reference}
    entry = dict(
        status="model_failed",
        physical={"daily": "physical"},
        backends={},
        comparison={"status": "strict_failed_signed_ok", "strict_negative_event": {"clock": 40000, "gpp": -0.001}},
    )
    refs = {"sites": {"site": {"group": "added", "physical_verified": True}}}
    monkeypatch.setattr(trial, "load_input", lambda *args: ("case", target, entry["physical"]))
    strict = dict(status="failed", reason="negative", attempt_receipt="strict")
    signed = dict(
        status="ok",
        attempt_receipt="signed",
        daily="d",
        final="f",
        negative=[{"clock": 40000, "gpp": -0.001}],
        closure={"live_gC": 0.0, "npp_gC": 0.0},
        periods=report.long.periods(reference, forecast),
    )
    monkeypatch.setattr(
        report.original,
        "readback_site",
        lambda *args: {
            "strict": (None, None, strict),
            "signed": ({"obs": forecast}, {"column.clock": report.long.END_CLOCK}, signed),
        },
    )
    out, _ = report.review_site(tmp_path, {}, refs, "site", entry, tmp_path, None)
    assert out["strict"]["status"] == "failed" and out["strict"]["first_negative_clock"] == 40000
    assert "T" not in out["strict"]
    assert out["signed"]["status"] == "ok" and out["signed"]["AGB_abs_error"] == 1
    assert out["signed"]["AGB_error"] == 1 and out["signed"]["BGB_error"] == pytest.approx(-0.1)
    assert out["signed"]["T"] == pytest.approx(sum(out["signed"][k] for k in report.long.OBS) / 6)

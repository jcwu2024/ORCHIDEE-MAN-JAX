"""Synthetic original development scores, choices, signals and six annual stock rows."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_development as dev
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write


def synthetic_inputs(tmp_path, monkeypatch):
    # Keep the actual three-choice loss and physical follow-through; use inexpensive
    # synthetic observations in place of the JAX aggregation in this small fixture.
    monkeypatch.setattr(
        dev.seed_summary.daily_inverse,
        "observe",
        lambda obs: np.tile(np.asarray(obs).reshape(3, 365, 6).mean(axis=1).mean(axis=0), 13),
    )
    folder = tmp_path / "validation"
    folder.mkdir()
    names = ["163", "321", "site3", "site4", "site5", "site6", "site7", "229"]
    roster = dict(group="validation", rows=[dict(site=s, status="admitted" if s != "229" else "failed") for s in names])
    records, labels = {}, {}
    for site in names:
        if site == "229":
            failure = dict(status="physical_failed", reason="original teacher unavailable")
            records[site] = dict(status="physical_failed", **{b: failure.copy() for b in dev.dev.BACKENDS})
            continue
        base = np.tile(np.array([2.0, 1.0, 10.0, 20.0, 0.2, 0.1]), (2190, 1))
        base[:, 2] += np.arange(2190) // 365
        delta = np.array([0.4, 0.0, 2.0, -2.0, 0.0, 0.2])
        raw = dict(base=base, mixed_lo=base - delta, mixed_hi=base + delta)
        pred = {a: v + np.array([0.0, 0.0, 2.0, -3.0, 0.0, 0.0]) for a, v in raw.items()}
        pred["mixed_lo"][:, 2] += 4.0
        windows = dev.seed_summary.choices.observations(raw)
        proof = dict(site=site, original="physical")
        labels[site] = raw, proof, windows
        records[site] = dict(status="physically_admitted", reference=proof)
        score = dev.shared_score.score(raw, pred)
        for backend in dev.dev.BACKENDS:
            attempts = {}
            for arm in dev.ARMS:
                failed = (site, backend, arm) in (("163", "strict", "mixed_hi"), ("321", "signed", "base"))
                if failed:
                    attempts[arm] = dict(status="failed", reason="synthetic scientific failure")
                    continue
                path = folder / site / backend / (arm + ".npz")
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path,
                    obs=pred[arm],
                    clock=dev.annual.long.CLOCK + 48 * np.arange(1, 2191),
                    **{"carbon.valid": np.ones(2190, dtype=bool)},
                )
                attempts[arm] = dict(status="ok", daily=sha(path))
            complete = all(r["status"] == "ok" for r in attempts.values())
            item = dict(status="ok" if complete else "model_failed", arms=attempts)
            if complete:
                item["score"] = score
            if attempts["base"]["status"] == "ok":
                item["base"] = dict(shared_scale_error=score["trajectory"]["base"])
                item["B"] = sum(score["trajectory"]["base"].values()) / 6
            records[site][backend] = item
    monkeypatch.setattr(dev.seed_summary, "targets", lambda root, ident: (roster, labels))
    fit = tmp_path / "fit"
    fit.mkdir()
    write(fit / "run.json", {"fixture": "fit"})
    fit_digest = sha(fit / "run.json")
    write(fit / "complete.json", {"run": fit_digest})
    ident, name, seed = {"backend": "cpu"}, "future-extension-15", 43
    ck = dict(report=fit_digest, weights="synthetic")
    record = dict(
        name=name,
        kind="validation",
        seed=seed,
        fit=ck,
        runtime=ident,
        roster=roster,
        sites=records,
        arms=list(dev.ARMS),
        training_windows={},
    )
    write(folder / "run.json", record)
    digest = sha(folder / "run.json")
    write(folder / "complete.json", {"run": digest})
    evidence = dict(
        name=name,
        seed=seed,
        kind="validation",
        rehash=True,
        fit=ck,
        training_windows={},
        forecasts={"validation": {"path": str(folder.resolve()), "run": digest}},
        proof={str(folder.resolve()): digest, str(fit.resolve()): fit_digest},
        seals={str(folder.resolve()): sha(folder / "complete.json"), str(fit.resolve()): sha(fit / "complete.json")},
        independent={},
        successful=40,
    )
    return name, seed, ident, record, evidence, folder, labels


def test_original_choices_signals_and_partial_base_annual_stocks(tmp_path, monkeypatch):
    name, seed, ident, record, evidence, _, labels = synthetic_inputs(tmp_path, monkeypatch)
    tables = dev.tables(tmp_path, name, seed, ident, record, evidence)
    assert {k: len(v) for k, v in tables.items()} == dict(dev_sites=16, dev_choices=36, dev_signals=144, dev_annual=192)
    for rows in tables.values():
        assert all(tuple(r) == tuple(rows[0]) and r["model"] == name and r["seed"] == seed for r in rows)
    states = {(r["site"], r["backend"]): r for r in tables["dev_sites"]}
    partial = states["163", "strict"]
    assert partial["status"] == "model_failed" and partial["A"] is None and partial["B"] is None
    assert partial["available_base_B"] is not None and partial["AGB_base_trajectory"] is not None
    assert partial["reference_signs"] == 12 and partial["reference_informative_signs"] > 0
    assert partial["eligible_signs"] is None and partial["right_signs"] is None
    assert states["229", "strict"]["status"] == "physical_failed" and states["229", "signed"]["reference_signs"] == 0
    selected = {(r["site"], r["backend"], r["target"]): r for r in tables["dev_choices"]}
    for site, backend in (("163", "signed"), ("321", "strict")):
        for arm in dev.ARMS:
            row = selected[site, backend, arm]
            assert row["physical"] == arm and "own_future_delta" in row and "shared_future_delta" in row
    score = record["sites"]["163"]["signed"]["score"]
    signals = [r for r in tables["dev_signals"] if (r["site"], r["backend"]) == ("163", "signed")]
    assert len(signals) == 12
    for row in signals:
        expected = score["signals"][row["arm"]][row["variable"]]
        assert all(row[k] == expected[k] for k in expected)
    assert any(not r["informative"] for r in signals)
    assert states["163", "signed"]["eligible_signs"] == sum(r["informative"] for r in signals)
    assert states["163", "signed"]["right_signs"] == sum(r["informative"] and r["same_direction"] for r in signals)
    years = {(r["site"], r["backend"], r["year"], r["variable"]): r for r in tables["dev_annual"]}
    annual = years["163", "strict", 1968, "AGB"]
    assert annual["physical"] == labels["163"][0]["base"][-1, 2] and annual["error"] == 2.0
    assert annual["status"] == "model_failed" and annual["base_status"] == "ok"
    annual = years["321", "signed", 1963, "BGB"]
    assert annual["physical"] == 20.0 and annual["predicted"] is None and annual["error"] is None
    annual = years["229", "signed", 1963, "AGB"]
    assert annual["physical"] is None and annual["predicted"] is None


def test_unreviewed_or_changed_forecast_is_rejected(tmp_path, monkeypatch):
    name, seed, ident, record, evidence, folder, _ = synthetic_inputs(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="independently read back"):
        dev.tables(tmp_path, name, seed, ident, record, evidence | {"rehash": False})
    # Partial-base data are also read and checked, although they have no complete three-arm score.
    path = folder / "163" / "strict" / "base.npz"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="archive digest"):
        dev.tables(tmp_path, name, seed, ident, record, evidence)

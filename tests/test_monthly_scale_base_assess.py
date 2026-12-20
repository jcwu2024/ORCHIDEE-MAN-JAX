from pathlib import Path
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import scale_base_assess as assess


def roster(sites):
    return dict(group="train", rows=[dict(site=s, status="admitted") for s in sites])


def fit_meta(task, mode, sites, step=503):
    return dict(
        task=task,
        mode=mode,
        completed=step,
        roster=roster(sites),
        physics=assess.window_long.long_panel.PHYSICS,
        arms=list(assess.weak_directions.FIT_ARMS),
        contract=dict(years={s: 24 if mode == "extended" and s in assess.window_long.MAIN else 6 for s in sites}),
    )


def expanded_sites():
    return [*assess.window_long.MAIN, *(f"extra{i}" for i in range(50))]


def test_actual_checkpoint_and_registered_long_tasks():
    sites = expanded_sites()
    assert len(sites) == 58
    assert assess.training_sites(fit_meta("expanded", "extended", sites), "long") == set(sites)
    assert assess.training_sites(fit_meta("expanded", "short", sites), "long") == set(sites)
    assert assess.training_sites(fit_meta("matched", "short", sites, step=730), "long") == set(sites)
    assert assess.training_sites(fit_meta("10A", "short", sites[:10]), "validation") == set(sites[:10])
    with pytest.raises(ValueError, match="58-site"):
        assess.training_sites(fit_meta("10B", "short", sites[:10]), "long")
    with pytest.raises(ValueError, match="eligible final"):
        assess.training_sites(fit_meta("matched", "extended", sites), "validation")
    wrong = fit_meta("expanded", "extended", sites)
    wrong["contract"]["years"][sites[0]] = 6
    with pytest.raises(ValueError, match="training windows"):
        assess.training_sites(wrong, "long")


def test_reference_roster_is_original_and_contained(monkeypatch):
    sites = expanded_sites()
    original = roster(sites[:29])
    root = Path("oldroot")

    def original_only(panel, group):
        assert panel == root / assess.window_long.PANEL and group == "train"
        return original

    monkeypatch.setattr(assess.shared_data, "roster", original_only)
    assert assess.reference_roster(root, set(sites)) is original
    with pytest.raises(ValueError, match="29 must be"):
        assess.reference_roster(root, set(sites[1:]) | {"replacement"})


def test_development_roster_only_opens_validation_and_rejects_overlap(monkeypatch):
    panel = Path("fixedpanel")
    rows = [dict(site=f"v{i}", status="admitted" if i < 7 else "excluded") for i in range(8)]
    development = dict(group="validation", prefix=None, rows=rows)

    def development_only(path, group):
        assert path == panel and group == "validation"
        return development

    monkeypatch.setattr(assess.shared_data, "roster", development_only)
    assert assess.development_roster(panel, {"train1"}) is development
    with pytest.raises(ValueError, match="disjoint training"):
        assess.development_roster(panel, {"v1"})


def test_validation_reuses_forecasts_before_teacher_and_keeps_scores(monkeypatch):
    case = SimpleNamespace(origin={"case": "original"})
    row = dict(site="validation", status="admitted")
    receipts = {b: {} for b in assess.BACKENDS}
    estimates = {b: object() for b in assess.BACKENDS}
    comparison, actual, labels = {"matched": 3}, object(), {"base": "truth"}
    order = []

    def forecast(initial, site, predictors, dest, history):
        assert initial is case and site is row and history == {}
        order.append("forecast")
        return receipts, estimates, comparison

    def teacher(panel, site, initial, physics):
        assert order == ["forecast"] and initial is case and site is row
        order.append("reference")
        return actual, labels

    def score(truth, estimate, receipt):
        assert truth is actual and order == ["forecast", "reference"]
        backend = next(b for b in assess.BACKENDS if estimates[b] is estimate)
        assert receipt is receipts[backend]
        return dict(status="ok", B=1.0, score={"D": 0.2})

    monkeypatch.setattr(assess.shared_data, "load_case", lambda *a: case)
    monkeypatch.setattr(assess.window_assess, "forecasts", forecast)
    monkeypatch.setattr(assess.window_assess, "reference", teacher)
    monkeypatch.setattr(assess.window_assess, "score_entry", score)
    result = assess.validation_site(None, row, None, None, None, Path("unused"))
    assert result["reference"] is labels and result["comparison"] is comparison
    assert result["strict"]["B"] == result["signed"]["B"] == 1.0


def test_validation_keeps_physical_failure_and_technical_reason(monkeypatch):
    rejected = dict(site="excluded", status="excluded", reason="original physical admission")
    result = assess.validation_site(None, rejected, None, None, None, None)
    assert result["strict"]["status"] == result["signed"]["status"] == "physical_excluded"

    case = SimpleNamespace(origin={"case": "original"})
    row = dict(site="v", status="admitted")
    receipts = {b: {} for b in assess.BACKENDS}
    monkeypatch.setattr(assess.shared_data, "load_case", lambda *a: case)
    monkeypatch.setattr(assess.window_assess, "forecasts", lambda *a: (receipts, {}, {}))

    def fail(*args):
        raise OSError("bad truth receipt")

    monkeypatch.setattr(assess.window_assess, "reference", fail)
    result = assess.validation_site(None, row, None, None, None, None)
    assert result["status"] == "verification_failed"
    assert result["reason"] == "OSError: bad truth receipt"
    assert result["strict"]["status"] == "verification_failed" and result["strict"]["arms"] == {}
    assert result["signed"]["status"] == "verification_failed"


def test_long_routes_original_extension_and_original_failure(monkeypatch):
    root, dest = Path("fixed"), Path("unused")
    orig, added, failed = assess.window_long.MAIN[0], assess.window_long.EXTRA, assess.window_long.OLD_FAILURE
    old, new = {orig: {"receipt": "old"}, failed: {"receipt": "failed"}}, {added: ("row", "receipt")}
    case, target, proof = object(), object(), {"study": "mock"}
    events = []

    def original(r, site, receipt, ident):
        assert r == root and site == orig and receipt == old[orig]
        events.append("original")
        return case, target, proof

    def extension(r, row, receipt, selection, ident):
        assert r == root and (row, receipt) == new[added] and selection == "frozen"
        events.append("extension")
        return case, target, proof

    def evaluator(initial, truth, predictors, output):
        assert initial is case and truth is target and output == dest
        events.append("evaluate")
        return {"status": "ok", "backends": {"strict": {"status": "ok"}}}

    monkeypatch.setattr(assess.window_long, "old_input", original)
    monkeypatch.setattr(assess.window_long, "new_input", extension)
    monkeypatch.setattr(assess.window_long, "evaluate", evaluator)
    manifest = {"extension_selection": "frozen"}
    first = assess.long_site(root, orig, old, new, manifest, None, None, dest)
    extra = assess.long_site(root, added, old, new, manifest, None, None, dest)
    failure = assess.long_site(root, failed, old, new, manifest, None, None, dest)
    assert events == ["original", "evaluate", "extension", "evaluate"]
    assert first["role"] == "main" and extra["role"] == "additional"
    assert first["physical"] is proof and extra["physical"] is proof
    assert failure == dict(status="physical_failed", physical=old[failed], role="original_physical_failure")

    def score_failed(*args):
        raise AssertionError("changed source clock")

    monkeypatch.setattr(assess.window_long, "evaluate", score_failed)
    result = assess.long_site(root, orig, old, new, manifest, None, None, dest)
    assert result["status"] == "verification_failed"
    assert result["reason"] == "AssertionError: changed source clock"
    assert result["physical"] is proof

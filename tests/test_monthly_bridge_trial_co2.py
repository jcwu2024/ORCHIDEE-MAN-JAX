from copy import deepcopy
from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_trial_co2 as r


def context_fixture():
    long = [f"long-{i}" for i in range(8)]
    short = [r.LONG_DIAGNOSTIC, *(f"short-{i}" for i in range(11))]
    spare = [f"fit-other-{i}" for i in range(14)]
    fit = list(r.COVERAGE_SITES) + spare
    return dict(groups=dict(long=long, short=short), fit_sites=fit, data=SimpleNamespace(extended=long), spare=spare)


def model_fixture(name):
    context = context_fixture()
    long = context["groups"]["long"]
    short = context["groups"]["short"]
    years = {s: 6 for s in long + short + context["fit_sites"]}
    years.update(dict.fromkeys(long, 24))
    if name in ("high20", "blend20", "joint20"):
        years.update(dict.fromkeys([r.LONG_DIAGNOSTIC, *context["spare"][:11]], 24))
    rotated = list(r.COVERAGE_SITES) if name in ("high8", "high20", "blend20") else []
    meta = dict(
        completed=232,
        phase=name,
        objective="joint",
        contract=dict(years=years, rotated_sites=rotated, protocol=r.PLAN_SHA),
    )
    return context, meta, dict(step=232)


@pytest.mark.parametrize("name", ("high8", "high20", "blend20", "joint20", "joint"))
def test_diagnostic_years_and_concentration_training_roster(name):
    context, meta, ck = model_fixture(name)
    years = r.diagnostic_scope(name, meta, ck, context)
    assert len(years) == 20
    assert years[r.LONG_DIAGNOSTIC] == (24 if name in ("high20", "blend20", "joint20") else 6)
    assert all(years[s] == 24 for s in context["groups"]["long"])
    assert not set(meta["contract"]["rotated_sites"]) & set(years)


def test_rejects_changed_coverage_order_or_025_exposure():
    context, meta, ck = model_fixture("high20")
    altered = deepcopy(meta)
    altered["contract"]["rotated_sites"].reverse()
    with pytest.raises(ValueError, match="fixed 24-station"):
        r.diagnostic_scope("high20", altered, ck, context)
    altered = deepcopy(meta)
    altered["contract"]["years"][r.LONG_DIAGNOSTIC] = 6
    altered["contract"]["years"][context["spare"][-1]] = 24
    with pytest.raises(ValueError, match="025 original CO2"):
        r.diagnostic_scope("high20", altered, ck, context)


def test_model_path_and_source_do_not_depend_on_registry_wide_hash(tmp_path):
    assert r.location(tmp_path, "high20", 43) == tmp_path / r.BASE / "high20" / "co2" / "43"
    assert "bridge_trials" not in r.source_ids()
    with pytest.raises(ValueError, match="registered CO2 model"):
        r.location(tmp_path, "../escape", 43)


def test_new_forecast_seal_checks_model_and_protocol(monkeypatch, tmp_path):
    name, seed = "high20", 43
    context, meta, ck = model_fixture(name)
    meta.update(physics="physics", parameters=34512)
    ident = {"synthetic": True}
    model = (tmp_path / "fit", meta, ck, {})
    monkeypatch.setattr(r, "accepted_model", lambda *args: model)
    fields = dict(kind=name, seed=seed, name=name, parameters=34512, checkpoint=ck, trial_proof={})
    monkeypatch.setattr(r, "fit_fields", lambda *args: fields)
    monkeypatch.setattr(r, "source_ids", lambda: {"reader": "source"})
    monkeypatch.setattr(r.forecast, "check_scope", lambda record, context: None)
    monkeypatch.setattr(r.forecast, "summary", lambda record: {"complete": 20})
    monkeypatch.setattr(r.forecast, "storage", lambda folder: {"files": 0})
    monkeypatch.setattr(r.forecast.seed_assess, "fingerprints", lambda *args: {})
    folder = r.location(tmp_path, name, seed)
    folder.mkdir(parents=True)
    record = dict(
        **fields,
        plan=r.PLAN_SHA,
        reference_plan=r.forecast.PLAN_SHA,
        source=r.source_ids(),
        runtime=ident,
        environment=r.ENV,
        physics="physics",
        backend="cpu",
        precision="float64",
        group="train",
        parameter_names=list(r.forecast.PARAMS),
        channels=list(r.forecast.OBS),
        factors=list(r.forecast.FACTORS),
        years=list(r.forecast.YEARS),
        summary={"complete": 20},
        storage={"files": 0},
    )
    r.write(folder / "run.json", record)
    r.write(folder / "complete.json", r.forecast.seal(name, seed, r.digest(folder / "run.json")))
    assert r.sealed(tmp_path, name, seed, ident, context)[0]["checkpoint"] == ck
    record["plan"] = "changed"
    r.write(folder / "run.json", record)
    r.write(folder / "complete.json", r.forecast.seal(name, seed, r.digest(folder / "run.json")))
    with pytest.raises(ValueError, match="source identity"):
        r.sealed(tmp_path, name, seed, ident, context)

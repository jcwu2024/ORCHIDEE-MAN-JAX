import json

import numpy as np
import pytest

from research.monthly_coarse_graining import independent_response as base
from research.monthly_coarse_graining import training_secants as study
from research.monthly_coarse_graining.shared_data import Case


def test_training_prefix_includes_source_failure_and_excludes_development():
    rows = [dict(site=str(i), status="admitted", receipt=str(i)) for i in range(7)]
    rows.append(dict(site="7", status="failed", receipt="failure"))
    roster = dict(group="train", prefix=8, rows=rows)
    entries = [dict(site="dev", role="development", status="admitted")]
    entries += [dict(site=str(i), role="train", status="admitted") for i in range(7)]
    entries.append(dict(site="7", role="train", status="upstream_failed", upstream=dict(label_receipt="failure")))
    entries.append(dict(site="holdout", role="test", status="admitted"))
    assert [row["site"] for _, row in study.training_entries(roster, dict(sites=entries))] == list(map(str, range(8)))
    entries[-2]["upstream"]["label_receipt"] = "wrong"
    with pytest.raises(ValueError, match="source failure"):
        study.training_entries(roster, dict(sites=entries))


def test_forecast_interventions_are_blind_and_keep_failures():
    from collections import namedtuple

    Site = namedtuple("Site", "arjv")
    params = np.array([50.0, 0.05, 0.3, 80.0])
    case = Case(Site(np.array(2.875)), object(), params, object(), {})
    calls = []

    def predictor(changed, values):
        calls.append((changed, values))
        assert changed.state is case.state and changed.days is case.days
        if len(calls) == 2:
            raise FloatingPointError("synthetic failure")
        return None, {"obs": np.broadcast_to(values[0], (2190, 6))}, {"total": {}}

    prediction, attempts, configs = study.forecasts(case, predictor)
    assert len(calls) == len(base.ARM_NAMES) == 13
    assert len(prediction) == 12 and attempts["vc90"]["status"] == "failed"
    assert float(configs["vc110"]["arjv"]) == 2.875
    assert float(configs["linked_plus"]["arjv"]) == pytest.approx(100 / 55 + 0.875)
    assert configs["resp_plus"]["parameters"][1] == pytest.approx(0.0575)
    assert case.site.arjv == 2.875
    np.testing.assert_array_equal(case.params, params)


def test_channel_responses_sign_and_temporal_window_use_physical_scales():
    h = base.PAIRS["vc_fixed"][2]
    values = np.full((2190, 6), 10.0)
    response = np.tile(np.array([2.0, 3.0, 4.0, 5.0, 1.0, 0.0]), (2190, 1))
    actual = dict(base=values, vc90=values - h * response, vc110=values + h * response)
    q = response.copy()
    q[1095:] *= -2
    forecast = dict(base=values + 5, vc90=values + 5 - h * q, vc110=values + 5 + h * q)
    report = study.channel_responses(actual, forecast)
    first = report["first_three"]["vc_fixed"]
    last = report["last_three"]["vc_fixed"]
    assert first["GPP"]["period_rmse"] == pytest.approx(0)
    assert first["AGB"]["physical"] == pytest.approx(4)
    assert first["AGB"]["informative"] and first["AGB"]["same_direction"]
    assert last["AGB"]["forecast"] == pytest.approx(-8)
    assert last["AGB"]["cosine"] == pytest.approx(-1)
    assert last["AGB"]["norm_ratio"] == pytest.approx(2)
    assert last["AGB"]["normalized_rmse"] == pytest.approx(1.2)
    assert not first["resp_growth"]["informative"]
    assert study.statistic([None])["n"] == 0


def test_larger_training_roster_and_injected_backend(tmp_path):
    train = dict(group="train", selection=study.shared.SELECTION, prefix=8, rows=[{"site": i} for i in range(8)])
    roster = train | {"prefix": None, "rows": [{"site": i} for i in range(32)]}
    required = study.package.SOURCES + ("compact_run", "daily_boundary", "daily_fit", "daily_reduced", "daily_canopy")
    meta = dict(
        roster=roster,
        physics="tree",
        source=study.scripts(required),
        kind="joint",
        days=2190,
        completed=12,
        checkpoints={"12": {"sha": "weights"}},
        network={"seed": 17},
    )
    raw = json.dumps(meta).encode()
    (tmp_path / "run.json").write_bytes(raw)
    (tmp_path / "complete.json").write_text(json.dumps(dict(run=study.sha(raw), updates=12)))

    class Backend:
        name = "injected"
        sources = ("training_secants",)

        def __init__(self, folder, ck):
            self.ck = ck

    predictor, key, details = study.verified_predictor(tmp_path, None, train, "tree", Backend)
    assert predictor.ck == key["fit"] and key["fit"]["weights"] == "weights"
    assert details["roster"] == roster
    wrong = train | {"rows": [{"site": i + 1} for i in range(8)]}
    with pytest.raises(ValueError, match="training prefix identity"):
        study.verified_predictor(tmp_path, None, wrong, "tree", Backend)

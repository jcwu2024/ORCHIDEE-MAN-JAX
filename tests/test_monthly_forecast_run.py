import pytest

from research.monthly_coarse_graining import forecast_run as trial


def test_supported_groups_and_missing_stations():
    assert trial.groups("validation") == ("mixed",)
    assert trial.groups("weak") == ("vc_fixed", "resp", "alloc", "residence")
    with pytest.raises(ValueError):
        trial.groups("test")
    result = trial.diagnose("weak", "sample", {}, {"base": None}, None, {})
    assert result == dict.fromkeys(trial.groups("weak"), dict(status="model_failed"))


@pytest.mark.parametrize("method, selected", [("own", "base"), ("shared", "mixed_hi"), ("own", "tie")])
def test_recompute_every_previous_finite_choice_and_physical_cost(method, selected):
    row = dict(
        prediction="finite",
        residual=method,
        selected=selected,
        fit_delta=None if selected == "tie" else -8.5,
        future_delta=None if selected == "tie" else 10.0,
    )
    reference = {
        method: selected,
        method + "_fit_delta": "" if selected == "tie" else "-8.5",
        method + "_future_delta": "" if selected == "tie" else "10.0",
    }
    trial.same_choice(reference, row)
    with pytest.raises(ValueError):
        trial.same_choice(reference, dict(row, selected="other"))
    with pytest.raises(ValueError):
        trial.same_choice(reference, dict(row, future_delta=-1))

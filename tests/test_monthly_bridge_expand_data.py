"""B15 training roster, partial failures and time boundary tests."""

import copy

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_expand_data as data


def cases(n=4):
    sites = [f"{i:03d}.0-089.0" for i in range(58)]
    plan = dict(
        order=sites[14:26],
        anchors=sites[:8],
        transfer=sites[8:12],
        excluded=sites[12:14],
        label_days=8760,
        training_years=[1963, 1986],
    )
    rows = [dict(site=s, rank=i + 5) for i, s in enumerate(plan["order"])]
    entries = []
    for i, row in enumerate(rows):
        s = row["site"]
        entry = dict(**row, selection=data.SELECTION, status="physical_failed")
        if i < n:
            path = f"sites/{s}/attempt-01"
            training = dict(site=s, case="x", report="r", arms=dict.fromkeys(data.ARMS, "sha"))
            entry.update(
                status="admitted",
                input=path,
                attempt=path,
                physical_attempt=path,
                attempts=[{}],
                physical_verified=True,
                physical_case="x",
                training=training,
                arm_status=dict.fromkeys(data.ARMS, "admitted"),
            )
            entry.update(training)
        entries.append(entry)
    return (
        sites,
        plan,
        rows,
        dict(
            selection=data.SELECTION,
            denominator=12,
            counts=dict(admitted=n),
            planned_arms=60,
            admitted_arms=n * 5,
            rows=entries,
        ),
    )


@pytest.mark.parametrize(
    "failure", ["duplicate", "small", "held", "wrong_site", "missing_arm", "no_control", "overrun", "failed_data"]
)
def test_reject_invalid_admission(failure):
    _, plan, rows, summary = cases(3 if failure == "small" else 4)
    entries = summary["rows"]
    if failure == "duplicate":
        entries[-1] = entries[0]
    if failure == "held":
        plan["transfer"][0] = rows[0]["site"]
    if failure == "wrong_site":
        entries[0]["training"]["site"] = rows[1]["site"]
    if failure == "missing_arm":
        entries[0]["training"]["arms"].pop("base")
    if failure == "no_control":
        entries[0]["physical_verified"] = False
    if failure == "overrun":
        plan["label_days"] += 1
    if failure == "failed_data":
        entries[-1]["input"] = "extra"
    with pytest.raises(ValueError):
        data.check_slots(plan, rows, summary)


def test_preserve_ordinary_and_nonadmitted(monkeypatch, tmp_path):
    sites, plan, rows, summary = cases()
    monkeypatch.setattr(data.study, "plan_contract", lambda p: (plan, data.SELECTION, rows))
    monkeypatch.setattr(data.reference, "load_sealed", lambda p, name: (summary, "digest"))
    monkeypatch.setattr(data, "check_short", lambda *args: None)
    years = {s: 24 if s in plan["anchors"] else 6 for s in sites}
    source = {k: 1 for s in sites for k in ((s, 6), (s, years[s]))}
    original = copy.deepcopy(source)
    inputs = ({"expanded": sites}, source, {"short": "test"})
    result, new = data.augment(tmp_path, inputs, years, summary, "digest")
    assert source == original and inputs[2] == {"short": "test"}
    assert years == {s: 24 if s in plan["anchors"] else 6 for s in sites}
    assert list(years) == list(new)
    assert set(result[1]) - set(source) == {(s, 24) for s in sites[14:18]}
    assert sum(new.values()) * 50 == 24600 + 900 * 4
    assert all(new[s] == years[s] for s in sites[18:])
    assert result[1][sites[14], 24][0] == "new_long"
    assert result[2]["expansion"] == "digest"
    summary["rows"][0].update(input="../outside", attempt="../outside", physical_attempt="../outside")
    with pytest.raises(ValueError, match="path"):
        data.augment(tmp_path, inputs, years, summary, "digest")


def test_prefix_checks_restart_days_values_and_mask():
    def sample(days):
        return 1, 2, 3, (np.arange(days), np.zeros(days, dtype=bool)), np.ones((days, 2))

    a, b = sample(2190), sample(8760)
    b[-1][2190, 0] += 3
    assert data.check_prefix(a, b)["max_abs"] == 0.0
    b[-1][2189, 0] += 1e-7
    with pytest.raises(ValueError, match="prefix"):
        data.check_prefix(a, b)
    b = sample(8760)
    b[3][1][0] = True
    with pytest.raises(ValueError, match="prefix"):
        data.check_prefix(a, b)
    with pytest.raises(ValueError, match="1986"):
        data.check_prefix(a, sample(8761))

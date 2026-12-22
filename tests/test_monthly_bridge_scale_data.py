"""C1 training scope and failure handling, without physical execution."""

import pytest

from research.monthly_coarse_graining import bridge_scale_data as data


def fixture(n=10):
    sites = [f"{i:03d}.0-089.0" for i in range(58)]
    plan = dict(
        order=sites[26:42],
        anchors=sites[:8],
        previous=sites[8:20],
        transfer=sites[20:24],
        excluded=sites[24:26],
        label_days=8760,
        training_years=[1963, 1986],
        forecast_years=[1987, 2010],
        parent=data.previous.SELECTION,
    )
    rows = [dict(site=s, rank=i + 17) for i, s in enumerate(plan["order"])]
    entries = []
    for i, row in enumerate(rows):
        site = row["site"]
        item = dict(**row, selection=data.SELECTION, physical_verified=False, status="physical_failed")
        if i < n:
            path = f"sites/{site}/attempt-01"
            training = dict(site=site, case="case", report="label", arms=dict.fromkeys(data.ARMS, "digest"))
            item.update(
                **training,
                training=training,
                physical_case="case",
                status="admitted",
                attempts=[{}],
                attempt=path,
                input=path,
                physical_attempt=path,
                physical_verified=True,
                control={},
                arm_status=dict.fromkeys(data.ARMS, "admitted"),
            )
        entries.append(item)
    summary = dict(
        rows=entries,
        counts=dict(admitted=n),
        selection=data.SELECTION,
        denominator=16,
        planned_arms=80,
        admitted_arms=n * 5,
    )
    return sites, plan, rows, summary


@pytest.mark.parametrize(
    "bad", ["transfer", "previous", "rank", "selection", "failed", "arm", "clock", "label", "count"]
)
def test_reject_bad_extra(bad):
    _, plan, rows, summary = fixture(7 if bad == "count" else 10)
    first = summary["rows"][0]
    if bad in ("transfer", "previous"):
        plan[bad][0] = first["site"]
    if bad == "rank":
        rows[0]["rank"] = 1
    if bad == "selection":
        first["selection"] = data.previous.SELECTION
    if bad == "failed":
        summary["rows"][-1]["training"] = {}
    if bad == "arm":
        first["arms"].pop("base")
    if bad == "clock":
        plan["training_years"][1] = 1987
    if bad == "label":
        first["training"]["case"] = "unrelated"
    with pytest.raises(ValueError):
        data.check_slots(plan, rows, summary)


@pytest.mark.parametrize("n", [8, 16])
def test_added_windows_only(tmp_path, monkeypatch, n):
    sites, plan, rows, summary = fixture(n)

    def readback(folder, selected, selection, rehash):
        assert data.teacher.engine.roster is data.roster
        assert selected == rows and selection == data.SELECTION and not rehash
        return summary

    monkeypatch.setattr(data.roster, "plan_contract", lambda _: (plan, data.SELECTION, rows))
    monkeypatch.setattr(data.teacher.engine, "load_sealed", lambda *args: (summary, "receipt"))
    monkeypatch.setattr(data.teacher.engine, "summary", readback)
    monkeypatch.setattr(data.previous, "check_short", lambda root, row, entry: None)
    years = {s: 24 if i < 20 else 6 for i, s in enumerate(sites)}
    paths = {(s, y): 1 for s in sites for y in (6, years[s])}
    inputs = ({"expanded": sites}, paths, dict(expansion=data.PARENT))
    (_, new, evidence), longer, seal = data.augment(tmp_path, inputs, years)
    assert seal == evidence["scale_teacher"] == "receipt" and "scale_teacher" not in inputs[2]
    assert len(new) == len(paths) + n == 78 + n
    assert data.teacher.engine.roster is data.roster.prior
    for i, site in enumerate(sites):
        raised = 26 <= i < 26 + n
        assert (longer[site] == 24) == (i < 20 or raised)
        assert years[site] == (24 if i < 20 else 6)
        assert new[site, 6] == paths[site, 6]
        if raised:
            label = new[site, 24]
            assert label[0] == "new_long" and label[1] == label[2]
            assert set(label[3]) == {"site", "case", "report", "arms"}
    inputs[2]["expansion"] = "changed"
    with pytest.raises(ValueError, match="B15"):
        data.augment(tmp_path, inputs, years)


def test_failed_control_is_not_a_forecast(tmp_path, monkeypatch):
    sites, plan, rows, summary = fixture()
    entry = summary["rows"][-1]
    entry["receipt_sha256"] = "seal"
    record = {k: v for k, v in entry.items() if k != "receipt_sha256"}
    monkeypatch.setattr(data.roster, "plan_contract", lambda _: (plan, data.SELECTION, rows))
    monkeypatch.setattr(data.teacher.engine, "load_sealed", lambda *args: (summary, "receipt"))
    monkeypatch.setattr(data.teacher.engine, "validate_site", lambda *a, **kw: (record, "seal"))
    case, target, proof = data.load_input(tmp_path, entry["site"], {})
    assert case is target is None and proof["status"] == "physical_failed"
    with pytest.raises(ValueError, match="registered"):
        data.load_input(tmp_path, sites[0], {})

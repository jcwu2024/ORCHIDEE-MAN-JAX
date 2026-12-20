from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import scale2_teacher as teacher

ROW = dict(site="273.0-109.0", rank=1)
SELECTION = "b" * 64


def test_stage_scope_48_years_base_and_independent_labels(tmp_path):
    args = SimpleNamespace(root=tmp_path, output=tmp_path)
    attempt = teacher.attempt_path(tmp_path, ROW, 1)
    module, flags, marker = teacher.stage_spec(args, ROW, attempt, "weather")
    assert module == "compact_driver"
    assert flags[flags.index("--days") + 1 :] == ["365"] * 48
    assert str(tmp_path / teacher.roster.OLD / "bundles" / ROW["site"]) in flags
    module, flags, marker = teacher.stage_spec(args, ROW, attempt, "control")
    assert module == "compact_run" and flags[flags.index("--days") + 1] == "17520"
    assert flags[flags.index("--scale") + 1 :] == ["1", "1", "1", "1"]
    module, flags, marker = teacher.stage_spec(args, ROW, attempt, "labels")
    assert module == "scale2_teacher" and flags[flags.index("--site") + 1] == ROW["site"]
    with pytest.raises(ValueError):
        teacher.attempt_path(tmp_path, dict(site="../unknown", rank=1), 1)


def test_same_site_technical_retry_preserves_physical_failure(tmp_path, monkeypatch):
    args = SimpleNamespace(output=tmp_path)
    called = []

    def execute(options, row, selection, number):
        called.append((row["site"], number))
        folder = teacher.attempt_path(options.output, row, number)
        folder.mkdir(parents=True)
        (folder / "failure.log").write_text(f"failure {number}")
        return teacher.attempt_report(
            options,
            row,
            selection,
            number,
            folder,
            [],
            "technical_failed" if number == 1 else "physical_failed",
            "worker interrupted" if number == 1 else "warm branch",
            {},
        )

    monkeypatch.setattr(teacher, "execute", execute)
    result = teacher.site(args, ROW, SELECTION)
    assert called == [(ROW["site"], 1), (ROW["site"], 2)]
    assert result["status"] == "physical_failed" and "training" not in result
    assert set(result["arm_status"].values()) == {"not_attempted"}
    assert teacher.site(args, ROW, SELECTION) == result
    assert called == [(ROW["site"], 1), (ROW["site"], 2)]
    report = teacher.summary(tmp_path, [ROW], SELECTION)
    assert report["planned_arms"] == 5 and report["admitted_arms"] == 0 and report["arm_counts"]["not_attempted"] == 5
    (teacher.attempt_path(tmp_path, ROW, 1) / "failure.log").write_text("changed")
    with pytest.raises(ValueError):
        teacher.validate_site(tmp_path, ROW, SELECTION)

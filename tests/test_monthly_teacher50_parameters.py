import csv
import io

import pytest

from research.monthly_coarse_graining import teacher50_parameters as design


def test_published_arm_coverage_and_design_rank():
    data = design.TABLE.read_text(encoding="utf8")
    rows = {(r["group"], r["axis"]): r for r in csv.DictReader(io.StringIO(data), delimiter="\t")}
    assert len(rows) == 18
    for group, sites, outside in (("admitted58", 58, 69), ("additional26", 26, 21), ("candidate84", 84, 90)):
        row = rows[group, "ANY_AXIS"]
        assert (int(row["n_sites"]), int(row["site_arm_count_outside"])) == (sites, outside)
    ranks = design.arm_rank(design.HERE)
    assert [ranks[k]["rank"] for k in ("train", "all_current", "proposed_minimum")] == [2, 3, 4]


def test_envelope_counts_a_joint_excursion_once_and_preserves_rounded_base():
    sites = ("single",)
    values = {"single": (70.0, 0.3, 0.4, 5.0023366, 100 / 70 + 0.875)}
    rows = design.summary("toy", sites, values, design.old_multipliers())
    # vc110, slow_plus (two axes) and slow_minus (residence) cross the envelope.
    assert [r["site_arm_count_outside"] for r in rows] == [1, 1, 1, 1, 0, 3]
    assert rows[-1]["sites_with_any_outside_arm"] == 1


def test_only_selected_deck_is_opened(tmp_path, monkeypatch):
    path = tmp_path / design.PAPER_TABLE
    path.parent.mkdir(parents=True)
    path.write_text("Igrid,Iite,Isim,p2,p3,p4,p5\nother,X,X,,,,\nchosen,2,3,40,0.2,0.3,50\n", encoding="utf8")
    opened = []

    def deck(root, row):
        opened.append(row["Igrid"])
        return dict(zip(design.PARAMETERS, (40, 0.2, 0.3, 50, 3.375), strict=True))

    monkeypatch.setattr(design, "original_deck", deck)
    monkeypatch.setattr(design, "read_deck", lambda item: item)
    monkeypatch.setattr(design, "numeric", lambda item, key: item[key])
    assert list(design.read_selected_parameters(tmp_path, ["chosen"])) == ["chosen"]
    assert opened == ["chosen"]
    with pytest.raises(ValueError, match="missing calibration rows"):
        design.read_selected_parameters(tmp_path, ["missing"])
    assert opened == ["chosen"]

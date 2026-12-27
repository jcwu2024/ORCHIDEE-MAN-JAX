"""The portable report must keep missing sites and both stock/growth denominators."""

import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_release as release


def test_artifact_names_and_stale_tables(tmp_path):
    pins = {k: release.table(tmp_path / (k + ".tsv"), [{"kind": k}]) for k in ("short", "events", "windows")}
    release.check_artifacts(tmp_path, "sensitivity", pins)
    release.check_artifacts(tmp_path, "figures", {"short.tsv": pins["short"]})
    with pytest.raises(ValueError, match="sensitivity table list"):
        release.check_artifacts(tmp_path, "sensitivity", {"short": pins["short"]})
    (tmp_path / "windows.tsv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact bytes"):
        release.check_artifacts(tmp_path, "sensitivity", pins)
    with pytest.raises(ValueError, match="artifact bytes"):
        release.check_artifacts(tmp_path, "figures", {"../short.tsv": pins["short"]})


def test_stock_and_growth_exposure():
    def site(good):
        z = np.zeros((50, 6))
        late = z.copy()
        late[35:, 0] = -3
        early = z.copy()
        early[:, 1] = 0.4
        r = dict(soil=2, compact=dict(annual=z), native=dict(reason="not sampled"), models={})
        for k, x in (("A", early), ("B", late)):
            v = dict(annual=x, negative_days=0, wall=1) if k == "B" or good else dict(reason="declined")
            r["models"][k] = dict(strict=v, signed=v)
        return r

    scores, _ = release.score.rows_for_table({"a": site(True), "b": site(False)}, ["A", "B"])
    rows = list(release.groups(scores))
    assert len(rows) == 32
    assert all(r["evaluated"] == 0 and r["mae"] == "" for r in rows if r["reference"] == "native")
    comp = [
        r
        for r in rows
        if r["reference"] == "compact" and r["model"] == "B" and r["stock"] == "AGB" and r["mode"] == "strict"
    ]
    assert [r["late_net_low_n"] for r in comp] == [2, 1]
    assert [r["end_low_n"] for r in comp] == [2, 1]
    assert [r["evaluated"] for r in comp] == [2, 1]
    assert all(r["forecast_success"] == 2 and r["late_net_abs"] == 3 for r in comp)
    scores["compact"]["strict"]["models"]["A"]["success"] = 2
    with pytest.raises(ValueError, match="denominators"):
        list(release.groups(scores))

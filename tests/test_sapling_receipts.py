"""D14 only. No device, model calls, station inputs, or remote access."""

import io
import tarfile

import pytest

from research.monthly_coarse_graining import sapling_receive as rx
from research.monthly_coarse_graining import sapling_restore as cold
from research.monthly_coarse_graining import sapling_tables as tables


def test_packages_are_disjoint_and_restricted(tmp_path):
    paths = [rx.paths(name, [rx.JOB])[0] for name in rx.EPOCHS]
    assert len(set(paths)) == 12 and all(k.startswith(rx.RUN) for k in paths)
    assert all(tables.pair(k) == (k.replace("-G", "-F"), k) for k in rx.EPOCHS)
    with pytest.raises(ValueError):
        rx.paths("s17-m96-G2", ["17777676"])
    with pytest.raises(ValueError):
        rx.paths("preflight", [rx.JOB])
    with pytest.raises(ValueError):
        rx.command("../cpu-01", [rx.JOB])
    path = tmp_path / "bad.tar"
    for name in (paths[0] + "/../../outside", paths[1] + "/file", paths[0] + "/duplicate"):
        with tarfile.open(path, "w:") as tf:
            for _ in range(2):
                tf.addfile(tarfile.TarInfo(name), io.BytesIO())
        with pytest.raises(ValueError, match="invalid member"):
            rx.members(path, next(iter(rx.EPOCHS)), [rx.JOB])


def test_nonoverlap_growth_uses_annual_endpoints():
    years = [
        dict(
            stock=[[10 * i, 3 * i]],
            reference=[[10 * i, 3 * i]],
            weight=float(i % 5 == 0),
            cold=i == 1,
            year=i,
            clock=i * 17520,
            offset=(i - 1) * 365,
            alive=[True],
            reasons=[None],
            loss=[[5.0]],
        )
        for i in range(1, 51)
    ]
    terms = [
        dict(year=i, predicted_change=[[50, 15]], reference_change=[[50, 15]], loss=[[0.0, 0.0]])
        for i in range(5, 51, 5)
    ]
    detail = dict(
        segments=years,
        anchors=terms,
        intervals=[dict(updated=[True])],
        phase="F",
        epoch=2,
        rate=1.0e-4,
        years=50,
        prefetch=True,
        stations=1,
        opportunities=1,
        begin_count=[90],
        end_count=[91],
        step_count=[1],
    )
    batch = dict(
        detail=detail,
        sites=["a"],
        initial=90,
        step=91,
        updates=1,
        records=[dict(updated=True, loss=[5.0], grad_norm=2.0, step_norm=0.1)],
    )
    cold.calendar(batch)
    years[1]["weight"] = 1.0
    with pytest.raises(ValueError, match="calendar"):
        cold.calendar(batch)
    years[1]["weight"] = 0.0
    years[-1]["stock"][0][0] += 10
    with pytest.raises(AssertionError):
        cold.calendar(batch)
    terms[-1].update(predicted_change=[[60, 15]], loss=[[1.5, 0.0]])
    cold.calendar(batch)
    terms[-1]["loss"][0][0] = 0.0
    with pytest.raises(AssertionError):
        cold.calendar(batch)


def test_common_set_cannot_hide_failure_or_switch_site(monkeypatch):
    rows = []
    panel = {}
    for i, (s, arm) in enumerate(rx.train.PAIRS):
        for k, model in enumerate(tables.pair(rx.train.name(s, arm, 2))):
            values = panel[model] = {}
            for site in ("a", "b", "c", "d"):
                ok = not (k and i == 0 and site == "d")
                stats = dict.fromkeys(tables.score.FIELDS, float(2 - k)) if ok else {}
                row = dict(
                    reference="compact",
                    mode="strict",
                    model=model,
                    site=site,
                    soil="0",
                    block="x",
                    rejection="" if ok else "failed",
                    first_clock=0,
                    **stats,
                )
                rows.append(row)
                values[site] = dict(ok=ok, both=site != "c", info=row, values=stats)
    monkeypatch.setattr(tables.tb, "panel_index", lambda _: {("compact", "strict"): panel})
    out, sets = tables.summarize(rows, (2,))
    assert sets["compact/strict/0/2/fixed"] == ["a", "b", "c"]
    assert sets["compact/strict/1/2/fixed"] == ["a", "b"]
    assert out["losses"][0]["lost"] == "d" and len(out["failures"]) == 1
    assert max(r["n"] for r in out["changes"] if r["scope"] == "pair") == 4
    assert all(r["improved"] == r["n"] and r["delta"] == -1 for r in out["changes"])
    tables.audit(dict(out, stations=rows), {}, sets)

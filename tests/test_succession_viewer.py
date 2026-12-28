"""Simple presentation checks on synthetic rows. Rendering must not compute model errors."""

import json

from research.monthly_coarse_graining import succession_viewer as view


def test_viewer_reuses_explicit_panels_and_preserves_missing_sites(tmp_path, monkeypatch):
    release = view.release
    monkeypatch.setattr(release.data.plan, "DEV", {"a", "b", "c"})
    records = dict(metrics=[], changes=[], stations=[], failures=[])
    panels = {}
    models = ["m96-F1", "m96-F3"]
    for ref in release.REFS:
        for gate in release.MODES:
            for name in models:
                for site in "abc":
                    records["stations"].append(
                        dict(
                            reference=ref,
                            mode=gate,
                            model=name,
                            site=site,
                            **{k: "" if site != "c" else "</script>" for k in view.SITE},
                        )
                    )
            for scope in ("pair", "pair-cross"):
                row = dict(reference=ref, mode=gate, scope=scope, before=models[0], after=models[1])
                sites = ["a"] if scope.endswith("-cross") else ["a", "b"]
                panels[view.key(row)] = dict(common=sites, refs=3, names=models)
                for name in models:
                    records["metrics"].append(
                        dict(**row, model=name, common=len(sites), **dict.fromkeys(view.DISPLAY, "2.7"))
                    )
                for metric in view.ABS:
                    records["changes"].append(
                        dict(**row, metric=metric, common=len(sites), **dict.fromkeys(view.CHANGE, "1.3"))
                    )
    monkeypatch.setattr(release, "read", lambda _: (dict(panels=panels, runtime={"job": "test"}), records))
    monkeypatch.setattr(release, "denominators", lambda *_: None)
    (tmp_path / "run.json").write_bytes(b"{}")
    dest = tmp_path / "test.html"
    view.render(tmp_path, dest)
    raw = dest.read_text(encoding="utf8").split('id="raw">')[1].split("</script>")[0]
    data = json.loads(raw)
    assert len(data["panels"]) == 8 and len(data["choices"]) == 1
    assert data["stations"]["compact/strict/m96-F1"]["c"]["rejection"] == "</script>"
    cross = data["panels"]["pair-cross/m96-F1_to_m96-F3/native/strict"]
    assert cross["sites"] == ["a"] and cross["changes"]["m96-F1_to_m96-F3"]["mae_AGB"]["delta"] == "1.3"

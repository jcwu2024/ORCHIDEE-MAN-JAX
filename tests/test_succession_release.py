"""Membership and coverage tests on plain records. No forecast generation or numerical evaluation."""

import pytest

from research.monthly_coarse_graining import succession_release as release


def test_window_budget_and_accepted_rows(monkeypatch):
    monkeypatch.setattr(release, "TRAINED", {"m96-F2", "m96-S"})
    rows = dict(training=[], coverage=[])
    for label, n, years, count in (("m96-F2", 1, 50, 90), ("m96-S", 0, 2, 0)):
        seed, order = release.pool.groups("F", n)
        row = dict(
            model=label,
            seed=seed,
            years=years,
            seen=363,
            opportunities=91,
            initial=count,
            updates=90,
            adam=count + 90,
            stations=360,
            station_days=360 * 365 * years,
            rejected="91",
        )
        rows["training"].append(row)
        for i, sites in enumerate(order, 1):
            for site in sites:
                ok = i != 91
                rows["coverage"].append(
                    dict(
                        model=label,
                        batch=i,
                        site=site,
                        step=count + min(i, 90),
                        updated=int(ok),
                        days=365 * years * ok,
                        loss="1" if ok else "",
                        rejection="" if ok else "gate",
                    )
                )
    data = release.coverage(rows)
    assert len(data) == 363 and sum(s["m96-F2"] for s in data) == 360
    rows["coverage"][-1]["step"] += 1
    with pytest.raises(ValueError, match="coverage row"):
        release.coverage(rows)


def test_common_roster_changes_with_reference(monkeypatch):
    monkeypatch.setattr(release, "NAMES", {"arm"})
    rows = dict(stations=[], metrics=[], failures=[], changes=[])
    sites = sorted(release.data.plan.DEV)
    for mode in release.MODES:
        for i, site in enumerate(sites):
            if i == 1:
                rows["failures"].append(dict(mode=mode, model="arm", site=site, reason="gate", clock="3"))
            for ref in release.REFS:
                has = i < 63 if ref == "compact" else i < 17 or i == 65
                ok = i != 1
                rows["stations"].append(
                    dict(
                        mode=mode,
                        model="arm",
                        site=site,
                        reference=ref,
                        success=int(ok),
                        paired=int(ok and has),
                        missing="" if has else "unavailable",
                        rejection="" if ok else "gate",
                        first_clock="" if ok else "3",
                        **dict.fromkeys(release.measures.FIELDS, "1" if ok and has else ""),
                    )
                )
    for v in rows["stations"]:
        for k in ("success", "paired"):
            v[k] = str(v[k])
    panels = {
        f"own-cross/arm/{ref}/strict": dict(
            reference=ref,
            mode="strict",
            names=["arm"],
            refs=17,
            total=68,
            common=[s for s in sites[:17] if s != sites[1]],
        )
        for ref in release.REFS
    }
    r = release.denominators(rows, panels)
    assert len(r["both"]) == 17 and r["success"]["arm"]["strict"] == 67
    panels["own-cross/arm/native/strict"]["common"].append(sites[65])
    with pytest.raises(ValueError, match="paired stations|reference group"):
        release.denominators(rows, panels)

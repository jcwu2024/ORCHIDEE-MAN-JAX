"""The last epoch's pool, attempted rollouts and actual updates have different denominators."""

from research.monthly_coarse_graining import atlas_ledger as ledger


def test_exposure_counts():
    def row(s, active, n, current, **flags):
        return dict(
            site=s,
            soil=2,
            provider=ledger.plan.NAME,
            evidence="new_exploratory",
            historical_role="block",
            negative_root=2,
            negative_gpp=0,
            updates=n,
            last_update=current,
            short_before="0",
            d7_diag="0",
            index="x",
            in_last=active,
            reason=flags.get("reason", "included"),
        )

    a = ledger.tally(
        [
            row("a", 1, 2, 1),
            row("b", 1, 0, 0),
            row("c", 0, 1, 0, reason="late quarantine"),
            row("d", 0, 0, 0, reason="prior quarantine"),
        ]
    )
    assert a["total"] == 4 and a["pool"] == 2 and a["updated_unique"] == 2
    assert a["last_updates"] == 1 and a["outside_last"] == ["c"]
    assert a["soil_total"] == {2: 4} and a["new_soil"] == {2: 2}
    assert a["update_counts"] == {2: 1, 0: 1} and a["sites_with_negative_root"] == 2


def test_known_exclusions():
    assert len(ledger.QUARANTINE) == 5
    assert set(ledger.QUARANTINE) <= set(ledger.plan.TRAIN)

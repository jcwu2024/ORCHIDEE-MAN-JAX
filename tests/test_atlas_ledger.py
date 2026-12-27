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


def test_supply_does_not_count_a_readable_quarantine_or_failed_update_as_a_success():
    def row(batch, n, attempt, ok, flag):
        made = {"made_" + k: int(i < n) for i, k in enumerate(ledger.fleet.STAGES)}
        return dict(
            batch=batch,
            index="digest" if n == len(made) else "",
            attempts=attempt,
            updates=ok,
            last_update=ok,
            in_last=attempt,
            reason=flag,
            specific_reason="",
            **made,
        )

    rows = [
        row("prior", 6, 1, 1, "included"),
        row("prior", 0, 0, 0, "known"),
        row("t02", 6, 0, 0, "alert"),
        row("t03", 6, 1, 0, "included"),
        row("t04", 1, 0, 0, "plant"),
    ]
    rows[-1]["specific_reason"] = "leaf_floor"
    b = ledger.breakdown(rows)
    assert b["assigned"] == 5 and b["prior_readable"] == b["prior_not_queued"] == 1
    assert b["new_scheduled"] == 3 and b["new_completed"]["labels"] == 2
    assert b["readable"] == 3 and b["readable_but_excluded"] == {"alert": 1}
    assert b["last_attempts"] == 2 and b["last_success"] == 1 and b["excluded"]["leaf_floor"] == 1

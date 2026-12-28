"""Readiness checks narrow research scope. They cannot expand the production site list."""

import pytest

from research.compact_physics import scope
from research.compact_physics.readiness import pilot, registry


def fixture():
    train = {str(i): {"njsc": "4"} for i in range(451)}
    summary = {
        s: dict(
            soil="4",
            reason="included" if int(s) < 363 else "denied",
            in_last=str(int(int(s) < 363)),
            last_update=str(int(int(s) < 363)),
        )
        for s in train
    }
    details = {s: dict(r, provider="x", index="i" + s, train_batch_hash="hash" + s) for s, r in summary.items()}
    files = [dict(site=s, provider="x", soil="4", tensor="hash" + s, index="i" + s) for s in train if int(s) < 363]
    return train, summary, details, files


def test_exact_epoch_with_multiple_members_and_frozen_split():
    t, s, v, f = fixture()
    registry.crosscheck(t, s, v, f + [f[0]])
    with pytest.raises(ValueError, match="coverage"):
        registry.crosscheck(t, s, v, f[1:] + [f[-1]])
    with pytest.raises(ValueError, match="scope"):
        registry.crosscheck(dict(t, extra=dict(njsc="4")), s, v, f)
    with pytest.raises(ValueError, match="different ledger"):
        registry.crosscheck(t, s, dict(v, **{"2": dict(v["2"], soil="1")}), f)


def test_epoch_needs_a_success_and_the_actual_fingerprint():
    t, s, v, f = fixture()
    with pytest.raises(ValueError, match="different D9"):
        registry.crosscheck(t, s, v, [*f[:-1], dict(f[-1], tensor="old")])
    s["5"]["last_update"] = v["5"]["last_update"] = "0"
    with pytest.raises(ValueError, match="epoch"):
        registry.crosscheck(t, s, v, f)


def test_pilots_are_not_registered_and_require_exact_input_role():
    assert set(pilot.TRIALS) == {"283.0-089.0", "287.0-087.0"}
    for site in pilot.TRIALS:
        assert site not in scope.CASES
        with pytest.raises(ValueError, match="trial roster"):
            pilot.Trial(None, site, {site: dict(last_update="0")})
    with pytest.raises(ValueError, match="trial roster"):
        pilot.Trial(None, "other", {})
    with pytest.raises(ValueError, match="duplicate"):
        registry.unique([dict(site="a"), dict(site="a")])
    with pytest.raises(ValueError, match="digest"):
        registry.table(b"site\nx\n", "not-a-receipt")

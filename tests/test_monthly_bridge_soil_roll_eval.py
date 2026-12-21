import pytest

from research.monthly_coarse_graining import bridge_soil_roll_eval as e
from research.monthly_coarse_graining.compact_audit import sha
from research.monthly_coarse_graining.fit_horizon import write
from research.monthly_coarse_graining.fit_water import scripts


def test_seal_requires_b9_full_attempt_denominator(tmp_path):
    run = dict(
        protocol=e.roll.PROTOCOL,
        source=scripts(e.source_files()),
        mode="daily",
        seed=43,
        conditions=list(e.e.CONDITIONS),
        arms=list(e.e.ARMS),
        sites=[e.e.PILOT_SITE],
        receipts={e.e.PILOT_SITE: "dummy"},
        pilot=True,
        successes=19,
        failures=1,
    )
    write(tmp_path / "run.json", run)
    seal = dict(run=sha(tmp_path / "run.json"), sites=1, attempts=20, successes=19, failures=1)
    write(tmp_path / "complete.json", seal)
    assert e.sealed(tmp_path) == (run, seal["run"])
    run["failures"] = 0
    write(tmp_path / "run.json", run)
    seal.update(run=sha(tmp_path / "run.json"), failures=0)
    write(tmp_path / "complete.json", seal)
    with pytest.raises(ValueError, match="attempt denominator"):
        e.sealed(tmp_path)

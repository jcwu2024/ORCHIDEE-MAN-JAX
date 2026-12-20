from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import scale2_long as long


def test_training_reader_requires_original_arm_and_long_shapes(monkeypatch):
    n = 2190
    from research.monthly_coarse_graining.daily_boundary import Fields
    from research.monthly_coarse_graining.daily_joint import Target

    z = np.zeros((n, 48))
    temp = np.zeros((n, 48, 11))
    soil = np.zeros((n, 11))
    target = Target(np.zeros((n, 6)), Fields(z, z, z, temp, temp), soil, soil)
    names = []

    def example(folder, row, case, arm):
        names.append(arm)
        return (case, target)

    monkeypatch.setattr(long.long_fit, "example", example)
    case = SimpleNamespace(days=SimpleNamespace(end_clock=np.arange(n)))
    row = dict(arms={"base": "hash"})
    assert long.training_arm(None, row, case, "base")[-1] is target
    assert names == ["base"]
    with pytest.raises(ValueError):
        long.training_arm(None, row, case, "mixed_hi")
    case.days.end_clock = np.arange(8760)
    with pytest.raises(ValueError, match="schema"):
        long.training_arm(None, row, case, "base")


def test_physical_and_technical_arm_dispositions():
    from jax.experimental.checkify import JaxRuntimeError

    assert long.arm_status("simulation", JaxRuntimeError("warm branch")) == "physical_failed"
    assert long.arm_status("audit", ValueError("closure")) == "physical_failed"
    assert long.arm_status("prefix", ValueError("wrong input")) == "technical_failed"
    assert long.arm_status("archive", OSError("file I/O")) == "technical_failed"
    assert long.DAYS == 8760 and long.ARMS == ("base", "vc90", "vc110", "slow_minus", "slow_plus")

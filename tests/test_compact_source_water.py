"""Small controls only. No annual simulation or XLA compilation."""

from pathlib import Path

import numpy as np
import pytest

from research.compact_physics.renewal import events
from research.compact_physics.source_water import contract, ledger


def deck(**kwargs):
    flags = dict(contract.SWITCHES, **kwargs)
    return "".join(f"{k} = {v}\n" for k, v in flags.items()).encode()


@pytest.mark.parametrize("name", tuple(contract.SWITCHES))
def test_source_contract_refuses_mismatched_or_missing_switch(name):
    data = deck()
    assert contract.PaperWater(data, source=True).source
    with pytest.raises(ValueError):
        contract.PaperWater(data + data, source=True)
    with pytest.raises(ValueError):
        contract.PaperWater(deck(**{name: not contract.SWITCHES[name]}), source=True)
    with pytest.raises(ValueError):
        contract.PaperWater(
            b"\n".join(r for r in data.splitlines() if not r.startswith((name + " = ").encode())), source=True
        )


def test_residual_is_not_a_bypass():
    warning = contract.PaperWater(deck(), source=True)
    strict = contract.PaperWater(deck(), source=False)
    x = np.array([-0.007, -1e-8, 1e-9, 1e-8, np.nan, np.inf, -np.inf])
    np.testing.assert_array_equal(contract.residual(x), [False, False, True, False, False, False, False])
    np.testing.assert_array_equal(contract.residual(x, strict), contract.residual(x))
    np.testing.assert_array_equal(contract.residual(x, warning), [True] * 4 + [False] * 3)
    with pytest.raises(ValueError):
        contract.residual(x, True)
    with pytest.raises(ValueError):
        contract.PaperWater(deck(), source="False")


def test_triangular_backward_error():
    z = np.array([0.0, 0.0, 0.0])
    m = np.array([-1.0, -1.0, -1.0])
    x = np.array([1.0, 2.0, 3.0])
    # The unused e[0], g[-1] must not wrap around into the matrix.
    assert contract.defect(m, m * -2, m, z + [0.0, 0.0, 4.0], x, np) == 0
    assert contract.defect(m, m * -2, m, z, x, np) == 4
    assert np.isnan(contract.defect(m, m * -2, m, z, x * np.nan, np))


def test_shell_worker_paths_exist():
    home = Path(contract.__file__).parent
    assert (home / "run.sh").is_file()


def test_count_steps_without_adding_soil_snow_and_total_together():
    raw = {k: np.zeros((1, 48)) for k in contract.CHANNELS}
    raw["soil_balance"][0, 3] = 1e-8
    raw["snow_balance"][0, 4] = -2e-6
    raw["combined_balance"] = raw["soil_balance"] + raw["snow_balance"]
    bits = np.zeros((1, 48), np.uint32)
    for key, flag in zip(contract.CHANNELS, ledger.WARNING_BITS, strict=True):
        bits[abs(raw[key]) >= 1e-8] |= 1 << events.BITS.index(flag)
    report = ledger.describe_all(raw, bits, 481)
    assert not report["strict"] and report["first"] == 484 and report["warnings"] == 2
    assert report["combined_balance"]["peak_k"] == 485
    assert report["combined_balance"]["absolute"] == 2e-6 + 1e-8
    assert report["combined_balance"]["signed"] == 1e-8 - 2e-6
    with pytest.raises(AssertionError):
        ledger.describe_all(raw, bits * 0)
    for flag in ("bad_state", "bad_energy", "bad_evap", "bad_canopy"):
        with pytest.raises(ValueError):
            ledger.describe_all(raw, bits | (1 << events.BITS.index(flag)))
    raw["soil_balance"][0, 3] = np.nan
    with pytest.raises(ValueError):
        ledger.describe_all(raw, bits)


def test_finite_added_soil_diagnostic_does_not_hide_another_failure():
    from types import SimpleNamespace

    q = SimpleNamespace(clock=0, plant=SimpleNamespace(carbon=np.zeros(12)))
    z = SimpleNamespace(clock=48, plant=q.plant)
    fields = {
        "clock": np.array([48]),
        "obs": np.zeros((1, 6)),
        "carbon.live_carbon": np.zeros(1),
        "carbon.valid": np.ones(1, bool),
    }
    for key in (
        "carbon.death",
        "carbon.turnover",
        "ledger.energy",
        "ledger.evaporation",
        "ledger.canopy",
        "ledger.heat_min",
    ):
        fields[key] = np.zeros(1)
    fields["ledger.soil"] = np.array([0.007])
    assert ledger.physical(fields, q, z)["closure"]["soil"] == 0.007
    for key in ("carbon.turnover", "ledger.energy", "ledger.canopy", "ledger.evaporation"):
        with pytest.raises(ValueError):
            ledger.physical({**fields, key: np.array([1e-7])}, q, z)
    with pytest.raises(ValueError):
        ledger.physical({**fields, "ledger.soil": np.array([np.inf])}, q, z)

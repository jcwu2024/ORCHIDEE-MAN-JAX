import numpy as np
import pytest

from research.monthly_coarse_graining.fast_deck import patch_deck
from research.monthly_coarse_graining.native_return import PARAMS, compare_daily
from research.monthly_coarse_graining.native_return_audit import observations


def test_native_return_only_four_pft14_lines_change():
    deck = b"".join(f"{k}__00014 = 1.0 # keep\r\n".encode() for k in PARAMS)
    untouched = b"ARJV__00014 = 2.45495497223000\r\nVCMAX25__00013 = 8.0\r\n"
    exact = [60.01948770594963, 0.03242299542559121, 0.22088753588372426, 13.686148748730917]
    updated = patch_deck(deck + untouched, dict(zip(PARAMS, exact, strict=True)))
    assert updated.endswith(untouched)
    for line, name, value in zip(updated.splitlines()[:4], PARAMS, exact, strict=True):
        assert line.startswith(f"{name}__00014 = ".encode())
        assert line.endswith(b" # keep")
        assert float(line.split()[2]) == value
    with pytest.raises(ValueError):
        patch_deck(deck + deck, dict(zip(PARAMS, exact, strict=True)))


def test_native_return_zero_gate_and_first_exceedance():
    ref = np.ones((366, 6))
    candidate = ref.copy()
    candidate[0, 1] += 1e-10
    candidate[365, 0] = 0.0
    result = compare_daily(ref, candidate, 1963, 35040)
    assert result["first_difference"]["day"] == 1
    assert result["first_above_atol"]["year"] == 1964
    assert result["zero_gpp_mismatch"] == [dict(day=366, year=1964, doy=1, clock=52608)]
    assert not result["pass_gate"]
    tiny = np.zeros((2, 6))
    tiny[0, 0] = 1e-12
    assert not compare_daily(np.zeros_like(tiny), tiny, 1963, 35040)["pass_gate"]


def test_native_return_month_projection_uses_actual_month_lengths():
    day = np.arange(365, dtype=float)
    data = np.column_stack((day, day, day, day * 3, day * 2, day * 4))
    projected = observations(np.tile(data, (3, 1))).reshape(3, 26)
    assert projected[0, 0] == 15
    assert projected[0, 1] == 44.5
    assert projected[0, 13] == 44.5 * 6
    assert projected[0, -2] == 364
    assert projected[0, -1] == 364 * 3
    np.testing.assert_array_equal(projected[0], projected[2])

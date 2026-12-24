"""Synthetic checks on strict diagnostic-only boundary changes."""

import numpy as np
import pytest

from research.monthly_coarse_graining import multisoil_localize as diagnostic
from research.monthly_coarse_graining import multisoil_recover as recover


def test_annual_intervention_is_not_a_reset_to_an_invalid_area():
    ae = diagnostic.pairs.AE
    k = diagnostic.MC
    c = "column.plant.carbon"
    old = {
        k: np.array([0.05]),
        ae: np.asarray(0.5),
        c: np.array([0.02]),
        "column.plant.firstcall_season": np.asarray(False),
    }
    other = {k: np.array([0.051]), ae: np.asarray(0.1), c: np.array([0.03])}
    changes = diagnostic.variants(old, other, 0.25)
    assert changes["replay"] is old
    assert changes["fast"][ae] == changes["same_ae"][ae] == old[ae]
    assert changes["projected"][ae] == 0.4
    assert changes["vegetation"][c] == other[c]
    assert changes["vegetation"][k] == old[k]
    assert changes["water"][c] == old[c]
    assert changes["water"][k] == other[k]
    assert changes["plus_ulp"][k] == np.nextafter(old[k], np.inf)
    assert changes["minus_ulp"][k] == np.nextafter(old[k], -np.inf)
    with pytest.raises(ValueError):
        diagnostic.variants(old, other, 0)


def test_discrete_zero_and_first_difference():
    x = np.zeros((365, 6))
    v = x.copy()
    v[4, 0] = 1e-12
    v[53, 1] = 0.1
    r = diagnostic.stats(v, x)
    assert r["zero_mismatch"] == 1 and r["first_1e8"] == 54 and r["peak_day"] == 54


def test_no_implicit_admission(tmp_path):
    p = tmp_path / "modified.tsv"
    p.write_text("not the plan")
    with pytest.raises(ValueError, match="design"):
        recover.design(p, "221.0-087.0")
    with pytest.raises(ValueError):
        recover.design(p, "000.0-000.0")

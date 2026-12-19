from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.monthly_coarse_graining.ledger_audit import calc, differences


def fixture():
    n = 2190
    dz = np.r_[0.0, np.full(10, 200.0)]
    soil = NS(mc=np.full(11, 0.1), us=np.zeros(11))
    fast = NS(soil=NS(soil=soil, store=0.0), humrel=0.0)
    air = NS(precip_rain=np.zeros((n, 48)), swdown=np.zeros((n, 48)))
    case = NS(site=NS(water=NS(dz=dz)), state=NS(fast=fast), days=NS(air=air))
    z = dict(
        moisture=np.full((n, 11), 0.1),
        store=np.zeros(n),
        wet=np.zeros((n, 48)),
        bare=np.zeros((n, 48)),
        transpir=np.zeros((n, 48)),
        humrel=np.zeros((n, 48)),
        us=np.zeros((n, 11)),
        next_humrel=np.zeros(n),
        obs=np.zeros((n, 6)),
        active=np.zeros((n, 48), dtype=bool),
        **{
            "ledger.runoff": np.zeros(n),
            "ledger.drainage": np.zeros(n),
            "ledger.soil": np.zeros(n),
            "ledger.canopy": np.zeros(n),
        },
    )
    return case, z


def test_signed_canopy_flux_and_gate_are_not_silently_clipped():
    case, z = fixture()
    z["wet"][0, 0] = -0.2
    z["store"][:] = 0.2
    z["transpir"][1, 0] = 0.3
    summary, _ = calc(case, z, 0.057, 0.41)
    assert summary["negative_steps"]["wet"] == 1
    assert summary["zero_supply_demand_steps"] == 1
    assert summary["gated"]["max_abs"] < 1e-12
    assert summary["naive"]["max_abs"] == pytest.approx(0.3)
    assert summary["zero_supply_above_residual_days"] == 2190


def test_source_clock_supply_seam_rejects_mismatch():
    case, z = fixture()
    z["humrel"][1, 0] = 0.1
    with pytest.raises(AssertionError):
        calc(case, z, 0.057, 0.41)


def test_intervention_difference_preserves_sign():
    base = {"transp": np.array([1.0, 2.0]), "obs": np.zeros((2, 6))}
    other = {"transp": np.array([1.5, 1.0]), "obs": np.zeros((2, 6))}
    result = differences(base, other)["transp"]
    assert result["min"] == -1.0 and result["max"] == 0.5

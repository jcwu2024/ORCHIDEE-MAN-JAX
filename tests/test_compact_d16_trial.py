"""Do not integrate, compile or touch production data."""

from types import SimpleNamespace

import numpy as np
import pytest

from research.compact_physics.d16_trial import make


def test_zero_change_is_bitwise():
    report = {}
    with pytest.raises(ValueError, match="probe"):
        make.strict("probe", {"x": np.array([0.0])}, {"x": np.array([-0.0])}, report)
    assert report["probe"]["bits_different"] == 1


@pytest.mark.parametrize("offset", [0, 87600])
def test_inventory_is_inserted_exactly_once(offset):
    out = np.ones(2)
    carbon = SimpleNamespace(
        **{k: out for k in ["live_carbon", "growth_water", "maintenance_uncut", "death", "turnover"]}
    )
    ledger = SimpleNamespace(**{k: out for k in ["heat_min", "soil", "energy", "active_roots"]})
    raw = SimpleNamespace(obs=np.ones((2, 6)), clock=offset + np.array([48, 96]), carbon=carbon, ledger=ledger)
    edge = {"carbon": np.ones((2, 21)), "veget": out}
    table = make.history_fields(raw, edge, {}, 0.012, offset == 0)
    np.testing.assert_array_equal(table["days"][:, 7], [0.012 if offset == 0 else 0.0, 0.0])
    with pytest.raises(ValueError, match="establishment"):
        make.history_fields(raw, edge, {}, 0.012, offset != 0)


def test_two_stations_only():
    assert [(k, v[0]) for k, v in make.CASES.items()] == [("005.0-069.0", 1961), ("305.0-097.0", 1966)]
    assert len(set(v[1] for v in make.CASES.values())) == 2

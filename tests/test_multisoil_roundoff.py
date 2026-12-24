import numpy as np
import pytest

from research.monthly_coarse_graining import multisoil_roundoff as probe


def test_every_changed_layer_is_one_neighbour_away_and_no_other_state_changes():
    k = probe.localize.MC
    x = np.linspace(0.045, 0.43, 11)
    origin = {k: x, "other": object()}
    variants = probe.variants(origin)
    assert variants["replay"] is origin
    for key in ("minus_ulp", "plus_ulp"):
        item = variants[key]
        assert item["other"] is origin["other"]
        np.testing.assert_array_equal(np.nextafter(item[k], x), x)
    assert (variants["minus_ulp"][k] < x).all() and (variants["plus_ulp"][k] > x).all()
    with pytest.raises(ValueError):
        probe.variants({k: x.astype(np.float32)})

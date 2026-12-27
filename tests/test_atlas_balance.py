from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import atlas_balance as balance


def test_first_denial_uses_actual_strict_gates():
    x = SimpleNamespace(**{k: np.zeros(5) for k in balance.LIMITS})
    with pytest.raises(ValueError, match="no failed"):
        balance.first(x)
    x.energy[0] = 8e-8
    x.soil[2] = 1e-8
    x.canopy[2] = 2e-8
    x.energy[3] = 1e-3
    i, values, failed = balance.first(x)
    assert i == 2 and failed == ["soil", "canopy"] and values["canopy"] == 2e-8

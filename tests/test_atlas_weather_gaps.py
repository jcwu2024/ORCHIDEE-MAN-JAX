import numpy as np
import pytest

from research.monthly_coarse_graining.atlas_weather_gaps import events


def test_weather_counts_overlapping_and_separate_days_at_actual_threshold():
    t = np.full((367, 48), 280.0)
    s = np.zeros_like(t)
    with pytest.raises(ValueError, match="not reproduced"):
        events(t, s)
    t[365, -1] = 273.15
    cold = events(t, s)
    assert (cold["trigger"], cold["first_year"], cold["doy"], cold["slot"]) == ("cold", 1962, 1, 48)
    s[365, -1] = s[366, 0] = 1e-15
    both = events(t, s)
    assert both["trigger"] == "both" and both["affected_days"] == 2
    assert (both["cold_steps"], both["snow_steps"], both["coincident_steps"]) == (1, 2, 1)
    t[365, -1] = 276
    assert events(t, s)["trigger"] == "snow"
    t[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite forcing"):
        events(t, s)

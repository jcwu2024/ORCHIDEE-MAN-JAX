"""Exercise prepare-once parameter changes using only a synthetic cold clock and forcing."""

import jax
import numpy as np
import pytest
import test_monthly_large_model as cases

from research.monthly_coarse_graining import compact_run, large_boundary, large_speed
from research.monthly_coarse_graining import large_inference as fixed
from research.monthly_coarse_graining.bridge_origin_data import Case

template = cases.template


def test_fixed_weather_replays_actual_changes_and_rejects_bad_year(template):
    with jax.enable_x64():
        norm, site, column, params, seed, days = cases.inputs(template, n=730)
        case = Case(site, column, params, seed, days)
        p = large_boundary.initialize("m48")
        args = jax.device_put((case, p, norm))
        build, _ = compact_run.compile_checked(fixed.prepare, *args)
        cache, _ = compact_run.execute(build, *args)
        assert cache.subsequent.code.rows.shape[0] == 729
        q = np.ones(4)
        native, _ = compact_run.compile_checked(large_speed.trajectory, q, *args)
        repeat, _ = compact_run.compile_checked(fixed.trajectory, q, cache)
        daily = []
        for delta in (q, np.array([1.1, 1.0, 1.0, 1.0])):
            old, _ = compact_run.execute(native, delta, *args)
            new, _ = compact_run.execute(repeat, delta, cache)
            jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=0, atol=1e-8), old, new)
            daily.append(new[1].obs)
        assert np.max(np.abs(daily[1] - daily[0])) > 1e-8
        wrong = case._replace(days=days._replace(new_year=days.new_year.at[365].set(False)))
        with pytest.raises(Exception, match="annual boundary"):
            compact_run.execute(build, wrong, *args[1:])

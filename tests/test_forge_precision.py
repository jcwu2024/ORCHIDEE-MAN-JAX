"""Check the optional probe independently of physical teacher files."""

import jax
import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import daily_boundary as net
from research.monthly_coarse_graining import forge_method as method
from research.monthly_coarse_graining import forge_precision as fp
from research.monthly_coarse_graining import forge_precision_bench as report
from research.monthly_coarse_graining import forge_process as proc
from research.monthly_coarse_graining import large_boundary as decoder


def test_precision_split_at_uptake():
    with jax.enable_x64():
        p = method.initialize("m96")
        norm = net.Norm(
            net.Scale(jnp.zeros(13), jnp.ones(13)),
            net.Scale(jnp.asarray(0.0), jnp.asarray(0.001)),
            net.Scale(jnp.full(11, 300.0), jnp.ones(11)),
        )
        soil = jnp.array([3])
        q = jnp.full(48, 0.012)
        old, roots = jnp.zeros(96), jnp.array([0.0] + [0.1] * 10)
        h, plant = jnp.asarray(0.5), jnp.ones(8)
        code = net.encode(p, norm, jnp.ones((48, 13)))
        legacy = decoder.decode(p, norm, old, roots, h, plant, code, q, njsc=soil)
        mirror = fp.emit(fp.material(p, soil, jnp.float64), norm, old, roots, h, plant, code, q)
        jax.tree.map(np.testing.assert_array_equal, mirror, legacy)
        data = fp.material(p, soil, jnp.float32)
        state, y = fp.emit(data, norm, old.astype(jnp.float32), roots, h, plant, fp.cast(code, jnp.float32), q)
        assert state.dtype == jnp.float32 and all(v.dtype == jnp.float64 for v in jax.tree.leaves(y))
        np.testing.assert_allclose(y.roots.sum(), 1, atol=1e-10, rtol=0)


def test_switch_count_and_precision_difference():
    levels = np.zeros((365, 48, 11))
    v = np.zeros((365, 48))
    ref = net.Fields(v, v, v, levels, levels)
    s = levels.copy()
    s[11, 12, 2] = 1e-12
    pred = ref._replace(shumdiag=s)
    result = proc.errors(pred, ref)
    assert result["shumdiag_switch"] == [1] and result["humrel_switch"] == [0]
    delta = report.differences(dict(grad_0=np.array([1.0, 2.0])), dict(grad_0=np.array([1.0, -2.0])))
    assert delta["grad"]["max_abs"] == 4.0 and delta["grad"]["changed"] == 1

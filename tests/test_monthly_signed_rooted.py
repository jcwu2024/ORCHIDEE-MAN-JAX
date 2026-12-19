import numpy as np
import pytest

from research.monthly_coarse_graining import process_probe, signed_fit


def test_fixed_canopy_leaf_debit_has_source_reserve_and_live_stock_branches():
    import jax
    import jax.numpy as jnp

    with jax.enable_x64():
        stock = jnp.r_[jnp.full((12,), 15.0), 20.0, jnp.arange(4.0) * 90.0, jnp.full((4,), 0.25)]
        parts = jnp.full((12,), 0.25)

        def draw(z):
            return signed_fit.draw_at_entry(stock, z, parts, jnp.array(0.8), jnp.array([0.2, 30.0]))

        x = jnp.array([-0.01, 0.0, 0.5, 10.0])
        np.testing.assert_allclose(jax.vmap(draw)(x), [0, 0, (3 - 0.4) / 12, 0], rtol=1e-13)
        np.testing.assert_allclose(jax.vmap(jax.grad(draw))(x), [0, 0, -0.8 / 12, 0], rtol=1e-13)


def event():
    o = {key: np.zeros((3, 48)) for key in ("joint", "supply", "surface", "physical", "autonomous", "h", "q", "sw")}
    o["valid"] = np.array([True, False, True])
    o["autonomous"][1, 0] = -1e-5
    o["autonomous_gpp"] = np.array([0, -1e-5, np.nan])
    z = dict(gpp=o["physical"], humrel=o["h"], qsurf=o["q"], clock=np.array([104736, 104784, 104832]))
    return o, z


def test_only_valid_prefix_and_first_failure_forcing_are_inspected():
    out, z = event()
    result = process_probe.inspect(out, z, "unsupported plant transition at 104784 gpp=-0.00001")
    assert result["checked_days"] == 2
    assert result["negative"]["autonomous"] == 1
    assert [r["clock"] for r in result["events"]] == [104784]
    with pytest.raises(ValueError, match="unexpected gate"):
        process_probe.inspect(out, z, "live carbon balance")
    out["valid"][:] = True
    with pytest.raises(ValueError, match="nonfinite"):
        process_probe.inspect(out, z, None)


def test_signed_scan_requires_parameters_and_a_nonempty_calendar():
    from types import SimpleNamespace

    from research.monthly_coarse_graining import signed_rooted

    for n, p in ((0, 4), (1, 3)):
        with pytest.raises(ValueError, match="four parameters"):
            signed_rooted.scan(None, None, np.ones(p), SimpleNamespace(end_clock=np.arange(n)), None, None)

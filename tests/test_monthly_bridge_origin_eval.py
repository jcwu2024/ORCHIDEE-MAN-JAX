"""No data or model integration. Protect the D1 evaluation contract."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_origin_ad as ad
from research.monthly_coarse_graining import bridge_origin_eval as ev
from research.monthly_coarse_graining import bridge_origin_loss, rooted_model, signed_rooted


def test_both_fits_have_identical_bounded_forecast_matrix():
    runs = list(ev.runs("cold"))
    assert runs == list(ev.runs("warm"))
    assert len(runs) == len(set(ev.name(*r) for r in runs)) == 30
    assert list(ev.runs("control")) == runs[:1]
    for site in ev.data.SITES:
        for mode in ev.MODES:
            block = {r[2:] for r in runs if r[:2] == (site, mode)}
            assert block == {
                ("cold", 50, "base"),
                ("warm", 48, "base"),
                ("cold", 6, "base"),
                ("cold", 6, "mixed_lo"),
                ("cold", 6, "mixed_hi"),
            }


@pytest.mark.parametrize("signed", [False, True])
def test_forward_starts_once_with_perturbed_parameters(monkeypatch, signed):
    seen = []

    def warm(site, column, params, days, p, norm, *, remat):
        seen.append(("warm", params, remat))

    def cold(p, norm, site, column, params, seed, days, *, signed, trace, remat):
        assert seed == "seed" and not trace
        seen.append(("signed" if signed else "strict", params, remat))

    monkeypatch.setattr(signed_rooted if signed else rooted_model, "integrate", warm)
    monkeypatch.setattr(bridge_origin_loss, "unroll", cold)
    q = np.asarray([0.9, 1.0, 1.03, 1.1])
    case = ev.data.Case("site", "column", np.arange(4.0), "seed", "days")
    ev.forward(q, case, {}, None, signed=signed)
    ev.forward(q, case._replace(seed=None), {}, None, signed=signed, remat=True)
    assert len(seen) == 2 and seen[0][0] == ("signed" if signed else "strict") and seen[1][0] == "warm"
    assert not seen[0][2] and seen[1][2]
    for _, x, _ in seen:
        np.testing.assert_array_equal(x, q * case.params)


def test_50_year_projection_gradient_and_independent_readback(monkeypatch):
    import jax
    from jax.experimental import checkify

    def toy(q, case, p, norm, *, remat):
        checkify.check(jnp.all(q > 0), "multipliers")
        y = jnp.stack((q[0], q[1], q[2], q[3], 2 * q[1], q[2]))
        return None, SimpleNamespace(obs=jnp.broadcast_to(y, (50 * 365, 6)))

    monkeypatch.setattr(ev, "forward", toy)
    base = np.ones((18250, 6))
    sig, c = ad.projection(base)
    assert sig.shape == c.shape == (1300,)
    with jax.enable_x64(True):
        f, rev = ad.operators()
        q = jnp.ones(4)
        out = []
        for d in np.eye(4):
            err, (y, j) = checkify.checkify(f)(q, d, None, None, None)
            err.throw()
            expected = ad.core.observation(np.broadcast_to(np.asarray([1.0, 1.0, 1.0, 1.0, 2.0, 1.0]), base.shape))
            np.testing.assert_allclose(y, expected, atol=1e-10, rtol=0)
            out.append(j)
        err, (scalar, g) = checkify.checkify(rev)(q, c, None, None, None)
        err.throw()
        np.testing.assert_allclose(scalar, c @ expected, rtol=0, atol=1e-10)
        jac = np.stack(out, axis=1)
        assert ad.align(jac, c, np.asarray(g))["passed"]
        assert not ad.align(jac, c, np.asarray(g) + 1e-5)["passed"]
        err, _ = checkify.checkify(rev)(-q, c, None, None, None)
        assert "multipliers" in err.get()

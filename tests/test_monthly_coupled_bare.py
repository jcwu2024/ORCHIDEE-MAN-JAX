"""Small checks for the diagnostic-only learned boundary and the coupled audit."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_orchidee.sechiba import hydrol as hy
from research.monthly_coarse_graining.bare_trial import initial
from research.monthly_coarse_graining.coupled_bare import check_budget, estimate, installed, substitute, trained
from research.monthly_coarse_graining.coupled_trial import carbon_branches, closure, totals
from research.monthly_coarse_graining.fit_water import save
from research.monthly_coarse_graining.water_decoder import Scale


def sample():
    return initial(41), Scale(np.zeros(14), np.ones(14))


def test_transfer_readback_and_hash_guard(tmp_path):
    p, sc = sample()
    sha = save(tmp_path / "trial.npz", p, sc)
    got = trained(tmp_path, "trial", sha)
    jax.tree.map(np.testing.assert_array_equal, got, (p, sc))
    with pytest.raises(ValueError, match="checkpoint"):
        trained(tmp_path, "trial", "changed")


def test_active_diagnostic_budget_and_derivative():
    weights = sample()
    soil = jnp.linspace(0.15, 0.28, 11)[None, :]
    dz = jnp.arange(11, dtype=soil.dtype)
    mask = jnp.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    kw = dict(
        dz_mm=dz,
        mask_soiltile=mask,
        evapot=jnp.array([0.2]),
        frac_bare_ns=0.4 * mask,
        peat_hydro=False,
        evapot_penm=0.13 * mask,
    )

    def actual(x, opts):
        tiles = [None] * 6
        tiles[3] = SimpleNamespace(solve=SimpleNamespace(mc_final=x))
        result = substitute(weights, tiles, opts)
        return hy.hydrol_total_moisture_content(x, dz)[0] - result.tmc[0, 3] - result.flux_bottom[0, 3]

    def net(x):
        return estimate(weights, x, jnp.array([0.2]), jnp.array([0.13]), jnp.array([0.4]))[0]

    np.testing.assert_allclose(actual(soil, kw), net(soil), atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual(soil, dict(kw, evapot_penm=jnp.array([0.13]))), net(soil), atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual(soil, dict(kw, evapot=jnp.array([1e-8]))), 0.0, atol=1e-12)
    grad = jax.grad(actual)(soil, kw)
    np.testing.assert_allclose(grad, jax.grad(net)(soil), atol=1e-12, rtol=0)
    assert np.linalg.norm(grad) > 0
    with pytest.raises(ValueError, match="column"):
        actual(soil, dict(kw, peat_hydro=True))


def test_hook_restored_on_driver_exception():
    before = hy.hydrol_alt_residual_all_tiles_from_results
    with pytest.raises(RuntimeError):
        with installed(sample()):
            assert hy.hydrol_alt_residual_all_tiles_from_results is not before
            raise RuntimeError
    assert hy.hydrol_alt_residual_all_tiles_from_results is before


def test_coupled_closure_signed_dew_and_live_carbon():
    f = {
        k: np.zeros((1, 48))
        for k in ("rain", "store_in", "store", "ground", "wet", "transpir", "bare", "latent", "drain", "runoff", "gpp")
    }
    f.update(
        istp=np.arange(1, 49).reshape(1, 48),
        dz=np.arange(11)[None, None, :],
        inlet_mc=np.zeros((1, 48, 11)),
        final_mc=np.zeros((1, 48, 11)),
    )
    f["wet"][0, 0], f["store"][0], f["store_in"][0, 1:] = -0.01, 0.01, 0.01
    f["latent"][0, 0] = -0.01 * 2.5008e6 / 1800
    f["gpp"][0, 2] = 3.0
    row = dict(
        clock=48,
        GPP=3,
        NPP=2,
        resp_maint=0.7,
        resp_growth=0.3,
        biomass=11,
        previous_carbon=10,
        co2_to_bm=0,
        bm_to_litter=0.7,
        turnover_daily=0.3,
        AGB=4,
        BGB=5,
    )
    assert max(closure(f, [row]).values()) < 1e-12
    assert totals([row, row])["GPP"] == 6 and totals([row, row])["AGB"] == 4
    with pytest.raises(ValueError, match="live_gC"):
        closure(f, [dict(row, biomass=10)])
    f["latent"][0, 0] *= -1
    with pytest.raises(ValueError, match="latent_equivalent_mm"):
        closure(f, [row])


def test_daily_npp_branch_is_strictly_positive_even_for_tiny_fluxes():
    def rows(values):
        return [dict(GPP=v, resp_maint=float(v > 0), resp_growth=0.0, NPP=v - float(v > 0)) for v in values]

    a, b = rows([0.0, 0.1, 2.0, 0.0]), rows([1e-12, 0.0, 3.0, 0.0])
    out = carbon_branches(a, b)
    assert out["ref_zero_days"] == out["alt_zero_days"] == 2
    assert out["new_positive"]["days"] == out["lost_positive"]["days"] == 1
    assert out["new_positive"]["gaps"]["resp_maint"] == 1
    assert sum(out[k]["gaps"]["NPP"] for k in ("new_positive", "lost_positive", "same_branch")) == pytest.approx(
        totals_npp(b) - totals_npp(a)
    )


def totals_npp(rows):
    return sum(x["NPP"] for x in rows)


def test_low_water_is_a_failed_domain_check_even_if_the_native_gates_apply():
    f = dict(
        final_mc=np.full((1, 1, 11), 0.05),
        potential=np.zeros((1, 1)),
        evapot_penm=np.zeros((1, 1)),
        frac_bare=np.ones((1, 1)),
        flux_bottom=np.zeros((1, 1)),
        tmcint=np.ones((1, 1)),
        tmc_dummy=np.ones((1, 1)),
        under=np.ones((1, 1), bool),
        limit_out=np.zeros((1, 1)),
        end_humrel=np.zeros((1, 1)),
        uptake=np.zeros((1, 1, 11)),
    )
    with pytest.raises(ValueError):
        check_budget(sample(), f)
    assert check_budget(sample(), f, diagnose=True) == 0.0
    for key in ("limit_out", "end_humrel", "uptake", "tmc_dummy"):
        with pytest.raises(ValueError):
            check_budget(sample(), {**f, key: f[key] + 0.01}, diagnose=True)

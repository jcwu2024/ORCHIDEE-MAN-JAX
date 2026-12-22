"""B17 complete registration and derivative comparisons, with synthetic inputs only."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_lag_benchmark as b


def test_checked_dispatch_and_dynamic_flag():
    for kind, (old, new) in b.KERNELS.items():
        assert b.kernel("old." + kind, old, None) == ("old." + kind, old)
        for mode in ("water", "canopy"):
            head = b.Feedback({}, np.bool_(mode == "canopy"))
            assert b.kernel(mode + "." + kind, old, head) == ("lag." + kind, new)
            with pytest.raises((ValueError, AssertionError)):
                b.kernel("old." + kind, old, head)
            with pytest.raises((ValueError, AssertionError)):
                b.kernel(mode + "." + kind, old, b.Feedback({}, np.bool_(mode != "canopy")))
            with pytest.raises((ValueError, AssertionError)):
                b.kernel(mode + "." + kind, new, head)


def test_log_coordinates_forward_jvp_vjp_and_no_daily_replacements(monkeypatch):
    core, feedback = {"a": 1.0}, b.Feedback({"b": 2.0}, np.bool_(True))

    def integrate(site, col, params, days, p, norm, use_canopy, *, trace, remat, signed):
        assert trace and remat and signed and bool(use_canopy)
        assert p == {"m48": core, "lag": feedback.head}
        assert (site, col, days, norm) == (1, 2, 3, 4)
        return col, (
            SimpleNamespace(obs=params**2),
            SimpleNamespace(end=7, roots=8),
            SimpleNamespace(gpp=9, assimilate=10),
        )

    monkeypatch.setattr(b.lag, "integrate", integrate)
    monkeypatch.setattr(b.bench.obs, "observe", lambda x: x)
    with jax.enable_x64():
        theta = jnp.array([0.4, 0.6, 0.02, 3.0])
        args = (1, 2, theta, 3, core, 4, feedback)
        x = jnp.array([0.01, -0.01, 0.0, 0.1])
        w = jnp.linspace(0.5, 1.5, 4)
        expected = (theta * jnp.exp(x)) ** 2
        val, jac = b.matrix(x, *args)
        score, reverse = b.reverse(x, w, *args)
        np.testing.assert_allclose(val, expected, rtol=1e-13)
        np.testing.assert_allclose(jac, jnp.diag(2 * expected), rtol=1e-13)
        np.testing.assert_allclose(score, expected @ w, rtol=1e-13)
        np.testing.assert_allclose(reverse, jac.T @ w, rtol=1e-13)
        assert b.advance(x, *args)[2:] == (7, 8, 9, 10)


def sample():
    def model():
        return dict(
            agreement=dict(reverse_max_absolute=0, reverse_ok=True, fd_missing=0, each_entry_any_step=True),
            fd_failures=[],
            timings={k: dict(cpu_s=dict(median=1.0)) for k in ("forward", "jvp", "vjp")},
        )

    return dict(seeds={str(s): dict(models={m: model() for m in b.MODES}) for s in b.SEEDS})


def test_time_and_numerics_per_seed():
    data = sample()
    modes = data["seeds"]["71"]["models"]
    modes["water"]["timings"]["jvp"]["cpu_s"]["median"] = 2.0
    modes["water"]["timings"]["forward"]["cpu_s"]["median"] = 1.25
    modes["canopy"]["timings"]["vjp"]["cpu_s"]["median"] = 1.25001
    modes["water"]["agreement"]["fd_missing"] = 1
    modes["canopy"]["fd_failures"] = [{}]
    r = {(k["seed"], k["mode"]): k for k in b.gates(data)}
    assert len(r) == 6 and r[43, "canopy"]["time_ok"]
    assert not r[71, "canopy"]["time_ok"] and r[71, "water"]["time_ok"]
    assert not r[71, "water"]["derivatives_ok"] and not r[71, "canopy"]["derivatives_ok"]
    assert r[43, "canopy"]["derivatives_ok"]
    modes.pop("water")
    with pytest.raises((ValueError, AssertionError)):
        b.gates(data)


def test_pairwise_disk_reader_uses_one_original_measurement(monkeypatch, tmp_path):
    def read(folder, inputs):
        assert folder == tmp_path
        return {
            k: [dict(mode=m, seed=s, i=i) for s, r in inputs["seeds"].items() for m in r["models"] for i in range(n)]
            for k, n in (("TIMES", 3), ("DIFFERENCES", 12))
        }

    monkeypatch.setattr(b.bench, "tables", read)
    rows = b.tables(tmp_path, sample())
    assert len(rows["TIMES"]) == 18 and len(rows["DIFFERENCES"]) == 72
    for k in ("TIMES", "DIFFERENCES"):
        assert sum(r["mode"] == "old" for r in rows[k]) == len(rows[k]) // 3

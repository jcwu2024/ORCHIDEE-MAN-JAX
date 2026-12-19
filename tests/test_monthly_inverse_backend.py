import json
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from research.monthly_coarse_graining import inverse_backend as adapter
from research.monthly_coarse_graining import shared_inverse
from research.monthly_coarse_graining.delivery_capture import sha


class Record(NamedTuple):
    obs: object


class LinearModel:
    @staticmethod
    def begin(p, state):
        return state + p

    @staticmethod
    def encode(p, norm, days):
        return days * norm + p

    @staticmethod
    def scan(site, initial, params, encoded, p, norm):
        import jax.numpy as jnp

        values = jnp.concatenate((params, params[:2]))
        rows = encoded[:, None] * values + site + initial + p + norm
        return initial, Record(rows)


class ToyBackend(adapter.EncodedInverse):
    model = staticmethod(lambda: LinearModel)

    @staticmethod
    def load_weights(folder, step):
        return np.asarray(1.0), np.asarray(2.0), dict(step=step)


def test_alternate_backend_matches_common_matrix_and_reuses_only_executable():
    backend = ToyBackend(None, dict(step=1))
    # 365 days are sufficient to check the same calendar projection and 4 JVPs.
    days = np.arange(365, dtype=np.float64) / 100
    q = np.ones(4, dtype=np.float64)

    def case(offset):
        return SimpleNamespace(site=np.asarray(offset), state=np.asarray(0.5), params=np.arange(1.0, 5.0) * offset)

    first, times = backend.prepare(case(1.0), days)
    (base, jac), _ = first(q)
    assert not times["weather_build"]["reused"] and not times["inverse_build"]["reused"]
    second, times = backend.prepare(case(2.0), days + 1)
    (other, other_jac), _ = second(q)
    assert times["weather_build"]["reused"] and times["inverse_build"]["reused"]
    assert base.shape == other.shape == (26,)
    assert jac.shape == other_jac.shape == (26, 4)
    assert not np.array_equal(base, other)
    assert not np.array_equal(jac, other_jac)
    delta = np.array([0.1, -0.05, 0.01, 0.02])
    (shifted, shifted_jac), _ = first(q + delta)
    np.testing.assert_allclose(shifted, base + jac @ delta, atol=1e-12, rtol=1e-7)
    np.testing.assert_allclose(shifted_jac, jac, atol=1e-12, rtol=1e-7)
    (again, again_jac), _ = first(q)
    np.testing.assert_array_equal(again, base)
    np.testing.assert_array_equal(again_jac, jac)
    with pytest.raises(ValueError):
        first(np.ones(3))


def test_backend_names_and_sources_equal_frozen_public_forecasts():
    for backend in (adapter.Rooted, adapter.Flux):
        assert backend.name == backend.forecast.name
        assert backend.sources == backend.forecast.sources


def test_flux_weight_receipt_uses_current_public_loader(monkeypatch):
    from research.monthly_coarse_graining import flux_run

    ck = dict(step=210)
    weight = SimpleNamespace(p=np.array([1.0]), norm=np.array([2.0]), receipt=ck, contract={})
    monkeypatch.setattr(flux_run, "load_weights", lambda folder, step: weight)
    assert adapter.Flux.provenance(None, 210) == ck
    backend = adapter.Flux(None, ck)
    np.testing.assert_array_equal(backend.p, weight.p)
    np.testing.assert_array_equal(backend.norm, weight.norm)


def test_adapter_contract_is_immutable_and_shared_inverse_is_unmodified(tmp_path, monkeypatch):
    args = SimpleNamespace(output=tmp_path / "run", resume=False)
    original_sources = shared_inverse.SOURCES
    adapter_source = args.output.with_name(args.output.name + ".inverse_backend.json")
    calls = []

    def fake_run(args, backend):
        assert adapter_source.exists()  # even abrupt exit leaves the frozen adapter receipt
        assert shared_inverse.SOURCES == original_sources
        calls.append(backend.name)
        record = dict(
            complete=True,
            contract=dict(candidate=dict(backend=backend.name, source=adapter.scripts(backend.sources))),
        )
        args.output.mkdir()
        content = json.dumps(record).encode("utf8")
        (args.output / "run.json").write_bytes(content)
        (args.output / "complete.json").write_text(json.dumps(dict(run=sha(content))), encoding="utf8")
        return record

    monkeypatch.setattr(shared_inverse, "run", fake_run)
    out = adapter.run(args, adapter.Rooted)
    assert out["complete"] and calls == ["rooted"]
    (completion,) = args.output.glob("inverse-backend-*.json")
    receipt = json.loads(completion.read_bytes())
    assert receipt["adapter"] == sha(adapter_source.read_bytes())
    args.resume = True
    adapter_source.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="immutable backend"):
        adapter.run(args, adapter.Rooted)
    assert calls == ["rooted"]

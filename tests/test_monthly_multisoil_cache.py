"""D5 cache boundaries, physical specialization and provenance. Synthetic only."""

from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import compact_water as water
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import multisoil_physical as physical


def packet(code, table_code):
    site = namedtuple("Site", "water heat")
    i = table_code - 1
    bounds = np.array([[water.hy.USDA_MCR[i]], [water.hy.USDA_MCS[i]]])
    cfg = water.WaterConfig(np.ones(1), None, None, SimpleNamespace(mc_lin=bounds), None, 0.3, 0.1)
    return site(cfg, SimpleNamespace(njsc=np.array([code], dtype=np.int32)))


def test_separate_control_binding():
    for code in (1, 2, 3, 4, 5, 7):
        good = packet(code, code)
        physical.check_texture(good, code)
        observed = {"njsc": code}
        physical.Kernels(observed)
        assert observed["water_thresholds"] == ("legacy2" if code == 2 else "indexed")
        other = 2 if code != 2 else 1
        for bad in (packet(other, code), packet(code, other), packet(other, other)):
            with pytest.raises(ValueError):
                physical.check_texture(bad, code)
    bound = physical.bind2(lambda site: site)(packet(2, 2))
    assert type(bound.water) is water.StaticUSDA2
    with pytest.raises(ValueError):
        physical.check_texture(bound, 2)


def test_mixed_versions_rejected(monkeypatch):
    import json

    old = [{"source": {"key": k}, "njsc": 1} for k in pairs.V1]
    monkeypatch.setattr(pairs, "V1", {k: pairs.sha(json.dumps({"key": k}).encode()) for k in pairs.V1})
    monkeypatch.setattr(pairs, "scripts", lambda keys: {"current": keys[-1]})
    assert pairs.check_sources(*old) == "ecd47e8e"
    old[1]["source"] = pairs.scripts(physical.SOURCES)
    with pytest.raises(ValueError, match="sources"):
        pairs.check_sources(*old)


def test_cutoff_and_receipt(tmp_path):
    assert cache.periods(1995) == ((1961, 1995),)
    assert cache.periods(2010) == ((1961, 1995), (1996, 2010))
    for bad in ("1995", 1996, True, 2010.0, 1960):
        with pytest.raises(ValueError):
            cache.periods(bad)
    with pytest.raises(ValueError, match="pin"):
        cache.load(tmp_path, "synthetic", "base", last=1995, pin=None)
    cache.store.seal(tmp_path, {"site": "synthetic"})
    with pytest.raises(ValueError):
        cache.load(tmp_path, "synthetic", "base", last=1995, pin="f" * 64)
    with pytest.raises(ValueError, match="columns"):
        cache.join([{"a": np.ones(4)}, {"b": np.ones(4)}])


def test_35_year_loader_never_requests_suffix(monkeypatch, tmp_path):
    years = 35 * 365
    called = []
    init = dict(
        site=SimpleNamespace(heat=SimpleNamespace(njsc=np.array([3])), arjv=3.0),
        column=SimpleNamespace(clock=0, plant=SimpleNamespace(carbon=0)),
        seed=0,
        params=np.ones(4),
    )
    link = {"params": [1.0] * 4}
    r = dict(
        format="D5-cache-1",
        njsc=3,
        site="synthetic",
        initial="first",
        paper=dict(arjv=3.0, parameter_readback=[1.0] * 4),
        materials={},
        properties={},
        years=list(range(50)),
        inputs="input",
        label_sources={},
        drivers={"1995": "driver"},
        arms={"base": dict(link=link, files={"1995": "labels"})},
    )

    def fake_read(path, digest):
        called.append(path.name)
        if digest == "first":
            return init
        if digest == "driver":
            raw = {f"raw.{k}": np.zeros((years, 4)) for k in (*cache.source.RAW, "Height_Lev1", "Height_Levuv")}
            return raw | {"half.clock": np.arange(years)}
        assert digest == "labels"
        return {k: np.zeros(years) for k in cache.TARGETS}

    monkeypatch.setattr(cache.pkg, "read_npz", fake_read)
    monkeypatch.setattr(cache.pkg, "rebuild", lambda x: x)
    monkeypatch.setattr(cache, "check_properties", lambda *_: {})
    monkeypatch.setattr(cache.labels, "binding", lambda *_: link)
    monkeypatch.setattr(cache.source, "join", lambda x: x[0])
    monkeypatch.setattr(cache.source, "check_weather", lambda x, y, s: len(y))
    monkeypatch.setattr(cache, "example", lambda s, days, z, p: days)
    n, raw = cache.read_data(tmp_path, "synthetic", r, "base", last=1995)
    assert called == ["initial.npz", "forcing-1995.npz", "base-1995.npz"]
    assert n == 35 and raw["Height_Lev1"].shape == (years, 4)

import json

import numpy as np
import pytest

from research.monthly_coarse_graining import compact_archive
from research.monthly_coarse_graining import confirm_protocol as protocol


def test_prespecified_four_axis_design_and_noise():
    seeds = set()
    for index in range(protocol.COUNT):
        trial = protocol.trial(index)
        assert trial == protocol.trial(index)
        assert tuple(trial["seeds"]) == tuple(trial["multipliers"]) == protocol.ARMS
        scale = np.asarray(list(trial["multipliers"].values()))
        np.testing.assert_array_equal(scale[0], 1.0)
        assert np.all(scale > protocol.inverse.LOWER) and np.all(scale < protocol.inverse.UPPER)
        normalized = (scale[1:] - 1.0) / np.array(trial["amplitudes"])
        np.testing.assert_allclose(normalized.T @ normalized, 4 * np.eye(4), rtol=0.0, atol=1.0e-13)
        seeds.update(trial["seeds"].values())
    assert len(seeds) == 5 * protocol.COUNT
    with pytest.raises(ValueError, match="index"):
        protocol.trial(protocol.COUNT)


def test_previous_and_excluded_neighbor_blocks_not_reused():
    codes = [f"{lon:03d}.0-105.0" for lon in range(1, 350, 2)]
    groups, info = protocol.draw(codes, ["001.0-105.0"], ["031.0-105.0"])
    assert info["blocks"] == 33 and info["sites"] == 165
    assert protocol.draw(codes[::-1], ["001.0-105.0"], ["031.0-105.0"]) == (groups, info)
    assert len(set(map(compact_archive.block, groups["confirm"]))) == protocol.COUNT
    assert all(list(compact_archive.block(code)) not in info["excluded_blocks"] for code in groups["confirm"])


def test_independent_reconstruction_rejects_even_resealed_wrong_trial(monkeypatch, tmp_path):
    sites = [f"{i * 10 + 1:03d}.0-105.0" for i in range(protocol.COUNT)]
    allowed = {s: {"site": s} for s in sites}
    group = {"confirm": sites}
    monkeypatch.setattr(protocol, "static_pool", lambda _: (allowed, group, {}))
    monkeypatch.setattr(compact_archive, "inventory", lambda _: {s: {"batch": i} for i, s in enumerate(sites)})
    draw = protocol.design(group, {}, allowed)
    draw.update(parent="selection", root="here")
    for i, row in enumerate(draw["sites"]):
        row["origin"] = {"batch": i}

    def write():
        data = json.dumps(draw).encode()
        (tmp_path / "selection.json").write_bytes(data)
        (tmp_path / "selection-complete.json").write_text(json.dumps({"run": protocol.sha(data)}))

    write()
    assert protocol.read(tmp_path)[0] == draw
    draw["trials"][sites[0]]["multipliers"]["base"][0] = 1.01
    write()
    with pytest.raises(ValueError, match="design changed"):
        protocol.read(tmp_path)

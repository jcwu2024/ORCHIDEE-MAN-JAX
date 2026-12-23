"""Light tests for the D3 train-only contract. No production archives are opened."""

from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

from research.monthly_coarse_graining import teacher_bulk as bulk
from research.monthly_coarse_graining import teacher_bulk_accept as accept
from research.monthly_coarse_graining import teacher_bulk_data as data
from research.monthly_coarse_graining import teacher_bulk_design as design
from research.monthly_coarse_graining import teacher_bulk_inputs as source
from research.monthly_coarse_graining import teacher_bulk_run as run

SITE = "101.0-097.0"
SHORT = "253.0-105.0"
P = np.array([70.0, 0.29, 0.4, 10.0])
PIN = "e" * 64


def index(site, group, last):
    record = dict(
        contract=bulk.contract(),
        site=site,
        group=group,
        design=design.TABLE_SHA256,
        inputs=PIN,
        begin=1961,
        last=last,
        last_clock=(last - 1960) * 17520,
        blocks={},
    )
    keys = [str(x) for x in bulk.store.ENDS if x <= last]
    if last == 1966:
        keys.append("1966")
        record["year"] = dict(half="a" * 64, raw="b" * 64)
    for arm in run.arms(site, group):
        record["blocks"][arm] = {k: sha256((arm + k).encode()).hexdigest() for k in keys}
    return record


def test_only_training_roster_eligible():
    assert [len(bulk.inventory.candidate_sites(priority=g)) for g in bulk.inventory.PRIORITIES] == [35, 23, 26]
    assert len(bulk.SITES) == 84
    assert len(accept.short_sites()) == 4 and data.horizon(SHORT) == 1966 and data.horizon(SITE) == 1995
    assert sum(len(run.arms(s, "extra")) for s in design.selected_sites()) == 80
    for site in bulk.store.SITES:
        with pytest.raises(ValueError, match="D2"):
            run.arms(site, "base")
    for site in ("../", "000.0-000.0", "", None):
        with pytest.raises(ValueError):
            bulk.scope(site)
    with pytest.raises(ValueError):
        run.arms("285.0-083.0", "extra")
    with pytest.raises(ValueError):
        run.binding(SITE, "base", "mixed_hi", PIN, P)
    with pytest.raises(ValueError):
        run.binding(SITE, "extra", "vc90", PIN, P)


def test_arm_physical_vs_empirical_bounds():
    plus = run.binding(SITE, "extra", "maint_plus", PIN, P)
    assert plus["outside_calibration"] == ["MAINT_RESP_SLOPE_C"]
    np.testing.assert_array_equal(plus["params"], P * [1, 1.15, 1, 1])
    assert run.binding(SITE, "base", "base", PIN, P)["outside_calibration"] == []
    with pytest.raises(ValueError, match="physical parameter"):
        run.binding(SITE, "extra", "alloc_plus", PIN, np.array([20, 0.3, 0.74, 10]))
    with pytest.raises(ValueError, match="finite"):
        run.binding(SITE, "base", "vc90", PIN, np.array([np.nan, 0.1, 0.2, 9]))
    local = [run.binding(SITE, g, a, PIN, P)["scales"] for g in ("base", "extra") for a in run.arms(SITE, g)]
    assert np.linalg.matrix_rank(np.array(local[:5]) - 1) == 2
    assert np.linalg.matrix_rank(np.array(local) - 1) == 4


@pytest.mark.parametrize("site,last", [(SITE, 1995), (SITE, 2000), (SHORT, 1966)])
@pytest.mark.parametrize("group", ["base", "extra"])
def test_index_rejects_every_unregistered_time_or_direction(site, last, group):
    record = index(site, group, last)
    data.check_index(record, site, group, last)
    for field, value in (("inputs", "xx"), ("design", "x"), ("begin", 1963), ("last_clock", 0), ("last", 2010)):
        with pytest.raises(ValueError):
            data.check_index(dict(record, **{field: value}), site, group, last)
    for edit in ("gap", "future", "wrong_arm", "duplicate"):
        other = deepcopy(record)
        block = next(iter(other["blocks"].values()))
        if edit == "gap":
            del block["1965"]
        elif edit == "future":
            block["2005"] = PIN
        elif edit == "wrong_arm":
            other["blocks"]["mixed_lo"] = block
        else:
            block["1965"] = PIN
        with pytest.raises(ValueError):
            data.check_index(other, site, group, last)


@pytest.mark.parametrize("site,last", [(SHORT, 1995), (SHORT, 2000), (SITE, 1966), (SITE, 2000), (SITE, 2010)])
def test_fit_entry_refuses_other_windows_before_opening(tmp_path, site, last):
    with pytest.raises(ValueError, match="horizon"):
        data.training_site(tmp_path, site, "base", PIN, last=last)
    with pytest.raises(ValueError):
        data.open_window(tmp_path, site, "base", None, last=1995)


def test_short_window_excludes_all_files_beyond_1966(tmp_path):
    folder = bulk.station(tmp_path, SHORT)
    for name in ("input-01", "accept-01"):
        path = folder / name
        path.mkdir(parents=True)
        (path / "complete.json").touch()
    allowed = data.allowed_paths(tmp_path, SHORT, "base", 1966)
    assert len(allowed) == 1 + 2 + 5 * 3 + 2 + 5
    assert all("1970" not in str(p.relative_to(folder)) for p in allowed)
    assert {p.name for p in allowed if "1966" in p.name} == {f"{k}-1966.npz" for k in ("half", "raw", *bulk.BASE)}
    (folder / "accept-02").mkdir()
    (folder / "accept-02" / "complete.json").touch()
    with pytest.raises(ValueError, match="one successful"):
        source.successful(tmp_path, SHORT, "accept")


def test_sixth_year_materialization_cuts_every_time_array(tmp_path):
    folder = tmp_path / "input"
    folder.mkdir()
    output = tmp_path / "short"
    output.mkdir()
    values = np.arange(5 * 365)
    meta = {}
    for k in ("raw", "half"):
        meta[k] = bulk.store.saved(folder / f"{k}-1970.npz", {"temperature": values, "tide_height": np.arange(584)})
    digest = bulk.store.seal(folder, dict(blocks={"1970": meta}))
    result = accept.short_inputs(folder, output, digest)
    for k, pin in result.items():
        part = data.pkg.read_npz(output / f"{k}-1966.npz", pin)
        np.testing.assert_array_equal(part["temperature"], values[:365])
        np.testing.assert_array_equal(part["tide_height"], np.arange(584))

"""D2 archive mutation, restart and leakage checks. No scientific inputs required."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import daily_fit
from research.monthly_coarse_graining import teacher50_accept as accept
from research.monthly_coarse_graining import teacher50_data as data
from research.monthly_coarse_graining import teacher50_replay as replay
from research.monthly_coarse_graining import teacher50_run as run
from research.monthly_coarse_graining import teacher50_smoke as smoke
from research.monthly_coarse_graining import teacher50_store as store

SITE = store.SITES[0]


def index(last=1995):
    return dict(
        contract=store.contract(),
        site=SITE,
        inputs="f" * 64,
        begin=1961,
        last=last,
        last_clock=(last - 1960) * 17520,
        blocks={
            arm: {str(y): f"{k * 10000 + y:064x}" for y in store.ENDS if y <= last} for k, arm in enumerate(store.ARMS)
        },
    )


@pytest.mark.parametrize("last,n,clock", [(1995, 7, 613200), (2000, 8, 700800)])
def test_training_index_and_allowed_files(tmp_path, last, n, clock):
    x = index(last)
    data.check_index(x, SITE, last)
    assert x["last_clock"] == clock
    allowed = smoke.paths(tmp_path / "input", tmp_path / "labels", last)
    assert len(allowed) == 1 + 2 * n + 5 * (2 * n + 1)
    assert all(
        str(last + 5) not in p.relative_to(tmp_path.resolve()).parts and str(last + 5) not in p.name for p in allowed
    )
    assert (tmp_path / "labels" / "base" / str(last) / "labels.npz").resolve() in allowed
    assert (tmp_path / "input" / f"half-{last + 5}.npz").resolve() not in allowed
    assert (tmp_path / "labels" / "mixed_hi" / "1965" / "labels.npz").resolve() not in allowed


@pytest.mark.parametrize("change", ["future", "gap", "mix", "time", "swap", "duplicate", "unrecognized", "origin"])
def test_bad_training_index_never_reaches_arrays(change):
    x = index()
    if change == "future":
        x["blocks"]["base"]["2000"] = "d" * 64
    elif change == "gap":
        del x["blocks"]["vc90"]["1965"]
    elif change == "mix":
        x["blocks"]["mixed_hi"] = x["blocks"].pop("slow_minus")
    elif change == "time":
        x["last_clock"] += 48
    elif change == "swap":
        x["site"] = store.SITES[1]
    elif change == "duplicate":
        x["blocks"]["base"]["1995"] = x["blocks"]["vc90"]["1995"]
    elif change == "unrecognized":
        x["endpoint"] = 3
    else:
        x["begin"] = 1963
    with pytest.raises(ValueError):
        data.check_index(x, SITE, 1995)


def test_invalid_cutoffs_and_site_scope(tmp_path):
    for last in (1996, 1985, 2010, 1995.0):
        with pytest.raises(ValueError):
            data.check_index(index(), SITE, last)
    for site, arm in (("unknown", "base"), (SITE, "mixed_lo"), (SITE, "mixed_hi"), (SITE, "../base")):
        with pytest.raises(ValueError):
            run.binding(site, arm, "0" * 64, np.ones(4))
    with pytest.raises(ValueError, match="training pin"):
        data.TrainingSite(SITE, tmp_path, tmp_path, tmp_path, None)


def test_no_training_from_a_partial_or_replaced_acceptance(tmp_path):
    child = tmp_path / "train-1995"
    child.mkdir()
    pinned = store.seal(child, index())
    with pytest.raises(FileNotFoundError):
        data.TrainingSite(SITE, tmp_path, tmp_path, tmp_path, pinned)
    report = dict(
        site=SITE,
        stage="accept",
        contract=store.contract(),
        source=store.scripts(accept.SOURCES),
        physics=store.native.PHYSICS,
        runtime=dict(source_sha256=store.PACKAGE),
        backend="cpu",
        precision="float64",
        indexes={"1995": "c" * 64},
    )
    parent = store.seal(tmp_path, report)
    with pytest.raises(ValueError, match="replaced"):
        data.TrainingSite(SITE, tmp_path, tmp_path, tmp_path, parent)
    (tmp_path / "failure.json").write_text("{}")
    with pytest.raises(ValueError, match="failed stage"):
        data.TrainingSite(SITE, tmp_path, tmp_path, tmp_path, parent)


def test_receipt_and_state_chain_cannot_be_substituted(tmp_path):
    link = run.binding(SITE, "vc90", "a" * 64, np.array([60.0, 0.2, 0.35, 80.0]))
    assert link["params"] == [54.0, 0.2, 0.35, 80.0]
    meta = run.header(link, 1970, "b" * 64)
    assert meta["before"] == 87600 and meta["after"] == 175200
    digest = store.seal(tmp_path, dict(header=meta))
    for key, value in (("previous", "f" * 64), ("last", 1975), ("link", dict(link, arm="vc110"))):
        bad = copy.deepcopy(meta)
        bad[key] = value
        with pytest.raises(ValueError, match="broken trajectory chain"):
            run.read_block(tmp_path, bad, expected=digest)
    with pytest.raises(ValueError, match="immutable"):
        store.seal(tmp_path, dict(header=meta))
    (tmp_path / "run.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="run.json"):
        store.sealed(tmp_path, digest)


def test_gap_and_extra_archive_children_fail(tmp_path):
    assert not run.prefix(tmp_path)
    (tmp_path / "1965").mkdir()
    assert run.prefix(tmp_path) == (1965,)
    (tmp_path / "1975").mkdir()
    with pytest.raises(ValueError, match="missing"):
        run.prefix(tmp_path)


def test_real_npz_corruption_and_time_shift(tmp_path):
    fields = {f"test{k}": np.zeros(store.DAYS, dtype=np.uint8) for k in range(53)}
    fields["clock"] = 48 * np.arange(1, store.DAYS + 1) + 48
    path = tmp_path / "labels.npz"
    meta = run.header(run.binding(SITE, "base", "d" * 64, np.ones(4)), 1965, "d" * 64)
    digest = store.seal(tmp_path, dict(header=meta, labels=store.saved(path, fields)))
    with pytest.raises(AssertionError):
        run.read_block(tmp_path, meta, expected=digest)
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(ValueError, match="labels.npz"):
        run.read_block(tmp_path, meta, expected=digest)


def test_replay_requires_bitwise_and_ledger_zero_masks():
    assert replay.exact(dict(x=np.zeros(2)), dict(x=np.zeros(2))) == 2
    with pytest.raises(ValueError, match="bitwise"):
        replay.exact(dict(x=np.array([-0.0])), dict(x=np.array([0.0])))
    ref = dict(gpp=np.zeros((2, 48)), clock=48 * np.arange(1, 3))
    value = copy.deepcopy(ref)
    value["gpp"][0, 0] = 1e-12
    with pytest.raises(AssertionError):
        accept.compare(value, ref, 2)


def test_streamed_normalization_matches_legacy_and_refuses_wrong_window():
    rng = np.random.default_rng(73)

    def sample(mu):
        return SimpleNamespace(
            weather=rng.normal(mu, 2, (5, 48, 13)),
            qair=rng.normal(0, 1, (5, 48)),
            target=SimpleNamespace(qsurf=rng.normal(mu, 0.1, (5, 48)), stempdiag=rng.normal(296 + mu, 3, (5, 48, 11))),
        )

    samples = [sample(i) for i in (0, 4, -2, 10)]
    expected = daily_fit.normalize(samples)
    actual = data._moments(iter(samples))
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_allclose(a.offset, b.offset, rtol=0, atol=2e-12)
        np.testing.assert_allclose(a.divisor, b.divisor, rtol=0, atol=2e-12)
    row = SimpleNamespace(
        case=SimpleNamespace(days=SimpleNamespace(end_clock=np.array([48, 700800]))), sample=samples[0]
    )
    with pytest.raises(AssertionError):
        data.normalize([row])
    with pytest.raises(ValueError):
        data.normalize([], last=2010)
    with pytest.raises(ValueError, match="empty training"):
        data.normalize([])

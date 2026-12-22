"""The mean checkpoint is a verified, independent inference source, never a restart."""

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_mean_fit as mean


def test_average_double_precision_with_independent_control():
    x = np.random.default_rng(1).normal(size=(4, 34512))
    result, gap = mean.arithmetic(x)
    np.testing.assert_array_equal(result, np.add.reduce(x) / 4)
    assert 0 < gap < 1.0e-12
    same = np.asarray(0.3)
    assert mean.arithmetic([same] * 4)[0] == same
    for bad in (x[:3], x.astype("f"), [x[0]] * 3 + [x[3, :1]], x * np.inf):
        with pytest.raises(ValueError):
            mean.arithmetic(bad)


def test_tree_same_seed_and_normalization_only():
    def toy(i):
        return {"hi": np.full((3, 2), i, dtype="d"), "lo": np.asarray(4.0)}, (np.array([1.0, 2.0]),)

    models = {s: toy(i) for i, s in enumerate(mean.STEPS)}
    weights, norm, proof = mean.reduce_models(models)
    np.testing.assert_array_equal(weights["hi"], np.full((3, 2), 1.5))
    np.testing.assert_array_equal(norm[0], [1.0, 2.0])
    assert weights["lo"] == 4.0 and proof["entries"] == 7 and proof["leaves"] == 2
    with pytest.raises(ValueError):
        mean.reduce_models(dict(reversed(models.items())))
    models[174][1][0][1] += 0.01
    with pytest.raises(AssertionError):
        mean.reduce_models(models)


@pytest.mark.parametrize("name", ["mean8", "mean20"])
def test_boundaries_and_correct_parent_are_required(name):
    m = dict(
        epochs=4,
        completed=232,
        objective="joint",
        contract=dict(coefficients=[1, 1]),
        history=[dict(epoch=(i - 1) // 58 + 1, step=i) for i in range(1, 233)],
        checkpoints={str(k): {} for k in mean.STEPS},
    )
    q = dict(name=mean.PARENTS[name], seed=71, nlong=int(name[4:]), step=232)
    mean.check_parent(m, q, name, 71)
    for k, v in (("name", "historical"), ("seed", 43), ("step", 174), ("nlong", 17)):
        with pytest.raises(ValueError):
            mean.check_parent(m, dict(q, **{k: v}), name, 71)
    m["history"][-1]["epoch"] = 3
    with pytest.raises(ValueError):
        mean.check_parent(m, q, name, 71)
    assert mean.sha(mean.PLAN) == mean.PLAN_SHA


def test_no_optimizer_or_other_checkpoint_is_permitted(tmp_path):
    bad = {"232": {"file": "weights-00232.npz", "sha": "abc", "optimizer": "bogus"}}
    with pytest.raises(ValueError):
        mean.reload_export(tmp_path, dict(resumable=False, checkpoints=bad), "", None)


def test_registry_keeps_both_combinations_separate(tmp_path, monkeypatch):
    def read(root, folder):
        return dict(roster={}, contract=dict(years={"one": 6}))

    monkeypatch.setattr(mean, "verify_fit", read)
    monkeypatch.setattr(mean.registry, "_parent_history", lambda m, n, s: dict(m, origin=(n, s)))
    monkeypatch.setattr(mean.registry.pair.shared_assess, "provenance", lambda *args: {})
    for name in mean.PARENTS:
        path, meta, _, _ = mean.registry._resolve(tmp_path, name, 43)
        assert meta["origin"] == (name, 43)
        assert path == tmp_path / mean.BASE / name / "43"
    with pytest.raises(ValueError):
        mean.location(tmp_path, "../mean8", 71)

"""Local synthetic checks on repeat scope, sampling, replay gates and checkpoint round trips."""

import numpy as np
import pytest

from research.monthly_coarse_graining import seed_assess as assess
from research.monthly_coarse_graining import seed_fit as fit


def test_frozen_protocol_and_shared_inference():
    assert fit.sha(fit.PLAN.read_bytes()) == fit.PLAN_SHA == assess.protocol_digest()
    assert set(fit.architecture.SOURCES) < set(fit.SOURCES) <= set(assess.source_ids())
    assert fit.COUNTS == assess.COUNTS and fit.SEEDS == assess.SEEDS
    for task in fit.SITES:
        for mode in fit.MODES:
            for variant in fit.COUNTS:
                for seed in fit.SEEDS:
                    assert fit.configuration(task, mode, variant, seed) == assess.network(variant, seed)


@pytest.mark.parametrize(
    "task,mode,name,seed",
    [
        ("core29", "short", "m96", 1),
        ("expanded", "pre", "m48", 17),
        ("10B", "short", "m48", 43),
        ("matched", "short", "attention", 71),
        ("expanded", "extended", "attention", 71),
        ("core29", "pre", "control", 43),
    ],
)
def test_reject_unregistered_repeats(task, mode, name, seed):
    with pytest.raises(ValueError):
        fit.configuration(task, mode, name, seed)


@pytest.mark.parametrize("task", fit.SITES)
def test_order_is_paired_across_training_phases(task):
    sites = [f"s{i}" for i in range(fit.SITES[task])]
    orders = []
    for seed in fit.SEEDS:
        a, b = [fit.schedule(sites, task, mode, seed) for mode in fit.MODES]
        assert a[: len(b)] == b
        assert len(a) == 2 * len(b) == fit.capacity.STEPS[task][0]
        assert sum(len(k) == 1 for _, k in a) == (20 if task == "core29" else 0)
        assert sum(len(k) for _, k in b) == 50 * len(sites)
        orders.append(b)
    assert orders[0] != orders[1]
    with pytest.raises(ValueError):
        fit.schedule(sites[:-1] + sites[:1], task, "pre", 43)


@pytest.mark.parametrize("name", fit.COUNTS)
def test_fresh_parameters_and_architecture_round_trip(name, tmp_path):
    import jax

    from research.monthly_coarse_graining.daily_boundary import Norm, Scale

    def neutral(count):
        return Scale(np.zeros(count), np.ones(count))

    with jax.enable_x64(True):
        norm = Norm(neutral(13), neutral(()), neutral(11))
        net = fit.configuration("expanded", "short", name, 43)
        p = fit.initial(net)
        assert sum(v.size for v in jax.tree.leaves(p)) == fit.COUNTS[name]
        other = fit.initial(dict(net, seed=71))
        assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(other), strict=True))
        path = tmp_path / "weights.npz"
        digest = fit.shared_fit.fit.save(path, p, norm)
        reloaded = fit.restore(path, digest, net)
        jax.tree.map(np.testing.assert_array_equal, (p, norm), reloaded)
        with pytest.raises(ValueError):
            fit.restore(path, digest, dict(net, width=12))


def test_each_control_must_match_variant_and_all_checkpoints():
    r = dict(
        control=True,
        task="core29",
        variant="m48",
        mode="pre",
        network=fit.replay.CONFIG,
        parameters=34512,
        contract=dict(seed=17, protocol=fit.PLAN_SHA),
        source=fit.scripts(fit.SOURCES),
        physics=fit.replay.PHYSICS,
        completed=10,
        history=[dict(step=k, replay=dict(pass_all=True)) for k in range(1, 11)],
        checkpoints={str(k): {} for k in fit.replay.STEPS},
        checks={str(k): dict(identical_files=True) for k in fit.replay.STEPS},
    )
    fit.controls_ok(r, "pre", "m48")
    for mode, name in [("short", "m48"), ("pre", "m96")]:
        with pytest.raises(ValueError):
            fit.controls_ok(r, mode, name)
    r["checks"]["5"] = dict(identical_files=False, numeric=dict(pass_all=False))
    with pytest.raises(ValueError):
        fit.controls_ok(r, "pre", "m48")

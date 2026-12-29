"""No local compilation or training. Confirm dedicated use of paired continuations."""

from research.monthly_coarse_graining import sapling_overnight as launch
from research.monthly_coarse_graining import sapling_training as training


def test_no_pilot_reuse_and_six_pairs():
    assert training.pool.digest(training.pool.HERE / "SAPLING_OVERNIGHT.md") == training.CONTRACT
    queues = launch.queues(False)
    assert len(queues) == launch.CORE_COUNT == 6 and all(len(q) == 4 for q in queues)
    assert {q[0][:2] for q in queues} == set(training.PAIRS)
    ids = [launch.slug(task) for q in queues for task in q]
    assert len(set(ids)) == 24
    for q in queues:
        assert [t[2:] for t in q] == [("F2", "train"), ("F2", "eval"), ("F3", "train"), ("F3", "eval")]
        assert len({t[:2] for t in q}) == 1
        assert all(launch.supervisor.identifier(t) for t in q)


def test_batches():
    for s, arm in training.PAIRS:
        for k in (2, 3):
            cfg = training.schedule(k, False, s)
            assert cfg == training.plan.d13.schedule("F" + str(k))
            assert list(map(len, cfg["order"])) == [4] * 90 + [3]
            assert cfg["schedule"] == [50, 365, 50, 4, 1e-4]
            assert cfg["seed"] == 20263227 + k
        if s != 43:
            assert len(training.PARENTS[s, arm]) == 64
    assert [len(training.schedule(2, True, s)["order"][0]) for s, _ in launch.CHECK] == [4, 3]


def test_dedicated_script():
    src = (training.pool.HERE / "overnight-cpu.sh").read_text()
    assert "#SBATCH --time=09:59:00" in src
    assert "--cpus-per-task=6" in src and "#SBATCH --partition=cnall" in src
    assert all(x not in src for x in ("#SBATCH --mem", "--exclusive", "--nodelist", "sbatch ", "--gres"))
    assert "SAPLING_READY" in src and "SLURM_STEP_ID" in src

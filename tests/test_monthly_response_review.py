import json

import numpy as np
import pytest

from research.monthly_coarse_graining import response_review as review

TASKS = [(1, [("one", "vc90")])]


def fixture():
    b, p = [1.0] * 5 + [2.0] * 10, [3.0] * 5 + [4.0] * 10
    x = [0.0] * 18
    x[7], x[16], x[17] = 1e-11, 2e-11, 1
    # Used solely to exercise the independent accounting of the components.
    loss = (3 + 4 * 7) / 5 + 0.1 * 0.25
    example = dict(key=["one", "vc90"], loss=loss, stats=x, parts=b + p + [0.25] * 6, cpu_s=4.4)
    return dict(step=1, epoch=1, examples=[example], loss=loss, norm=1.2, update=0.01, cpu_s=4.6, wall_s=4.8)


def test_two_arm_weights_negative_days_and_clipping():
    rows = [fixture()]
    out = review.history(rows, TASKS, 0.1)
    assert out["max_balance"] == 2e-11 and out["total_negative_days"] == 1
    assert out["negative"][0]["arm"] == "vc90"
    assert out["by_epoch"]["1"]["clipped"] == 1
    assert out["total"]["objective_fraction"] == pytest.approx(0.025 / 6.225)
    assert out["total"]["trajectories"] == 2
    with pytest.raises(AssertionError):
        review.history(rows, TASKS, 0.0)


@pytest.mark.parametrize("index,value", [(7, 1e-8), (16, 1e-7), (8, 1.5), (17, -1), (5, 1), (2, np.nan)])
def test_each_arm_keeps_balance_and_count_checks(index, value):
    row = fixture()
    row["examples"][0]["stats"][index] = value
    with pytest.raises(ValueError):
        review.history([row], TASKS, 0.1)


def test_reject_incomplete_or_changed_update():
    row = fixture()
    with pytest.raises(ValueError, match="incomplete"):
        review.history([], TASKS, 0.1)
    with pytest.raises(ValueError, match="order"):
        review.history([row], [(1, [("one", "vc110")])], 0.1)
    row["examples"][0]["parts"][19] = 200.0
    with pytest.raises(AssertionError):
        review.history([row], TASKS, 0.1)


def test_reject_partial_checkpoints(tmp_path):
    with pytest.raises(ValueError, match="required checkpoints"):
        review.states(tmp_path, {"0": {}})


def interrupted_pair(root):
    before = root / "first"
    after = root / "continued"
    before.mkdir()
    after.mkdir()

    def sample(end, start):
        checkpoints = {}
        for i in (0, 1, 5, 10, 29, 58):
            if start <= i <= end:
                row = {}
                for kind, file, digest in (("weights", "file", "sha"), ("optimizer", "optimizer", "optimizer_sha")):
                    name = f"{kind}-{i:05d}.npz"
                    contents = f"{kind}-{i}".encode()
                    (after if start else before).joinpath(name).write_bytes(contents)
                    row[file], row[digest] = name, review.sha(contents)
                checkpoints[str(i)] = row
        return dict(
            history=[{"step": i} for i in range(1, end + 1)],
            completed=end,
            contract={"seed": 17},
            runtime={"x64": True},
            cpu_s=8.0,
            wall_s=9.0,
            peak_mib=2.0,
            cpu=2,
            git="source",
            checkpoints=checkpoints,
            command=["response_pair.py"],
        )

    parent = sample(29, 0)
    child = sample(58, 29)
    raw = json.dumps(parent).encode()
    (before / "run.json").write_bytes(raw)
    child["resume"] = dict(step=29, run=review.sha(raw), optimizer=parent["checkpoints"]["29"]["optimizer_sha"])
    child["command"].extend(["--resume", str(before)])
    return before, after, child


def test_resume_review_binds_both_ranges_and_verifies_overlap(tmp_path):
    before, after, r = interrupted_pair(tmp_path)
    keys, owners, segments = review.checkpoint_chain(after, r)
    assert set(map(int, keys)) == {0, 1, 5, 10, 29, 58}
    assert owners["0"] == before and owners["58"] == after
    assert [x["through"] for x in segments] == [29, 58]
    assert sum(x["cpu_s"] for x in segments) == 16
    (before / "optimizer-00029.npz").write_bytes(b"not the original optimizer")
    with pytest.raises(ValueError):
        review.checkpoint_chain(after, r)


@pytest.mark.parametrize("what", ("history", "source", "optimizer", "seam", "missing", "path"))
def test_disallow_unproven_continuation(tmp_path, what):
    before, after, r = interrupted_pair(tmp_path)
    if what == "history":
        r["history"][4]["step"] = 6
    elif what == "source":
        r["contract"]["seed"] = 43
    elif what == "optimizer":
        r["resume"]["optimizer"] = "x"
    elif what == "seam":
        r["checkpoints"]["29"]["sha"] = "x"
    elif what == "missing":
        del r["checkpoints"]["29"]
    else:
        r["command"] = ["response_pair.py"]
    with pytest.raises(ValueError):
        review.checkpoint_chain(after, r)

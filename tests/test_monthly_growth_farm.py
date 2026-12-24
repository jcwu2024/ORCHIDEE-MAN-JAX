"""Tiny packaging, manifest, array and progress checks without Slurm or JAX compilation."""

import pytest

from research.monthly_coarse_graining import growth_farm as farm
from research.monthly_coarse_graining import growth_port_format as port


def example(tmp_path):
    job = tmp_path / "fit.json"
    steps = [[10, "station", "original"]]
    common = dict(prepare="prepare", release="release")
    for key in ("dataset", "fit"):
        (tmp_path / key).mkdir()
    a = port.publish(tmp_path / "dataset", "teacher", dict(steps=steps, **common))
    b = port.publish(tmp_path / "fit", "model", common)
    port.write_json(job, dict(format=port.FORMAT, steps=steps, model=b, bundle=a))
    items = [farm.task(tmp_path, name + "=fit", "dataset") for name in ("model-a", "model-b", "model-c")]
    return job, dict(
        format=port.FORMAT, tag="tag", name="batch", commit="a" * 40, partition="cnall",
        parallel=2, threads=2, minutes=60, bundle="dataset", tasks=items,
    )


def test_charge_is_all_tasks_and_partial_restart_keeps_indices(tmp_path):
    _, p = example(tmp_path)
    pin = "b" * 64
    preview = farm.preview(p, pin)
    assert preview["upper_cny"] == "0.30" and "--array=0-2%2" in preview["command"]
    assert "--nodelist" not in preview["command"] and "--mem" not in preview["command"]
    gpu = farm.preview(dict(p, partition="gnall"), pin, [0, 2])
    assert "--array=0,2%2" in gpu["command"] and "--gres=gpu:1" in gpu["command"]
    assert gpu["gpu_hours"] == 2 and gpu["upper_cny"] == "4.60"
    for kw in (dict(name="../bad"), dict(input_tag="../outside"), dict(parallel=4), dict(threads=0), dict(tasks=[p["tasks"][0]] * 2)):
        with pytest.raises(ValueError):
            farm.preview({**p, **kw}, pin)
    for sel in ([], [-1], [2, 2], [0, 3]):
        with pytest.raises(ValueError):
            farm.preview(p, pin, sel)


def test_allocation_and_job_digest(tmp_path):
    job, p = example(tmp_path)
    env = dict(
        SLURM_JOB_ID="1", SLURM_JOB_PARTITION="cnall", SLURM_ARRAY_TASK_ID="1",
        SLURM_CPUS_PER_TASK="2", SLURM_JOB_NUM_NODES="1", SLURM_NTASKS="1",
    )
    assert farm.validate_dispatch(p, 1, "cpu", job, None, env) == p["tasks"][1]
    assert farm.validate_dispatch(p, 0, "cpu", job, 1, {}) == p["tasks"][0]
    for index, backend, limit in ((0, "cpu", None), (1, "gpu", None), (1, "cpu", 1)):
        with pytest.raises(ValueError):
            farm.validate_dispatch(p, index, backend, job, limit, env)
    with pytest.raises(ValueError):
        farm.validate_dispatch(dict(p, threads=8), 0, "cpu", job, None, {})
    job.write_text("{}", encoding="ascii")
    with pytest.raises(ValueError, match="changed job"):
        farm.validate_dispatch(p, 1, "cpu", job, None, env)


def test_progress_checks_durable_output(tmp_path):
    _, p = example(tmp_path)
    pin = "b" * 64
    assert farm.summary(p, pin, tmp_path)["complete"] == 0
    root = tmp_path / p["name"] / "model-a"
    step = root / "steps" / "step-00001"
    step.mkdir(parents=True)
    port.write_json(step / "checkpoint.json", dict(completed=1, binding="experiment"))
    info = dict(
        plan=pin, commit=p["commit"], job=p["tasks"][0]["sha256"], task_index="0", target=1,
        status="complete", checkpoint=1, completed=1, binding="experiment",
    )
    port.write_json(root / "status.json", info)
    r = farm.summary(p, pin, tmp_path)
    assert (r["complete"], r["durable_updates"], r["total_updates"]) == (1, 1, 3)
    with pytest.raises(ValueError):
        farm.summary(p, "c" * 64, tmp_path)
    port.write_json(root / "status.json", dict(info, checkpoint=0))
    with pytest.raises(ValueError):
        farm.summary(p, pin, tmp_path)


def test_changed_manifest_and_orphan_input_rejected(tmp_path):
    example(tmp_path)
    with pytest.raises(ValueError):
        farm.task(tmp_path, "../run=fit", "dataset")
    (tmp_path / "fit" / "manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest"):
        farm.task(tmp_path, "run=fit", "dataset")

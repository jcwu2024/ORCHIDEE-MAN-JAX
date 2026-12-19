import json

import numpy as np
import pytest

from research.monthly_coarse_graining.delivery_capture import sha
from research.monthly_coarse_graining.live_plans import plan


def test_plan_records_all_final_weights_in_fixed_order_and_checks_digest(tmp_path):
    info = dict(
        seeds=[17, 41, 83],
        arm="direct",
        fit_days=[84, 7],
        block_days=7,
        daily=400,
        updates=360,
        budget_cpu_s=12,
        starts={},
        trials={},
        columns=["x"] * 7 + ["cpu_s"],
    )
    for seed in info["seeds"]:
        base = f"direct_{seed}"
        info["starts"][base] = dict(checkpoint="not exported")
        for label in "CAB":
            name = base + "_" + label
            path = tmp_path / (name + ".npz")
            path.write_bytes(name.encode())
            trace = tmp_path / (name + "_trace.npy")
            np.save(trace, np.zeros((360, 8)))
            info["trials"][name] = dict(
                trace=sha(trace.read_bytes()),
                final=sha(path.read_bytes()),
                seed=seed,
                group=label,
                updates=360,
                first=[0] * 7,
                last=[0] * 7,
                failed_at=None,
            )
    (tmp_path / "run.json").write_text(json.dumps(info), encoding="utf8")
    full = plan(tmp_path, "direct")
    assert [q["name"] for q in full["trials"]] == [f"direct_{s}_{g}" for s in info["seeds"] for g in "ABC"]
    assert plan(tmp_path, "direct", first_seed=True)["trials"] == full["trials"][:3]
    raw = (tmp_path / "run.json").read_bytes()
    unfinished = dict(info)
    unfinished["trials"] = {k: t for k, t in info["trials"].items() if t["seed"] == 17}
    (tmp_path / "run.json").write_text(json.dumps(unfinished), encoding="utf8")
    partial = plan(tmp_path, "direct", first_seed=True)
    assert sha(partial["fit_snapshot"].encode()) == partial["fit_snapshot_sha256"]
    assert partial["trials"] == full["trials"][:3]
    (tmp_path / "run.json").write_bytes(raw)
    with pytest.raises(ValueError, match="architecture"):
        plan(tmp_path, "feedback")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="direct_83_B"):
        plan(tmp_path, "direct")

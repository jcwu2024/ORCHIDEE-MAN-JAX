"""Local immutable execution overlay and exact scalar admission; no deployment/job.

Run only after focused checks. Creates one Git object/ref and detached checkout;
does not stage, commit or switch the research branch. No scientific module import.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
BASE = "bae03d9ef78726f00987737cdc58eac705a922ae"
SCIENCE = "75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba"
REF = "codex/global-cpu48-independent-20261016"
PROJECT = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX"
REMOTE_CODE = PROJECT + "/runtime/worktrees/global-throughput-cpu48-independent-20261016"
LOCAL_CODE = Path("E:/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput-cpu48-independent-20261016")
OVERLAY = ["scripts/dev/benchmark_global_server_cpu.py",
           "scripts/dev/benchmark_global_cpu48_independent.py",
           "scripts/dev/global_cpu48_protocol.py",
           "scripts/hpc/slurm_global_cpu48_independent.sh",
           "tests/test_global_cpu48_protocol.py", "tests/test_global_cpu48_resources.py"]


def git(*args, env=None, binary=False):
    return subprocess.check_output(["git", *args], cwd=ROOT, env=env,
                                   text=not binary).strip() if not binary else subprocess.check_output(["git", *args], cwd=ROOT, env=env)


def main():
    assert git("rev-parse", "--show-toplevel").replace("\\", "/") == str(ROOT).replace("\\", "/")
    assert git("branch", "--show-current") == "research/global-throughput"
    assert git("rev-parse", f"{BASE}:jax_orchidee") == SCIENCE
    assert all((ROOT / path).is_file() for path in OVERLAY)
    assert not LOCAL_CODE.exists(), "local immutable candidate must be new"
    assert not (OUT / "scalar-admission.json").exists()
    with tempfile.TemporaryDirectory(prefix="orchjax-cpu48-pin-") as temporary:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / "index"))
        git("read-tree", BASE, env=env)
        for path in OVERLAY:
            oid = git("hash-object", "-w", "--path=" + path, path)
            git("update-index", "--add", "--cacheinfo", "100644", oid, path, env=env)
        tree = git("write-tree", env=env)
        commit = git("commit-tree", tree, "-p", BASE, "-m",
                     "Prepare bounded CPU48 independent scalar execution overlay; no execution authorization")
    assert git("rev-parse", f"{commit}:jax_orchidee") == SCIENCE
    assert git("rev-parse", f"{commit}:configs") == git("rev-parse", f"{BASE}:configs")
    changed = git("diff-tree", "--no-commit-id", "--name-only", "-r", BASE, commit).splitlines()
    assert set(changed) == set(OVERLAY), changed
    git("update-ref", "refs/heads/" + REF, commit, "0" * 40)
    git("worktree", "add", "--detach", str(LOCAL_CODE), commit)
    assert subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=LOCAL_CODE, text=True) == ""
    spec = importlib.util.spec_from_file_location("pin_package", LOCAL_CODE / "jax_orchidee/__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "jax" not in sys.modules
    sys.path.insert(0, str(ROOT))
    from scripts.dev.global_server_reference import bind_cpu_reference_admission
    old = json.loads((ROOT / "outputs/research/global_throughput/cpu-scalar-pool-telemetry-fix-20261015/v3/scalar-admission.json").read_text())
    candidate = dict(old["candidate_identity"], execution_commit=commit, execution_code_dir=REMOTE_CODE, job_id=None)
    receipt = ROOT / "outputs/research/global_throughput/cpu48-b64-preparation-v4-20261014/scalar-audit/scalar-audit-receipt-v3.json"
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert receipt_sha == "cb1331edb7094e74ec1814c6813a0eee218c58ea4e89f1c0c1f630e981479431"
    admission = bind_cpu_reference_admission(receipt, OUT / "scalar-admission.json", candidate,
                                            expected_receipt_sha256=receipt_sha)
    record = {"schema": "cpu48-independent-local-preparation-pin-v1", "status": "prepared_no_execution_authorization",
        "source_research_commit": git("rev-parse", "HEAD"), "base_execution_commit": BASE,
        "execution_commit": commit, "execution_ref": REF, "execution_tree": tree,
        "local_checkout": str(LOCAL_CODE), "remote_checkout": REMOTE_CODE,
        "science_tree_oid": SCIENCE, "configs_tree_unchanged": True,
        "overlay_paths": OVERLAY, "changed_paths": changed,
        "git_blob_sha256": {path: hashlib.sha256(git("show", f"{commit}:{path}", binary=True)).hexdigest() for path in OVERLAY},
        "actual_package_file": module.__file__, "JAX_imported": "jax" in sys.modules,
        "scalar_admission": admission, "remote_admission_path": PROJECT + "/runtime/outputs/research/global_throughput/cpu48-preparation-20261016/scalar-admission.json",
        "no_remote_deployment": True, "no_jobs": True, "no_model_execution_or_compile": True,
        "resources": {"partition": "cnall", "nodes": 12, "tasks": 12, "cpus_per_task": 4,
                      "parent_cpus": 48, "gpus": 0, "wall_seconds": 5400, "worst_core_hours": 72,
                      "unverified_CNY_at_005_007": [3.60, 5.04]}, "scientific_acceptance": False}
    (OUT / "execution-code-pin.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"execution_commit": commit, "admission_sha256": admission["sha256"], "science_tree_oid": SCIENCE}))


if __name__ == "__main__":
    main()

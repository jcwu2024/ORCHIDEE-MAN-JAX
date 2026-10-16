"""Seal a minimal old-science CPU48 candidate and admission; no remote/job/model."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
BASE = "2b44546da83ebdda11c2f0071744b22e14d028d3"
SCIENCE = "75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba"
RESEARCH_SCIENCE = "62e90547ee8eadab387713397bb111c399c81b6c"
CONFIGS = "bbfdd1648f1378daec29ddf0dc3e055c057a95d3"
REF = "codex/global-cpu48-startup-fix-20261017"
LOCAL = ROOT.parent / "global-throughput-cpu48-startup-fix-20261017"
PROJECT = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX"
REMOTE = PROJECT + "/runtime/worktrees/global-throughput-cpu48-startup-fix-20261017"
PATHS = ["scripts/hpc/slurm_global_cpu48_independent.sh", "scripts/dev/global_cpu48_protocol.py",
         "scripts/dev/benchmark_global_cpu48_independent.py", "tests/test_global_cpu48_resources.py",
         "tests/unit/test_global_cpu48_startup.py", "tests/unit/test_global_cpu48_entry_startup.py"]


def git(*args, env=None, binary=False, cwd=ROOT):
    result = subprocess.check_output(["git", *args], cwd=cwd, env=env)
    return result if binary else result.decode("utf-8").strip()


def main():
    assert git("branch", "--show-current") == "research/global-throughput"
    assert git("rev-parse", "HEAD:jax_orchidee") == RESEARCH_SCIENCE
    assert git("rev-parse", f"{BASE}:jax_orchidee") == SCIENCE
    assert git("rev-parse", "HEAD:configs") == git("rev-parse", f"{BASE}:configs") == CONFIGS
    assert git("rev-parse", "refs/heads/codex/global-cpu48-independent-20261016") == BASE
    assert not LOCAL.exists() and not (OUT / "scalar-admission.json").exists()
    with tempfile.TemporaryDirectory(prefix="cpu48-fix-index-") as temporary:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / "index"))
        git("read-tree", BASE, env=env)
        for path in PATHS:
            oid = git("hash-object", "-w", "--path=" + path, path)
            git("update-index", "--add", "--cacheinfo", "100644", oid, path, env=env)
        tree = git("write-tree", env=env)
        commit = git("commit-tree", tree, "-p", BASE, "-m", "Fix CPU48 allocation startup admission; preparation only, no execution grant")
    changed = git("diff-tree", "--no-commit-id", "--name-only", "-r", BASE, commit).splitlines()
    assert set(changed) == set(PATHS), changed
    assert git("rev-parse", f"{commit}:jax_orchidee") == SCIENCE
    assert git("rev-parse", f"{commit}:configs") == CONFIGS
    git("update-ref", "refs/heads/" + REF, commit, "0" * 40)
    # Independent clone: no extra managed worktree or dependency on shared loose objects.
    git("clone", "--no-hardlinks", "--single-branch", "--branch", REF, str(ROOT), str(LOCAL))
    git("checkout", "--detach", commit, cwd=LOCAL)
    assert not git("status", "--porcelain", "--untracked-files=all", cwd=LOCAL)
    assert not (LOCAL / ".git/objects/info/alternates").exists()
    spec = importlib.util.spec_from_file_location("cpu48_candidate_package", LOCAL / "jax_orchidee/__init__.py")
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    assert "jax" not in sys.modules
    sys.path.insert(0, str(LOCAL))
    from scripts.dev.global_source_compatibility import source_identity
    identity = source_identity(LOCAL)
    sys.path.insert(0, str(ROOT))
    from scripts.dev.global_server_reference import bind_cpu_reference_admission
    old = json.loads((ROOT / "outputs/research/global_throughput/cpu48-preparation-20261016/scalar-admission.json").read_text(encoding="utf-8"))
    candidate = dict(old["candidate_identity"], execution_commit=commit, execution_code_dir=REMOTE, job_id=None)
    assert identity["science_sha256"] == candidate["certified_science_sha256"]
    assert identity["actual_science_source_sha256"] == candidate["actual_science_source_sha256"]
    receipt = ROOT / "outputs/research/global_throughput/cpu48-b64-preparation-v4-20261014/scalar-audit/scalar-audit-receipt-v3.json"
    admission = bind_cpu_reference_admission(receipt, OUT / "scalar-admission.json", candidate,
        expected_receipt_sha256="cb1331edb7094e74ec1814c6813a0eee218c58ea4e89f1c0c1f630e981479431")
    remote_admission = PROJECT + "/runtime/outputs/research/global_throughput/cpu48-startup-fix-20261017/scalar-admission.json"
    proposal = f'''#!/bin/bash
# PREPARATION ONLY: pending supervisor acceptance and a NEW exact paid grant.
# No submission is authorized. Old job15916204 grant stays CLOSED1/0.
set -euo pipefail
for sbatch_variable_name in "${{!SBATCH_@}}"; do unset "$sbatch_variable_name"; done
PROJECT={PROJECT}
export CODE_DIR={REMOTE}
export EXPECTED_EXECUTION_COMMIT={commit}
export CPU_REFERENCE_ADMISSION_RECORD={remote_admission}
export EXPECTED_CPU_REFERENCE_ADMISSION_SHA256={admission['sha256']}
# Native Git1.8 compatible: no runtime Git adapter or PATH prefix needed.
# cnall automatic12nodes x1rank x4CPU=48; GPU0,90min,nonexclusive,no-mem,no-requeue.
# Worst72allocated-core-hours; unverified CNY3.60/5.04 at0.05/0.07.
submission=(/rmprog/slurm/v22.05.7/bin/sbatch -p cnall -N12 -n12
  --ntasks-per-node=1 -c4 -t01:30:00 --no-requeue --chdir="$PROJECT"
  "$CODE_DIR/scripts/hpc/slurm_global_cpu48_independent.sh")
if [[ ${{1:-}} == --dry-run && $# -eq 1 ]]; then
  printf 'remaining_sbatch_variables=%s\\n' "${{!SBATCH_@}}"
  printf 'sbatch_command='; printf '%q ' "${{submission[@]}}"; printf '\\n'
  exit 0
fi
[[ $# -eq 0 ]] || {{ echo 'usage: proposal [--dry-run]' >&2; exit 2; }}
"${{submission[@]}}"
'''
    (OUT / "PROPOSED_CPU48_STARTUP_FIXED.sh").write_text(proposal, encoding="utf-8", newline="\n")
    record = {"schema": "cpu48-startup-fixed-local-candidate-v1", "status": "prepared_pending_supervisor_acceptance_no_submission_grant",
        "research_source_HEAD": git("rev-parse", "HEAD"), "research_science_tree": RESEARCH_SCIENCE,
        "old_execution_pin_unchanged": BASE, "execution_base": BASE, "execution_pin": commit,
        "execution_ref": REF, "execution_tree": tree, "execution_science_tree": SCIENCE, "configs_tree": CONFIGS,
        "changed_paths_from_old_pin": changed, "local_clone": str(LOCAL), "local_clone_clean": True,
        "independent_clone_no_alternates": True, "remote_checkout_proposed_only": REMOTE,
        "source_identity": identity, "actual_package_file": package.__file__, "JAX_imported": False,
        "scalar_admission": admission, "remote_admission_proposed_only": remote_admission,
        "proposal_sha256": hashlib.sha256((OUT / "PROPOSED_CPU48_STARTUP_FIXED.sh").read_bytes()).hexdigest(),
        "source_blob_sha256": {path: hashlib.sha256(git("show", f"{commit}:{path}", binary=True)).hexdigest() for path in PATHS},
        "no_sbatch_no_candidate_remote_deployment_no_model_compile": True, "scientific_acceptance": False,
        "resources": {"partition": "cnall", "nodes": 12, "tasks_per_node": 1, "cpus_per_task": 4,
                      "allocated_billing_CPUs": 48, "GPUs": 0, "wall_seconds": 5400, "exclusive": False,
                      "mem_request": None, "requeue": False, "worst_core_hours": 72, "unverified_CNY_005_007": [3.60, 5.04]}}
    (OUT / "execution-code-pin.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"execution_pin": commit, "admission_sha256": admission["sha256"], "execution_science_tree": SCIENCE}))


if __name__ == "__main__":
    main()

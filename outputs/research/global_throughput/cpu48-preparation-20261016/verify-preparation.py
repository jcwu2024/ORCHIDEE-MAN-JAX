"""Static and actual Bash-expansion receipts only; no jobs/JAX/model execution."""
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
BASH = "C:/Program Files/Git/bin/bash.exe"


def run(command, *, cwd=ROOT, env=None):
    result = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True)
    if result.returncode:
        raise AssertionError({"command": command, "code": result.returncode, "stderr": result.stderr, "stdout": result.stdout})
    return result.stdout


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_proposal():
    proposal = OUT / "PROPOSED_CPU48_INDEPENDENT.sh"
    run([BASH, "-n", str(proposal)])
    env = dict(os.environ, SBATCH_NODELIST="forbidden-node", SBATCH_EXCLUDE="all-nodes",
               SBATCH_GRES="gpu:8", SBATCH_EXCLUSIVE="yes", SBATCH_TIME="10:00:00",
               SBATCH_CPUS_PER_TASK="56", SBATCH_PARTITION="gnall")
    stdout = run([BASH, str(proposal), "--dry-run"], env=env)
    assert "remaining_sbatch_variables=\n" in stdout
    command = shlex.split(next(line.split("=", 1)[1] for line in stdout.splitlines() if line.startswith("sbatch_command=")))
    assert command[1:-1] == ["-p", "cnall", "-N12", "-n12", "--ntasks-per-node=1",
                              "-c4", "-t01:30:00", "--no-requeue",
                              "--chdir=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX"]
    assert command[-1].endswith("/global-throughput-cpu48-independent-20261016/scripts/hpc/slurm_global_cpu48_independent.sh")
    (OUT / "proposal-dry-run.txt").write_text(stdout, encoding="utf-8", newline="\n")
    return {"status": "PASS", "sbatch_called": False,
            "inherited_SBATCH_override_variables_cleared": True,
            "actual_argument_expansion": command, "proposal_sha256": sha(proposal)}


def main():
    pin = json.loads((OUT / "execution-code-pin.json").read_text(encoding="utf-8"))
    local, remote = Path(pin["local_checkout"]), pin["remote_checkout"]
    commit = pin["execution_commit"]
    assert run(["git", "rev-parse", "HEAD"], cwd=local).strip() == commit
    assert not run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=local)
    assert run(["git", "rev-parse", "HEAD:jax_orchidee"], cwd=local).strip() == pin["science_tree_oid"]
    for path in pin["overlay_paths"]:
        blob = run(["git", "hash-object", "--path=" + path, path]).strip()
        assert blob == run(["git", "rev-parse", commit + ":" + path]).strip(), path
        if path.endswith(".py"):
            ast.parse((local / path).read_text(encoding="utf-8"))
    package = json.loads(run([sys.executable, "-B", "-X", "utf8", "-c",
        "import json,sys,jax_orchidee; print(json.dumps({'file':jax_orchidee.__file__,'JAX_imported':'jax' in sys.modules})); assert 'jax' not in sys.modules"], cwd=local))
    assert Path(package["file"]).is_relative_to(local) and package["JAX_imported"] is False
    launcher = local / "scripts/hpc/slurm_global_cpu48_independent.sh"
    proposal = OUT / "PROPOSED_CPU48_INDEPENDENT.sh"
    run([BASH, "-n", str(launcher)])
    run([BASH, "-n", str(proposal)])
    env = dict(os.environ, CODE_DIR=remote, EXPECTED_EXECUTION_COMMIT=commit,
        CPU_REFERENCE_ADMISSION_RECORD=pin["remote_admission_path"],
        EXPECTED_CPU_REFERENCE_ADMISSION_SHA256=pin["scalar_admission"]["sha256"], PYTHONDONTWRITEBYTECODE="1")
    stdout = run([BASH, str(launcher), "--dry-run"], env=env)
    (OUT / "launcher-dry-run.txt").write_text(stdout, encoding="utf-8", newline="\n")
    command = shlex.split(next(line.split(" command=", 1)[1] for line in stdout.splitlines() if " command=" in line))
    for expected in ("--nodes=12", "--ntasks=12", "--ntasks-per-node=1", "--cpus-per-task=4",
                     "--cpu-bind=cores", "--kill-on-bad-exit=1", "--wait=20"):
        assert expected in command
    assert "--exclusive" not in command and not any(item.startswith("--mem") for item in command)
    assert remote + "/scripts/dev/benchmark_global_cpu48_independent.py" in command
    for key, value in (("--expected-cpu-reference-admission-sha256", pin["scalar_admission"]["sha256"]),
                       ("--cpu-reference-admission-record", pin["remote_admission_path"]),
                       ("--startup-global-deadline-seconds", "3600")):
        assert command[command.index(key) + 1] == value
    entry = local / "scripts/dev/benchmark_global_cpu48_independent.py"
    start = command.index(remote + "/scripts/dev/benchmark_global_cpu48_independent.py") + 1
    dry = json.loads(run([sys.executable, "-B", "-X", "utf8", str(entry), *command[start:], "--dry-run"], env=env, cwd=local))
    assert dry["model_execution"] is False and dry["JAX_imported"] is False
    assert dry["tasks"] == 2048 and dry["lane_days"] == 28672 and dry["total_CPUs"] == 48
    assert dry["worker_task_counts"] == [43] * 32 + [42] * 16
    (OUT / "entry-dry-run.json").write_text(json.dumps(dry, indent=2) + "\n", encoding="utf-8")
    tests = (OUT / "protocol-tests.txt").read_text(encoding="utf-8")
    assert "Ran 28 tests" in tests and "OK" in tests
    run(["git", "diff", "--check"])
    record = {"schema": "cpu48-independent-preparation-verification-v1", "status": "PASS",
        "execution_commit": commit, "science_tree_oid": pin["science_tree_oid"],
        "package_import": package, "immutable_checkout_clean": True, "current_overlay_blobs_match_pin": True,
        "focused_stdlib_tests": {"count": 28, "status": "PASS", "log": "protocol-tests.txt",
            "sha256": sha(OUT / "protocol-tests.txt"),
            "command": "C:/Users/admin/.conda/envs/ORCJAX/python.exe -B -X utf8 -m unittest discover -s tests -p test_global_cpu48_*.py -v",
            "scope": "synthetic task/rank/topology/full-shard fixtures, including owner/duplicate claim and close-failure noncompletion; no physical JAX acceptance"},
        "AST": "PASS five overlay Python sources/tests; sixth overlay path is shell", "bash_syntax": "PASS pinned launcher and proposal",
        "actual_bash_argument_expansion": "PASS pinned launcher --dry-run; command parsed and exact resource/admission/startup arguments checked",
        "entry_stdlib_dry_run": "PASS pinned entry using actual Bash-expanded args; JAX_imported=false",
        "proposal_sha256": sha(proposal), "admission_sha256": pin["scalar_admission"]["sha256"],
        "review": {"path": "implementation-review.md", "open_findings": 0, "closed_P2": 2},
        "additional_comparison_guards": "per-task/shard/hash-chunk and post-flush checks keep RSS/host guard active outside timed measurement",
        "reused_checks": ["81 interface", "18 launcher", "14 startup", "n32 completed strict/reset/760 evidence"],
        "not_executed": ["Slurm paid/free submission", "remote deployment", "model/JAX lower/compile/toy compile", "GPU or n32 rerun", "cache hit/PSS/48worker capacity validation"],
        "scientific_acceptance": False}
    record["proposal_check"] = verify_proposal()
    (OUT / "verification.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "pin": commit, "tests": 28, "proposal_sha256": record["proposal_sha256"]}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--proposal-only"]:
        path = OUT / "verification.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["proposal_check"] = verify_proposal()
        record["proposal_sha256"] = record["proposal_check"]["proposal_sha256"]
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(record["proposal_check"]))
    else:
        main()

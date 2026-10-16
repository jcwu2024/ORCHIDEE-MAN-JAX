"""Actual Bash proposal/launcher dry-run only; never invoke sbatch or srun."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
PROPOSAL = OUT / "PROPOSED_CPU48_STARTUP_FIXED.sh"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "test01"]


def main():
    pin = json.loads((OUT / "execution-code-pin.json").read_text(encoding="utf-8"))
    bash = "C:/Program Files/Git/bin/bash.exe"
    conflicts = {"SBATCH_NODELIST": "forbidden-node", "SBATCH_EXCLUDE": "ALL", "SBATCH_NODES": "999",
                 "SBATCH_CPUS_PER_TASK": "672", "SBATCH_TIMELIMIT": "9-00:00:00", "SBATCH_EXCLUSIVE": "1"}
    env = {**os.environ, **conflicts, "CODE_DIR": pin["remote_checkout_proposed_only"],
           "EXPECTED_EXECUTION_COMMIT": pin["execution_pin"], "CPU_REFERENCE_ADMISSION_RECORD": pin["remote_admission_proposed_only"],
           "EXPECTED_CPU_REFERENCE_ADMISSION_SHA256": pin["scalar_admission"]["sha256"]}
    local = subprocess.run([bash, str(PROPOSAL), "--dry-run"], env=env, capture_output=True, text=True, timeout=20)
    launcher = subprocess.run([bash, str(Path(pin["local_clone"]) / "scripts/hpc/slurm_global_cpu48_independent.sh"), "--dry-run"],
                              env=env, capture_output=True, text=True, timeout=20)
    assert local.returncode == launcher.returncode == 0, (local.stderr, launcher.stderr)
    assert local.stdout.startswith("remaining_sbatch_variables=\nsbatch_command=")
    assert all(value not in local.stdout for value in ("forbidden-node", "ALL", "-N999", "-c672", "9-00:00:00", "--exclusive"))
    assert "--nodes=12 --ntasks=12 --ntasks-per-node=1 --cpus-per-task=4" in launcher.stdout
    remote_root = json.loads((OUT / "remote-fixture-receipt.json").read_text())["remote_directory"]
    assert remote_root.startswith("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu48-startup-fix-20261017/mechanism-")
    target = remote_root + "/proposal.sh"
    subprocess.run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", str(PROPOSAL), "test01:" + target], capture_output=True, check=True, timeout=55)
    script = f'''set -euo pipefail
case "$(hostname)" in test01|ibtest01) ;; *) exit 2;; esac
export SBATCH_NODELIST=forbidden-node SBATCH_EXCLUDE=ALL SBATCH_NODES=999 SBATCH_CPUS_PER_TASK=672 SBATCH_TIMELIMIT=9-00:00:00 SBATCH_EXCLUSIVE=1
exec /bin/bash '{target}' --dry-run
'''
    remote = subprocess.run([*SSH, "bash", "-s"], input=script.encode(), capture_output=True, timeout=55)
    assert remote.returncode == 0, remote.stderr.decode(errors="replace")
    assert remote.stdout.decode() == local.stdout
    report = {"schema": "cpu48-proposal-actual-bash-expansion-v1", "status": "PASS", "no_sbatch_srun_model_or_candidate_deployment": True,
              "proposal_sha256": hashlib.sha256(PROPOSAL.read_bytes()).hexdigest(), "inherited_SBATCH_fixture": conflicts,
              "local_proposal": {"exit": local.returncode, "stdout": local.stdout, "stderr": local.stderr},
              "local_pinned_launcher": {"exit": launcher.returncode, "stdout": launcher.stdout, "stderr": launcher.stderr},
              "test01_proposal": {"exit": remote.returncode, "stdout": remote.stdout.decode(), "stderr": remote.stderr.decode(),
                                  "remote_path": target, "Bash_version_evidence": "remote-fixture-receipt.json: actual4.2.46"}}
    (OUT / "proposal-expansion.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "local_and_test01_Bash_actual_expansion_identical": True, "no_sbatch": True}))


if __name__ == "__main__":
    main()

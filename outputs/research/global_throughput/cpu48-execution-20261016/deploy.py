"""Deploy exact approved objects and verify runtime-only Git adapter; no jobs."""
import hashlib
import json
from pathlib import Path
from remote_ops import OUT, remote, copy

ROOT = OUT.parents[3]
PREP = ROOT / "outputs/research/global_throughput/cpu48-preparation-20261016"
PROJECT = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX"
REMOTE_OUT = PROJECT + "/runtime/outputs/research/global_throughput/cpu48-execution-20261016"
REMOTE_PREP = PROJECT + "/runtime/outputs/research/global_throughput/cpu48-preparation-20261016"
CODE = PROJECT + "/runtime/worktrees/global-throughput-cpu48-independent-20261016"
COMMIT = "2b44546da83ebdda11c2f0071744b22e14d028d3"
BUNDLE = "global-cpu48-preparation-f0cae91.bundle"


def main():
    assert (PREP / BUNDLE).stat().st_size == 6665131
    for name, expected in [("PROPOSED_CPU48_INDEPENDENT.sh", "9efd4ac017a892b8392fb060fe11a8e7b769a83796aa54644c03efae3b993775"),
                           ("scalar-admission.json", "f729c04c00be5aeb6e0cf49d27b5e571972fb5b45644e1ea6fd2b846bf0762b5")]:
        assert hashlib.sha256((PREP / name).read_bytes()).hexdigest() == expected
    remote(f'''set -euo pipefail
test -d '{PROJECT}/runtime'
test ! -e '{CODE}'
test ! -e '{REMOTE_OUT}'
mkdir '{REMOTE_OUT}'
mkdir '{REMOTE_OUT}/compat-bin'
mkdir -p '{REMOTE_PREP}'
test ! -e '{REMOTE_PREP}/scalar-admission.json'
test ! -e '{REMOTE_PREP}/PROPOSED_CPU48_INDEPENDENT.sh'
date -u +%FT%TZ > '{REMOTE_OUT}/deployment-start-utc.txt'
''', "deployment-path-claim")
    copy(PREP / BUNDLE, REMOTE_OUT + "/" + BUNDLE)
    copy(PREP / "scalar-admission.json", REMOTE_PREP + "/scalar-admission.json")
    copy(PREP / "PROPOSED_CPU48_INDEPENDENT.sh", REMOTE_PREP + "/PROPOSED_CPU48_INDEPENDENT.sh")
    copy(OUT / "git-compat", REMOTE_OUT + "/compat-bin/git")
    copy(OUT / "authorization-ledger.json", REMOTE_OUT + "/authorization-ledger.json")
    stdout, _, _ = remote(f'''set -euo pipefail
cd '{REMOTE_OUT}'
printf '%s  %s\n' '72ab8c4f6beb0073f4a70a074534214c91aa87ef02f05ac37484aa9ee0c90805' '{BUNDLE}' | sha256sum -c -
printf '%s  %s\n' 'f729c04c00be5aeb6e0cf49d27b5e571972fb5b45644e1ea6fd2b846bf0762b5' '{REMOTE_PREP}/scalar-admission.json' | sha256sum -c -
printf '%s  %s\n' '9efd4ac017a892b8392fb060fe11a8e7b769a83796aa54644c03efae3b993775' '{REMOTE_PREP}/PROPOSED_CPU48_INDEPENDENT.sh' | sha256sum -c -
/usr/bin/git clone --branch codex/global-cpu48-independent-20261016 '{REMOTE_OUT}/{BUNDLE}' '{CODE}'
chmod 700 '{REMOTE_OUT}/compat-bin/git'
export PATH='{REMOTE_OUT}/compat-bin':"$PATH"
printf 'compat_git_sha256='; sha256sum '{REMOTE_OUT}/compat-bin/git'
printf 'compat_path=%s\n' "$PATH"
git --version
actual=$(git -C '{CODE}' rev-parse HEAD)
direct=$(cd '{CODE}' && /usr/bin/git rev-parse HEAD)
[[ $actual == $direct && $actual == '{COMMIT}' ]]
actual_status=$(git -C '{CODE}' status --porcelain --untracked-files=all)
direct_status=$(cd '{CODE}' && /usr/bin/git status --porcelain --untracked-files=all)
[[ $actual_status == "$direct_status" && -z $actual_status ]]
tree=$(cd '{CODE}' && /usr/bin/git rev-parse HEAD:jax_orchidee)
[[ $tree == 75d8b1e9ccc9ef55d25344c66ad88d3742b3b3ba ]]
printf 'head_equal=%s\nstatus_equal_clean=true\nscience_tree=%s\n' "$actual" "$tree"
bash -n '{CODE}/scripts/hpc/slurm_global_cpu48_independent.sh'
bash -n '{REMOTE_PREP}/PROPOSED_CPU48_INDEPENDENT.sh'
bash '{REMOTE_PREP}/PROPOSED_CPU48_INDEPENDENT.sh' --dry-run
export CODE_DIR='{CODE}' EXPECTED_EXECUTION_COMMIT='{COMMIT}'
export CPU_REFERENCE_ADMISSION_RECORD='{REMOTE_PREP}/scalar-admission.json'
export EXPECTED_CPU_REFERENCE_ADMISSION_SHA256=f729c04c00be5aeb6e0cf49d27b5e571972fb5b45644e1ea6fd2b846bf0762b5
bash '{CODE}/scripts/hpc/slurm_global_cpu48_independent.sh' --dry-run
printf 'remote_utc='; date -u +%FT%TZ
''', "deployment-and-target-shell-verification")
    record = {"schema": "cpu48-exact-deployment-v1", "status": "PASS", "execution_commit": COMMIT,
        "remote_code": CODE, "remote_output": REMOTE_OUT, "remote_proposal": REMOTE_PREP + "/PROPOSED_CPU48_INDEPENDENT.sh",
        "runtime_git_adapter_sha256": hashlib.sha256((OUT / "git-compat").read_bytes()).hexdigest(),
        "PATH_prefix": REMOTE_OUT + "/compat-bin", "Git_version": "real /usr/bin/git1.8.3.1; no fabricated version/output",
        "direct_vs_compat_HEAD_status": "equal; clean", "shared_mirror_environment_old_trees_modified": False,
        "new_model_preflight_or_jobs": False, "target_shell_actual_dry_run": "PASS original approved proposal and pinned launcher; no sbatch"}
    (OUT / "deployment-receipt.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(stdout)


if __name__ == "__main__":
    main()

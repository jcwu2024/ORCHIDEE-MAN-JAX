"""Authorized no-job/no-model launcher fixture on test01, never login compute."""
import datetime
import json
from pathlib import Path
import subprocess
import uuid

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
BASE = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu48-startup-fix-20261017"
REMOTE = BASE + "/mechanism-" + datetime.datetime.now(datetime.timezone.utc).strftime("%H%M%S") + "-" + uuid.uuid4().hex[:8]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "test01"]
SCP = ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12"]


def remote(script, timeout=55):
    return subprocess.run([*SSH, "bash", "-s"], input=script.encode(), capture_output=True, timeout=timeout)


def main():
    assert REMOTE.startswith(BASE + "/mechanism-")
    setup = remote(f'''set -euo pipefail
case "$(hostname)" in test01|ibtest01) ;; *) echo 'not authorized test01 hostname' >&2; exit 2;; esac
test -x /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/.venvs/orcjax_cpu/bin/python
test ! -e '{REMOTE}'
mkdir -p '{REMOTE}/fixtures' '{REMOTE}/scratch'
hostname
/bin/bash --version
/usr/bin/git --version
''')
    (OUT / "remote-fixture-setup.txt").write_bytes(setup.stdout + b"\nSTDERR:\n" + setup.stderr)
    assert setup.returncode == 0, setup.stderr.decode(errors="replace")
    files = {ROOT / "scripts/hpc/slurm_global_cpu48_independent.sh": "launcher.sh",
             ROOT / "tests/unit/test_global_cpu48_startup.py": "startup-test.py"}
    for name in ("scontrol-one-line.txt", "initial-scontrol.txt"):
        files[ROOT / "outputs/research/global_throughput/cpu48-execution-20261016/terminal-15916204" / name] = "fixtures/" + name
    for local, relative in files.items():
        subprocess.run([*SCP, str(local), "test01:" + REMOTE + "/" + relative], capture_output=True, check=True, timeout=55)
    result = remote(f'''set -euo pipefail
case "$(hostname)" in test01|ibtest01) ;; *) exit 2;; esac
cd '{REMOTE}'
export PYTHONDONTWRITEBYTECODE=1
exec /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/.venvs/orcjax_cpu/bin/python -B startup-test.py \\
  --bash /bin/bash --launcher '{REMOTE}/launcher.sh' --fixtures '{REMOTE}/fixtures' \\
  --scratch-root '{REMOTE}/scratch' --report-json '{REMOTE}/launcher-remote.json'
''', timeout=180)
    (OUT / "launcher-remote.txt").write_bytes(result.stdout + b"\nSTDERR:\n" + result.stderr)
    subprocess.run([*SCP, "test01:" + REMOTE + "/launcher-remote.json", str(OUT / "launcher-remote.json")], capture_output=True, check=True, timeout=55)
    report = json.loads((OUT / "launcher-remote.json").read_text(encoding="utf-8"))
    receipt = {"remote_directory": REMOTE, "command": SSH + ["bash", "-s"], "returncode": result.returncode,
               "node": report["runtime_versions"]["hostname"], "versions": report["runtime_versions"],
               "case_count": report["case_count"], "passed": report["passed"],
               "no_sbatch_model_JAX_or_old_execution_tree_changes": True}
    (OUT / "remote-fixture-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    assert result.returncode == 0 and report["passed"] and not report["JAX_imported"]
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

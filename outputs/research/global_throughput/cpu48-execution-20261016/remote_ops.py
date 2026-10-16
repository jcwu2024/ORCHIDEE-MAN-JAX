"""Bounded SSH/SCP transport; bytes stdin avoids Windows CRLF translation."""
from pathlib import Path
import json
import subprocess

OUT = Path(__file__).resolve().parent
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "cln01"]


def remote(script, label, timeout=55, check=True):
    result = subprocess.run([*SSH, "bash", "-s"], input=script.encode("utf-8"),
                            capture_output=True, timeout=timeout)
    stdout, stderr = result.stdout.decode("utf-8", "replace"), result.stderr.decode("utf-8", "replace")
    (OUT / (label + ".txt")).write_text(stdout + "\nSTDERR:\n" + stderr, encoding="utf-8")
    (OUT / (label + "-result.json")).write_text(json.dumps({"returncode": result.returncode,
        "command": [*SSH, "bash", "-s"], "stdout_file": label + ".txt"}, indent=2) + "\n", encoding="utf-8")
    if check and result.returncode:
        raise RuntimeError(f"{label}: SSH shell returned{result.returncode}; inspect saved stdout/stderr")
    return stdout, stderr, result.returncode


def copy(local, remote_path, timeout=55):
    assert remote_path.startswith("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/")
    result = subprocess.run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
                             str(local), "cln01:" + remote_path], capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace"))


if __name__ == "__main__":
    raise SystemExit("Import from a saved per-stage script; no implicit remote action.")

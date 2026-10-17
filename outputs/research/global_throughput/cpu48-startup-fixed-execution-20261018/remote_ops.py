"""Bounded byte-preserving SSH/SCP for this authorized single execution."""
import json
from pathlib import Path
import subprocess

OUT = Path(__file__).resolve().parent
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "cln01"]
REMOTE_OUT = "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu48-startup-fixed-execution-20261018"


def remote(script, label, *, timeout=55, check=True):
    result = subprocess.run([*SSH, "bash", "-s"], input=script.encode("utf-8"), capture_output=True, timeout=timeout)
    stdout, stderr = result.stdout.decode("utf-8", "replace"), result.stderr.decode("utf-8", "replace")
    (OUT / (label + ".txt")).write_text(stdout + "\nSTDERR:\n" + stderr, encoding="utf-8")
    (OUT / (label + "-result.json")).write_text(json.dumps({"returncode": result.returncode, "command": [*SSH, "bash", "-s"],
                                                           "stdout_file": label + ".txt"}, indent=2) + "\n", encoding="utf-8")
    if check and result.returncode:
        raise RuntimeError(f"{label}: exit {result.returncode}; inspect saved evidence; do not retry submission")
    return stdout, stderr, result.returncode


def copy(local, target, *, download=False, timeout=55):
    assert target.startswith("/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/")
    pair = ["cln01:" + target, str(local)] if download else [str(local), "cln01:" + target]
    subprocess.run(["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", *pair], capture_output=True, check=True, timeout=timeout)

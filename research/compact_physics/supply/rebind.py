"""Bind the sealed 141 control kit to a new checker without regenerating any scientific input."""

import json
import shutil
import subprocess
from pathlib import Path

from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment
from . import portable as port
from . import protocol

ORIGINAL = "5e15479e83b054e8980efbcc1e3f2deceede1bb4a70d010167a4a20848c684c1"
PLAN = "b3f97349a8173dad2b67748b792220bd49a8815f9d84d7713414f0352ddb55dd"


def run(args, record):
    original = args.root / protocol.HOME / "plan-01"
    verify(not record["status"] and record["cwd"] == str(port.REPO), "clean Compact worktree required")
    verify(json.loads((original / "complete.json").read_bytes()) == {"report": ORIGINAL}, "wrong prior completion")
    report = json.loads(port.decode(original / "run.json", ORIGINAL))
    src = original / "payload"
    m = json.loads(port.decode(src / "plan.json", PLAN))
    verify(
        report["plan"] == PLAN
        and report["sites"] == m["sites"]
        and report["commit"] == m["code"]
        and m["protocol"] == port.identity("pilot")
        and report["files"] == 82
        and port.manifest(src / "data") == m["files"],
        "changed pilot input",
    )
    dest = args.output / "payload"
    shutil.copytree(src / "data", dest / "data")
    m["code"] = record["commit"]
    buf = (json.dumps(m, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    (dest / "plan.json").write_bytes(buf)
    pin = sha(buf)
    verify(port.check_kit(dest, pin) == m, "kit identity")
    port.codec(dest / "data")
    script = Path(__file__).with_name("pilot.sh")
    uri = "HEAD:" + script.relative_to(port.REPO).as_posix()
    script_pin = sha(subprocess.check_output(["git", "show", uri], cwd=port.REPO))
    port.decode(script, script_pin)
    size = sum(row[0] for row in m["files"].values()) + len(buf)
    verify(size == report["bytes"] and len(m["files"]) + 1 == report["files"], "kit size")
    record.update(
        previous=ORIGINAL,
        previous_plan=PLAN,
        plan=pin,
        script=script_pin,
        sites=m["sites"],
        files=report["files"],
        bytes=size,
    )
    print("REBOUND", record["commit"], pin, script_pin, size)


if __name__ == "__main__":
    experiment.execute(run)

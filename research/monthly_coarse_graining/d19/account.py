"""Read-only release check and cost proposal. No grant, job creation or budget consumption."""

import json
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy import DEP, KEY, OLD, OUT, REL, TP, git, sha, verify

PROPOSAL = dict(
    cwd=str(TP / "r01"),
    command="sbatch --time=08:59:00 " + REL + "/fit-d19.sh",
    partition="gnall",
    nodes=1,
    ntasks=1,
    cpu=4,
    gpu=1,
    limit="08:59:00",
    shared=True,
    rate=2.4,
    cap_cny=21.60,
    single_attempt=True,
    requeue=False,
)

EVIDENCE = {
    "r82-physics/physics.json": "c2963aa59e0ce604e584a52cf4637e63fbdf4ecbb42194614210101040d511b8",
    "r82-parity/parity.json": "d70c871264c5c51bf79ee0ddf53c1b4a98b60b497a6fdb685951c5ff90c9c751",
    "r83-forecast/forecast.json": "9358eeb9af09d9a22d2250b18ca0143d59b86e9bf8c01cab4ca693361ae7bed6",
    "r83-smoke/smoke.json": "19c47c3ed217b82270b80574beb028629b1bcc9973a2be2c44a577c9af70fe45",
    "r84-verify/verify.json": "8a9052236815f71352b6be92963274836f67933f17f0a06bda19447d74c0fa94",
}


def read(p):
    verify(p.resolve(strict=True) == p and p.is_file(), str(p))
    return p.read_bytes()


def evidence(doc, release):
    payloads = {}
    for sub, pin in EVIDENCE.items():
        path = OUT / sub
        raw = read(path)
        verify(sha(raw) == pin, sub)
        r = json.loads(raw)
        p = r["payload"]
        verify(
            sha(json.dumps(p, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()) == r["sha256"], "seal"
        )
        rev = path.parent.name.split("-")[0]
        stamp = json.loads(read(path.parent / "runtime.json"))
        verify(
            stamp["device"] == "cpu" and not stamp["job"] and stamp["overlay"] == doc["releases"][rev]["commit"],
            "remote provenance",
        )
        payloads[path.stem] = p
    v = payloads["verify"]
    verify(sum(v["mask"]) == 23 and v["published"] == 0 and v["validation_forecasts"] == 0, "tail")
    verify(read(OUT / "r84-verify/parity-readback.json") == read(OUT / "r82-parity/parity.json"), "old loss readback")
    verify(payloads["physics"]["days"] == 7300 and payloads["parity"]["gaps"]["loss"] == 0, "old controls")
    smoke = payloads["smoke"]
    verify(
        smoke["optimizer_exact"]
        and smoke["column_exact"]
        and smoke["published"] == 0
        and payloads["forecast"]["results"]["strict"] == 1,
        "discarded checks",
    )
    # The gate and administration can evolve, the tested numerical kernels and helpers cannot.
    old = doc["releases"]["r83"]["commit"]
    for name in (
        "exchange.py",
        "network.py",
        "model.py",
        "update.py",
        "d19.json",
        "objective.py",
        "spec.py",
        "plan.py",
        "state.py",
        "data.py",
        "validation.py",
    ):
        verify(
            git("rev-parse", old + ":" + REL + "/" + name)
            == git("rev-parse", release["commit"] + ":" + REL + "/" + name),
            name,
        )
    verify(
        git("rev-parse", old + ":" + REL[:-2] + "18") == git("rev-parse", release["commit"] + ":" + REL[:-2] + "18"),
        "D18 helpers",
    )


def main():
    wd = Path.cwd()
    verify(
        sys.flags.isolated
        and not sys.flags.optimize
        and sys.argv[1:] == ["check"]
        and socket.gethostname().split(".")[0] in ("ibtest01", "ibtest02", "ibtest03", "ibtest04")
        and wd.parent == TP
        and wd.resolve() == wd
        and OUT.resolve(strict=True) == OUT,
        "test node",
    )
    release = json.loads(read(wd / "registration.json"))["release"]
    doc = json.loads(read(DEP / "registry.json"))[KEY]
    verify(
        release == doc["releases"][wd.name]
        and release["path"] == str(wd)
        and git("rev-parse", release["mirror_ref"]) == release["commit"]
        and release["checks"] == sha(read(wd / "checks.sha256")),
        "wrong executable",
    )
    verify(sha(read(OLD / "routes/receipt.json")) == release["data_sha256"], "teacher indexes")
    roles = json.loads(read(OLD / "routes/receipt.json"))
    for name, n in (("train", 535), ("validation", 67)):
        verify(
            sha(read(OLD / "routes" / (name + ".json.gz"))) == roles[name]["sha256"]
            and roles[name]["summary"]["sites"] == n,
            "name or count",
        )
    verify(not doc["jobs"] and not (TP / "r01.attempt").exists() and not (OUT / "run-01").exists(), "already launched")
    verify(not (TP / "r01.attempt").is_symlink() and not (OUT / "run-01").is_symlink(), "alias")
    evidence(doc, release)
    print("D19 proposal only", release["commit"], PROPOSAL, "registered budget", doc["budget"])


if __name__ == "__main__":
    main()

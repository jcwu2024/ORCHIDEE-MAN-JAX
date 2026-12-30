"""Offline D16 readback of the free CPU exercise and the two signed public sample shards. No JAX execution."""

import argparse
import json
import tarfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from .. import forge_pool
from ..delivery_capture import verify
from . import access, epoch, intake, readback, restart, unified, windows

CPU = "9da2c163bc2a5be29f2907bedf742c963e9ee02d17405bb5ea056fd926c1f0ff"
REV = "a13da283025f08718539e7b6b75f59ace6777105"
USE = "e31f377e5244f56bbf88a64be6faa0b5f89951d6070327f436b25855b4cfa2cc"
TAG = "hybrid-d16-first-fa2231ed"


def cpu_record(body):
    """Validate uncompressed checkpoint bytes, not only the log."""
    import io

    verify(sha256(body).hexdigest() == CPU, "source transfer")
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:") as tar:
        pre = f"outputs/research/{TAG}/r01"
        verify(len(set(tar.getnames())) == len(tar.getnames()), "duplicate file")

        def data(name):
            return tar.extractfile(pre + "/" + name).read()

        def doc(name):
            return json.loads(data(name))

        verify(tar.extractfile(pre + ".status").read().strip() == b"0", "test exit")
        registration = json.loads(tar.extractfile(f"transfer/{TAG}/r01/registration.json").read())
        verify(registration["release"]["overlay"] == REV, "revision")
        for name, pin in doc("complete.json").items():
            verify(sha256(data(name)).hexdigest() == pin, "result digest")
        result = dict(
            test_sha=REV,
            packet=CPU,
            credits=0,
            runtime=doc("runtime.json"),
            resume=doc("resume.json"),
            branches=doc("branches.json"),
            paired=doc("independent.json"),
        )
        for k, steps in (("smoke", 2), ("unified", 1)):
            fit = doc(k + "/fit.json")
            head = doc(k + "/head.json")
            verify(head["state"] == fit["final"] and fit["summary"]["updates"] == steps == head["cursor"], "final")
            verify(fit["binding"]["code"] == REV and fit["binding"]["carbon"] == epoch.CARBON, "kernel identity")
            prior = []
            for cursor in range(1, steps + 1):
                b = data(k + f"/slot-{cursor % 2}.npz")
                if cursor == steps:
                    verify(sha256(b).hexdigest() == head["sha256"], "latest optimizer file")
                fields = readback.unpack(b)
                log = json.loads(fields.pop("record").tobytes())
                history = log["history"]
                verify(
                    log["identity"] == fit["binding"] and len(history) == cursor and history[:-1] == prior, "history"
                )
                final = history[-1]
                verify(
                    restart.fingerprint(fields) == final["after"]
                    and final["step"] == cursor
                    and final["visited"] == final["updated"] == epoch.plan(k)["order"][cursor - 1],
                    "weights or order",
                )
                if cursor == 1:
                    verify(
                        readback.checkpoint(data(k + "/probe-only.npz"), final["update"]) == 61352, "first Adam step"
                    )
                prior = history
            result[k] = dict(summary=fit["summary"], time=fit["build"], final=fit["final"], batches=history)
        tail = result["resume"]["tail"]
        verify(
            tail["equal"]
            and tail["after"] == result["smoke"]["final"]
            and tail["loss"] == result["smoke"]["batches"][1]["loss"],
            "replay",
        )
        verify(max(result["resume"]["max_abs"].values()) <= 1e-8, "regression")
        dev = doc("evaluation.json")
        verify(
            dev["binding"]["release"] == result["smoke"]["final"] and list(dev["rows"]) == ["089.0-109.0"],
            "wrong regression model",
        )
        row = dev["rows"]["089.0-109.0"]
        verify(
            row["strict"] and row["signed"] and row["end_clock"] == 876000 and len(row["annual"]) == 50,
            "development smoke",
        )
        result["old_dev"] = {
            k: row[k] for k in ("complete_years", "strict", "signed", "seconds", "closure", "end_clock")
        }
    return result


def sample(rosters, directory, sha, use, trial):
    db, source = intake.open_store(rosters, directory / "index.json", sha, use, USE, probe=True)
    report = dict(binding=source, formal_training=False, statistics=False, planned=intake.inventory(db), windows=[])
    for site, year in windows.SAMPLE:
        packet = db.read(site, year, use="train")
        item = db.index[site]["windows"][0]
        issues = access.technical(item)
        old, prior = unified.checked(trial, site, year)
        verify(
            prior["years"] == packet.meta["years"] and prior["panel"] == packet.meta["panel"],
            "different weather clock or parent",
        )
        equal = {}
        for key in sorted(unified.NAMES):
            equal[key] = unified.fingerprint(unified.unpack(old[key])) == packet.meta["files"][key]["arrays"]
        if not issues:
            arrays, dates, header, _ = packet.training()
            verify(len(dates) == 5 and header["before"] + 87600 == header["after"], "projection clock")
            labels = unified.unpack(arrays["labels"])
            verify(len(labels) == 54 and np.isfinite(labels["obs"]).all(), "labels")
            np.testing.assert_array_equal(labels["clock"], header["before"] + 48 * np.arange(1, 1826))
            for name in ("humrel", "qsurf"):
                np.testing.assert_array_equal(labels[name][0, 0], packet.start["column.fast." + name])
                np.testing.assert_array_equal(labels[name][1:, 0], labels["next_" + name][:-1])
            np.testing.assert_array_equal(labels["carbon"][-1], packet.end["column.plant.carbon"])
        report["windows"].append(
            dict(
                site=site,
                year=year,
                pin=packet.receipt,
                producer=packet.meta["code"],
                shard=db.index[site]["sha256"],
                status=issues,
                same_arrays_as_probe=equal,
                end=packet.link()["end"],
                steps=87600,
                parameters=packet.meta["input"]["parameters"],
            )
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", type=Path)
    p.add_argument("--rosters", type=Path)
    p.add_argument("--sample", type=Path)
    p.add_argument("--trial", type=Path)
    p.add_argument("--index-sha")
    p.add_argument("--use", type=Path)
    args = p.parse_args()
    verify(not args.out.exists(), "new proof directory required")
    if args.cpu is not None:
        record = cpu_record(args.cpu.read_bytes())
    else:
        record = sample(args.rosters, args.sample, args.index_sha, args.use, args.trial)
    epoch.atomic(args.out, epoch.encode(record))
    verify(json.loads(args.out.read_bytes()) == record, "proof")
    print(args.out, forge_pool.digest(args.out))


if __name__ == "__main__":
    main()

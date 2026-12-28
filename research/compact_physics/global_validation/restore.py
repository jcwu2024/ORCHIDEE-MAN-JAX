"""Read a new Compact physical packet in disposable storage. No model execution.

Use the site and readback stem in stations-669.tsv. This helper is for the
train/dev physical work area only. It cannot return training labels, stitch
prefixes, read other archives or resume a simulation.
"""

import argparse
import gzip
import json
import tarfile
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from . import archive, baseline, evidence
from . import inventory as inv


def scope(row, name):
    match = archive.META.fullmatch(name + ".tar")
    verify(match is not None, "packet name")
    job, role, _ = match.groups()
    verify(
        role in ("train", "dev")
        and row["isolation"] == role
        and not row["reuse"]
        and job in (evidence.INITIAL, evidence.RECOVERY),
        "packet scope",
    )
    return job, role


@contextmanager
def physical(batch, site, name, temp):
    plan = json.loads(inv.pinned(batch / "deploy/kit-01/population.json", inv.PLAN))
    row = plan["sites"][site]
    job, role = scope(row, name)
    gate = archive.fixed(batch, job, evidence.GATE)
    path = batch / "seals" / (name + ".tar")
    stamp = archive.transported(batch, path)
    proof = batch / "review/checked" / (name + ".json")
    check = json.loads(proof.read_bytes())
    packet = json.loads(gzip.decompress(inv.pinned(proof.with_suffix(".json.gz"), check["pin"])))
    entry = packet["records"][site]
    verify(
        packet["source"] == stamp
        and packet["plan"] == inv.PLAN
        and entry["scope"] == "census"
        and entry["job"] == job
        and entry["role"] == role
        and entry["site"] == site
        and not (packet["training"] or packet["release"]),
        "checked packet",
    )
    with tempfile.TemporaryDirectory(dir=temp, prefix="physical-") as td:
        folder = Path(td)
        with tarfile.open(path, "r:") as t:
            parts = archive.contents(t, role)[site]
            verify(set(parts) == archive.REQUIRED, "transaction")
            with archive.read(t, parts, job, gate, row) as (marker, record, _):
                verify(entry["pin"] == marker["pin"] and entry["status"] == record["status"], "site outcome")
                archive.validate_case(plan, record)
            for key in sorted(archive.REQUIRED):
                with (folder / key).open("xb") as h:
                    h.write(t.extractfile(parts[key]).read())
        verify(
            json.loads((folder / "terminal.json").read_bytes()) == marker
            and (folder / "events.log").stat().st_size > 0,
            "journal",
        )
        inv.pinned(folder / "evidence.zip", entry["pin"])
        with zipfile.ZipFile(folder / "evidence.zip") as z:
            result = archive.check_archive(z, marker, row)
            yield folder, result, z


def check(batch, site, name, temp):
    with physical(batch, site, name, temp) as (folder, r, z):
        info = dict(
            site=site,
            job=r["launch"]["job"],
            role=r["isolation"],
            status=r["status"],
            archive=sha((folder / "evidence.zip").read_bytes()),
            journal=sha(z.read("run.json")),
            training=False,
            simulation=False,
        )
        if r["status"] == "completed":
            baseline.clocks(r)
            a = baseline.array(z.read("plain/daily.npz"))
            np.testing.assert_array_equal(a["clock"], np.arange(1, 18251) * 48)
            for year in (1995, 2010):
                k = (year - 1960) * 17520
                state = baseline.array(z.read(f"plain/{year}.npz"))
                verify(
                    int(state["column.clock"]) == k == r["runs"]["plain"]["years"][str(year)]["last_clock"],
                    "state clock",
                )
                info[str(year)] = dict(arrays=len(state), k=k, stock=a["obs"][k // 48 - 1, 2:4].tolist())
            jan = baseline.array(z.read("plain/jan-1996.npz"))
            verify(
                len(jan) == 7
                and int(a["clock"][35 * 365]) == 613248 == r["runs"]["plain"]["years"]["1996"]["first_clock"],
                "retained projections",
            )
            info.update(
                day1_1996_fields=sorted(jan), daily_fields=len(a), negative_days=int((a["obs"][:, 0] < 0).sum())
            )
        else:
            info.update(event=r.get("stop"), error=r.get("error"))
    verify(not folder.exists(), "temporary copy")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("site")
    p.add_argument("name")
    data = p.parse_args()
    print(json.dumps(check(data.batch.resolve(), data.site, data.name, None), indent=2, allow_nan=False))

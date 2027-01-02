"""D18-E01 offline reader for authenticated station blocks. No model or raw teacher IO."""

import json

import numpy as np

from ..d17 import route, split
from ..d17.split import require, sha
from . import eval_blocks as blocks
from . import eval_pins as pin
from . import metrics as M

CODE = "d5139b4de2cd2eaff0e7ab61fd44e72002dec725"
JOB = "17885415"
PARENT = "1040c792eb8f851d305c8f95f0d8f77f087920c3"
RELEASE = "abd2339250fd1ef453068bcb79ca12c931528999a78b60e811e7377dfa480d79"
NORM = "3be3b34aa425415d37429049d074bf82634022673a2cea72c705c90fb5b1ab63"
BINDING = "6a2f8dfabb2441854f044bcb226124b096bd8190acccb3a19025a9e58e8d17c6"


def read(path):
    return json.loads(path.read_bytes())


def sources(fit):
    g = split.groups()
    src = fit.resolve(strict=True) / "evidence/run-01"
    f = pin.signed(src, "binding.json")
    require(
        f["code"] == pin.CODE
        and f["parent"] == PARENT
        and f["stats"] == NORM
        and f["source"] == RELEASE
        and f["teacher"] == route.BIND
        and f["split"] == split.PIN
        and f["x64"]
        and f["evaluation_batch"] == pin.WIDTH,
        "D18-01 provenance",
    )
    index = {k: route.read(fit / "inputs/routes", k, RELEASE) for k in pin.GROUPS}
    history = {}
    for n in pin.EPOCHS:
        # Check weight members of both archives. Never load training predictions or optimizer arrays.
        w, rows = pin.weights(src, n, g["validation"])
        result = pin.signed(src, f"validation-{n:02}.json")["results"]
        require(not w.flags.writeable and result["rows"] == rows and not result["training_probe"], "fixed validation")
        history[n] = result
    return g, index, history


def binding(home, groups, small=False):
    manifest = blocks.open_meta(home / "binding.json")
    require(
        sha(route.encode(manifest)) == BINDING
        and manifest
        == dict(
            source=route.BIND,
            split=split.PIN,
            release=RELEASE,
            stats=NORM,
            pins=pin.PINS,
            order=sha(route.encode(pin.blocks(groups))),
            moments=list(blocks.ORDER),
            daily=list(M.COLUMNS),
            annual=list(M.SCALAR),
            updates=0,
            test_targets=0,
            scope="D18-E01",
            batch=pin.WIDTH,
            physical_init=1961,
            epochs=list(pin.EPOCHS),
        ),
        "source, split, sequence or variables",
    )
    run = read(home / "runtime.json")
    require(run["overlay"] == CODE and run["base"] == PARENT and run["jax"] == "0.4.38", "run version")
    if small:
        require(run["device"] == "cpu" and not run["job"] and run["mode"] == "eval-smoke", "preflight")
    else:
        require("V100" in run["device"] and run["job"] == JOB and run["mode"] == "eval-full", "full job")
    return run


def verify_block(home, group, i, sites, epoch, index, history, width):
    rec, a = blocks.read(home, group, i, sites, epoch, BINDING)
    require(rec["width"] == width and set(rec["origin"]) == set(sites), "origins or width")
    receipt = [
        (s, y, index[group][s]["row"]["windows"][j]["receipt"]) for j, y in enumerate(route.YEARS) for s in sites
    ]
    require(rec["input_sha"] == sha(route.encode(receipt)), "weather/input assignments")
    steps = rec["timings"]
    require([r["first"] for r in steps] == list(route.YEARS) and len(receipt) == 10 * len(sites), "five-year ordering")
    if group == "validation":
        gap, diff = blocks.compare(sites, a, history[epoch]["rows"])
        require(rec["gap"] == gap and rec["different"] == diff, "validation replay")
    return rec, a


def smoke(directory, groups, index, history):
    home = (directory / "evidence/r80-smoke").resolve(strict=True)
    binding(home, groups, True)
    proof = blocks.open_meta(home / "smoke.json")
    require(
        proof["binding"] == BINDING
        and proof["updates"] == 0
        and proof["reopened"] == 2
        and proof["forecast_sites"] == [groups[g][0] for g in pin.GROUPS]
        and proof["tail"] == {g: groups[g][-(len(groups[g]) % pin.WIDTH) :] for g in pin.GROUPS},
        "smoke",
    )
    for group, e in [("validation", 2), ("validation", 3), ("train", 2)]:
        r, _ = verify_block(home, group, 0, groups[group][:1], e, index, history, 1)
        require(r["strict"] == 1 and not r["different"], "CPU sample")
    return proof


def coverage(group, e, sites, data, failed):
    rows = []
    for i, s in enumerate(sites):
        n = int(data["length"][i])
        counts = data["negative"][i, :n]
        blocks_neg = {route.YEARS[j]: int(v) for j, v in enumerate(counts) if v > 0}
        neg = int(counts.sum())
        issue = failed.get(s, {})
        require((not issue) == (n == 10), "failure classification")
        rows.append(
            dict(
                group=group,
                epoch=e,
                site=s,
                years=5 * n,
                completed=int(n == 10),
                strict=int(n == 10 and neg == 0),
                negative_days=neg,
                stage=issue.get("stage", "signed-GPP" if neg else ""),
                first_block=issue.get("first", next(iter(blocks_neg), "")),
                negative_blocks=" ".join(f"{y}-{y + 4}={count}" for y, count in blocks_neg.items()),
                message=issue.get("message", ""),
                clock=int(data["clock"][i, n - 1]) if n else 0,
                residual_max=np.max(data["closure"][i, :n]) if n else None,
            )
        )
    return rows


def group_arrays(home, group, groups, index, history, done):
    """Read only this role's assigned batches. Verify both epochs against identical targets."""
    parts = {e: [] for e in pin.EPOCHS}
    failed = {e: {} for e in pin.EPOCHS}
    batches = []
    for g, i, sites in pin.blocks(groups):
        if g != group:
            continue
        previous = None
        for e in pin.EPOCHS:
            row, a = verify_block(home, g, i, sites, e, index, history, pin.WIDTH)
            rec = {k: row[k] for k in ("sha256", "strict", "passed", "failed", "different")}
            rec["alignment"] = row["gap"]
            require(done[row["name"]] == rec, "terminal receipt")
            if previous is not None:
                first, orig = previous
                require(first["origin"] == row["origin"] and first["input_sha"] == row["input_sha"], "unpaired weather")
                mask = np.arange(10)[None, :] < np.minimum(a["length"], orig["length"])[:, None]
                np.testing.assert_array_equal(a["years"][mask][:, 1], orig["years"][mask][:, 1])
                np.testing.assert_array_equal(a["daily"][mask][:, :, :3], orig["daily"][mask][:, :, :3])
            previous = row, a
            timing = {
                k: sum(r.get(k, 0.0) for r in row["timings"])
                for k in ("read", "wait", "stack", "transfer", "compute", "readback", "score")
            }
            batches.append(
                dict(
                    group=g,
                    epoch=e,
                    batch=i,
                    stations=len(sites),
                    completed=row["passed"],
                    strict=row["strict"],
                    gap=row["gap"],
                    changed=len(row["different"]),
                    seconds=row["seconds"],
                    **timing,
                )
            )
            parts[e].append(a)
            failed[e].update(row["failed"])
    data = {}
    records = []
    for e, chunk in parts.items():
        combined = {k: np.concatenate([x[k] for x in chunk]) for k in chunk[0]}
        frames = combined["years"]
        combined["annual"] = frames.transpose(0, 2, 1, 3, 4).reshape(len(groups[group]), 2, 50, len(M.SCALAR))
        records.extend(coverage(group, e, groups[group], combined, failed[e]))
        data[e] = combined
    return data, records, batches


def completed(root, groups):
    home = (root / "evidence/r01-full").resolve(strict=True)
    run = binding(home, groups)
    cert = blocks.open_meta(home / "complete.json")
    expected = {pin.label(g, i, e) for g, i, _ in pin.blocks(groups) for e in pin.EPOCHS}
    require(
        cert["done"].keys() == expected and cert["binding"] == BINDING and cert["updates"] == cert["test_targets"] == 0,
        "incomplete or unassigned",
    )
    return home, run, cert

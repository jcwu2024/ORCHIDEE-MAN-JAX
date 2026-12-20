"""Read-only validation of the frozen paired training logs and saved optimizer states."""

import json
from pathlib import Path

import numpy as np

from . import checked_fit, compact_package, rooted_assess, shared_assess
from . import response_pair as study
from .delivery_capture import sha, verify
from .fit_water import scripts

NETWORK = dict(seed=17, width=24, memory=48)
HYPER = dict(days=2190, epochs=10, batch=1, emphasis=1.0, rate=0.00025, parameters=34512)
COST = ("cpu_s", "wall_s", "peak_mib")


def history(rows, tasks, coefficient):
    """Recompute the registered losses from every pair, with both baseline and shift checked."""
    verify(len(rows) == len(tasks) and rows, "incomplete updates")
    values, residuals, counts, events = [], [], [], []
    for i, (r, (epoch, keys)) in enumerate(zip(rows, tasks, strict=True), 1):
        verify(r["step"] == i and r["epoch"] == epoch and len(r["examples"]) == 1, "training steps")
        e = r["examples"][0]
        verify([tuple(e["key"])] == keys and len(keys) == 1 and keys[0][1] in study.ARMS[1:], "site/shift order")
        parts = np.asarray(e["parts"])
        stats = np.asarray(e["stats"])
        verify(parts.shape == (36,) and np.isfinite(parts).all() and np.min(parts) >= 0, "loss components")
        verify(stats.shape == (18,) and np.isfinite(stats).all(), "two trajectory summaries")
        stages = stats.reshape(2, 9)
        count = stages[:, [4, 5, 6, 8]]
        verify(
            np.all((count >= 0) & (count <= study.DAYS) & (count == np.floor(count)))
            and np.all(count[:, 1] <= count[:, 0])
            and np.all(count[:, 0] + count[:, 3] <= study.DAYS),
            "zero or negative day counts",
        )
        for arm, rec in zip(("base", keys[0][1]), stages, strict=True):
            verify(0 <= rec[7] < 1e-8, "live carbon balance")
            if rec[8]:
                events.append(dict(step=i, site=keys[0][0], arm=arm, negative_days=int(rec[8]), balance=float(rec[7])))
        both = parts[:30].reshape(2, 15)
        ordinary = both[:, :5].mean(axis=1) + both[:, 5:].mean(axis=1)
        original = (ordinary[0] + 4.0 * ordinary[1]) / 5
        response = parts[-6:].mean()
        expected = original + coefficient * response
        np.testing.assert_allclose([r["loss"], e["loss"]], expected, atol=1e-12, rtol=1e-12)
        step = [
            original,
            response,
            coefficient * response,
            e["loss"],
            r["norm"],
            r["update"],
            e["cpu_s"],
            r["cpu_s"],
            r["wall_s"],
        ]
        verify(np.isfinite(step).all() and np.min(step) >= 0, "nonfinite gradient, update or timing")
        values.append(step)
        residuals.append(stages[:, 7])
        counts.append(count)
    a = np.array(values)
    epochs = np.asarray([rec[0] for rec in tasks])
    metric = (
        "ordinary",
        "response",
        "weighted_response",
        "loss",
        "grad_norm",
        "update_norm",
        "gradient_cpu_s",
        "step_cpu_s",
        "step_wall_s",
    )

    def summary(x):
        result = dict(zip(metric, x.mean(axis=0).tolist(), strict=True))
        result.update(
            pairs=len(x),
            trajectories=2 * len(x),
            clipped=int(np.sum(x[:, 4] > 1)),
            max_norm=float(x[:, 4].max()),
            objective_fraction=float(x[:, 2].sum() / x[:, 3].sum()) if np.any(x[:, 3]) else None,
        )
        return result

    return dict(
        total=summary(a),
        by_epoch={str(k): summary(a[epochs == k]) for k in np.unique(epochs)},
        max_balance=float(np.max(residuals)),
        negative=events,
        total_negative_days=int(np.sum(np.asarray(counts)[:, :, 3])),
        by_variable=dict(
            zip(study.OBS, np.mean([r["examples"][0]["parts"][-6:] for r in rows], axis=0).tolist(), strict=True)
        ),
    )


def checkpoint_chain(folder, report):
    """Walk the actual restart links, checking each retained prefix and both copies of the seam."""
    current, record = folder.resolve(), report
    visited, keys, owners, segments = set(), {}, {}, []
    while True:
        verify(current not in visited, "cycle in paired restart history")
        visited.add(current)
        end = record["completed"]
        restart = record.get("resume")
        offset = restart["step"] if restart is not None else 0
        verify(
            0 <= offset <= end <= 1160
            and end == len(record["history"])
            and record["history"] == report["history"][:end]
            and record["contract"] == report["contract"]
            and record["runtime"] == report["runtime"],
            "continuation prefix or contract changed",
        )
        entries = record["checkpoints"]
        verify(str(offset) in entries and str(end) in entries, "restart must preserve boundary weights")
        for key, entry in entries.items():
            verify(offset <= int(key) <= end, "checkpoint outside segment")
            if key in keys:
                verify(int(key) == end and keys[key] == entry, "restart weights or optimizer changed")
                # Both archives must still contain the exact weights and moments.
                for where in (current, owners[key]):
                    for kind, field, digest in (
                        ("weights", "file", "sha"),
                        ("optimizer", "optimizer", "optimizer_sha"),
                    ):
                        verify(
                            entry[field] == f"{kind}-{end:05d}.npz"
                            and sha((where / entry[field]).read_bytes()) == entry[digest],
                            "restart files changed",
                        )
            keys[key], owners[key] = entry, current
        segments.append(
            dict(offset=offset, through=end, cpu=record["cpu"], git=record["git"], **{k: record[k] for k in COST})
        )
        if restart is None:
            break
        command = record["command"]
        locations = [command[i + 1] for i, v in enumerate(command[:-1]) if v == "--resume"]
        locations.extend(v.split("=", 1)[1] for v in command if v.startswith("--resume="))
        verify(len(locations) == 1, "unresolved restart location")
        current = Path(locations[0]).resolve()
        raw = (current / "run.json").read_bytes()
        verify(sha(raw) == restart["run"], "prior training receipt changed")
        previous = json.loads(raw)
        verify(
            previous["completed"] == offset and entries[str(offset)]["optimizer_sha"] == restart["optimizer"],
            "restart step or optimizer mismatch",
        )
        record = previous
    return keys, owners, segments[::-1]


def states(folder, keys, owners=None):
    """Check every archived weight/Adam file. Adam order follows the registered optax chain."""
    expected = {0, 1, 5, 10, *range(29, 1161, 29)}
    verify(set(keys) == set(map(str, expected)), "required checkpoints")
    raw, initial_norm = {}, None
    for i in sorted(expected):
        key = keys[str(i)]
        location = owners[str(i)] if owners is not None else folder
        verify(
            key["file"] == f"weights-{i:05d}.npz" and key["optimizer"] == f"optimizer-{i:05d}.npz", "checkpoint name"
        )
        weights = compact_package.read_npz(location / key["file"], key["sha"])
        adam = compact_package.read_npz(location / key["optimizer"], key["optimizer_sha"])
        verify(len(weights) == 32 and len(adam) == 53, "rooted parameters and Adam moment arrays")
        vals = [weights[f"leaf{j}"] for j in range(32)]
        verify(all(a.dtype == np.float64 and np.isfinite(a).all() for a in vals), "parameter/norm arrays")
        p = np.concatenate([x.ravel() for x in vals[:26]])
        verify(p.size == 34512, "trainable dimension")
        if i == 0:
            initial_norm = vals[26:]
        for before, current in zip(initial_norm, vals[26:], strict=True):
            np.testing.assert_array_equal(before, current)
        verify(
            adam["leaf0"].dtype.kind in "iu" and adam["leaf0"].shape == () and int(adam["leaf0"]) == i, "Adam counter"
        )
        for index in range(52):
            arr = adam[f"leaf{1 + index}"]
            verify(
                arr.shape == vals[index % 26].shape
                and arr.dtype == np.float64
                and np.isfinite(arr).all()
                and (i > 0 or np.all(arr == 0))
                and (index < 26 or np.all(arr >= 0)),
                "Adam moments",
            )
        raw[i] = p
    return raw


def inspect_pair(name, folder, roster, start, preflight):
    r = json.loads((folder / "run.json").read_bytes())
    ck = shared_assess.provenance(folder, None, roster)
    verify(
        r["physics"] == study.PHYSICS
        and r["network"] == NETWORK
        and r["starting"] == start
        and r["kind"] == "rooted_response_pair"
        and r["arms"] == list(study.ARMS)
        and r["precision"] == "float64"
        and r["backend"] == "cpu"
        and r["runtime"]["x64"]
        and r["plan"] == sha(study.PLAN.read_bytes())
        and r["source"] == scripts(study.SOURCES)
        and r["completed"] == 1160
        and all(r[k] == v for k, v in HYPER.items()),
        "frozen paired training",
    )
    tasks = study.schedule([e["site"] for e in roster["rows"] if e["status"] == "admitted"], 10, 17)
    proof = study.receipt(preflight, r, tasks)
    weight = study.MODES[name]
    verify(r["experiment"] == dict(plan=r["plan"], preflight=proof, mode=name, weight=weight), "study and coefficient")
    fields = (
        "source",
        "network",
        "roster",
        "kind",
        "days",
        "starting",
        "physics",
        "experiment",
        "rate",
        "batch",
        "emphasis",
    )
    contract = {k: r[k] for k in fields}
    contract.update(seed=17, schedule=sha(json.dumps(tasks).encode()))
    verify(r["contract"] == contract and len(tasks) == 1160 and len(r["history"]) == 1160, "training contract")
    result = history(r["history"], tasks, weight)
    saved, owners, segments = checkpoint_chain(folder, r)
    verify(saved["0"]["sha"] == start["weights"], "initial weights changed")
    p = states(folder, saved, owners)
    result.update(
        fit=ck,
        git=r["git"],
        cost=dict(
            cpu_s=sum(s["cpu_s"] for s in segments),
            wall_s=sum(s["wall_s"] for s in segments),
            peak_mib=max(s["peak_mib"] for s in segments),
        ),
        segments=segments,
        partial_cost_possible=len(segments) > 1,
        build=r["build"],
        schedule=contract["schedule"],
        experiment=r["experiment"],
        initial=saved["0"],
        cpu=r["cpu"],
        runtime=r["runtime"],
        checkpoint_count=len(p),
        initial_to_final_l2=float(np.linalg.norm(p[1160] - p[0])),
    )
    key = shared_assess.fingerprint("rooted", ck, study.PHYSICS, scripts(rooted_assess.Rooted.sources))
    return key, result, p


def audit(folder, roster, pretrained, previous):
    start = checked_fit.start(pretrained, roster, NETWORK)
    pre = folder / "preflight"
    r = json.loads((pre / "run.json").read_bytes())
    verify(checked_fit.receipt(previous, r)[0] == r["legacy"], "legacy control identity")
    z = compact_package.read_npz(pre / "comparison.npz", r["comparison"])
    np.testing.assert_allclose(z["gradient"], z["pair_zero_gradient"], rtol=0, atol=1e-8)
    g0, g1 = z["pair_zero_gradient"], z["pair_delta_gradient"]
    verify(g0.shape == g1.shape == (34512,) and np.isfinite([g0, g1]).all(), "preflight gradients")
    ratio = float(np.linalg.norm(g1 - g0) / np.linalg.norm(g0))
    np.testing.assert_allclose(ratio, r["effect_norm"] / r["control_norm"], rtol=1e-12)
    proof = dict(
        run=sha((pre / "run.json").read_bytes()),
        n_gradient=r["n_gradient"],
        pair=r["pair"],
        rejected=r["rejected"],
        comparisons=r["comparisons"],
        relative_gradient_effect=ratio,
        cost={k: r[k] for k in COST},
    )
    keys, reports, values = {}, {}, {}
    for name in study.MODES:
        keys[name], reports[name], values[name] = inspect_pair(name, folder / "cohort" / name, roster, start, pre)
    a, b = reports.values()
    for k in ("initial", "schedule", "runtime"):
        verify(a[k] == b[k], "two fits differ in " + k)
    left, right = values.values()
    relative = {str(k): float(np.linalg.norm(left[k] - right[k])) for k in left}
    verify(relative["0"] == 0.0, "common weights")
    return keys, dict(preflight=proof, starting=start, fits=reports, checkpoint_difference_l2=relative)

"""Independent readback of fixed-trajectory B7a humidity heads, with no model rollout."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter, process_time

BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf")
FIT_REPORTS = {
    43: "25113b767e19f1564002e3cc6787740a14f25e6219c383ab581d6a1953db9352",
    71: "f7d7e483ef9dac68020ec2d881e832e8c08879fcea4bec994d47011dd1e29818",
}
SAMPLE = ("021.0-111.0", "249.0-111.0")
ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import psutil

    args = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([args.cpu])

# ruff: noqa: E402
import numpy as np

from . import bridge_excess as head
from . import bridge_excess_cache as cache
from . import bridge_excess_fit as fit
from . import bridge_excess_score as scoring
from . import bridge_report as audit


def require(flag, message):
    if not flag:
        raise ValueError(message)


def digest_array(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def payload(path, fingerprint):
    audit.checked(path, fingerprint)
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def report_receipts(root):
    data = root / BASE / "excess"
    reports, sources = {}, None
    for seed in head.SEEDS:
        cp, fp = data / "cache" / str(seed), data / "fit" / str(seed)
        c, csha = cache.sealed(cp, seed)
        f, fsha = fit.sealed(fp, seed)
        require(
            fsha == FIT_REPORTS[seed] and f["cache"] == csha and f["checkpoint"] == c["checkpoint"], "cache/fit binding"
        )
        require(f["runtime"] == c["runtime"] and f["sites"] == c["sites"] and f["arms"] == c["arms"], "cache/fit scope")
        tp = root / BASE / "trace/extended" / str(seed)
        seal = audit.read_json(tp / "complete.json")
        trace = audit.read_json(tp / "run.json", c["trace"])
        require(
            seal["run"] == c["trace"] and seal["sites"] == 58 and trace["checkpoint"] == c["checkpoint"],
            "B3 checkpoint",
        )
        require(
            c["runtime"] == trace["runtime"]
            and trace["mode"] == "extended"
            and trace["seed"] == seed
            and not trace["control"],
            "B3 run identity",
        )
        require(sorted(trace["sites"]) == c["sites"] and set(trace["receipts"]) == set(c["sites"]), "B3 roster")
        if sources is None:
            sites, sources = audit.source_roster(root, trace["selection"])
            selection = trace["selection"]
        require(trace["selection"] == selection and sorted(sites) == c["sites"], "teacher roster")
        checkpoint = c["checkpoint"]
        parent_fit = root / checkpoint["folder"]
        parent = audit.read_json(parent_fit / "run.json", checkpoint["report"])
        ck = parent["checkpoints"][str(checkpoint["step"])]
        require(ck["sha"] == checkpoint["weights"], "M48 weight receipt")
        audit.checked(parent_fit / ck["file"], ck["sha"])
        reports[seed] = dict(
            cache_path=cp, fit_path=fp, trace_path=tp, cache=c, fit=f, trace=trace, cache_sha=csha, fit_sha=fsha
        )
    return sorted(sites), sources, reports


def weights_and_history(seed, report):
    f, folder = report["fit"], report["fit_path"]
    initial = payload(folder / f["starting"]["file"], f["starting"]["sha"])
    rng = np.random.Generator(np.random.PCG64(seed))
    expected = dict(
        w0=rng.standard_normal((46, 24)) / np.sqrt(46),
        b0=np.zeros(24),
        w1=rng.standard_normal((24, 2)) / np.sqrt(24),
        b1=np.zeros(2),
    )
    require(set(initial) == set(expected) and sum(x.size for x in initial.values()) == 1178, "initial head schema")
    for k in expected:
        np.testing.assert_array_equal(initial[k], expected[k])
    saved, histories = {}, {}
    for mode in head.VARIANTS:
        r = f["fits"][mode]
        p = payload(folder / r["final"]["file"], r["final"]["sha"])
        require(
            set(p) == set(initial)
            and all(p[k].dtype == np.float64 and p[k].shape == initial[k].shape and np.isfinite(p[k]).all() for k in p),
            "weight schema",
        )
        if mode in ("weather", "canopy"):
            keep = 13 if mode == "weather" else 21
            np.testing.assert_array_equal(p["w0"][keep:], initial["w0"][keep:])
        if mode == "direct":
            np.testing.assert_array_equal(p["w1"][:, 0], initial["w1"][:, 0])
            np.testing.assert_array_equal(p["b1"][0], initial["b1"][0])
        history = payload(folder / r["history"]["file"], r["history"]["sha"])
        require(set(history) == {"batches"}, "history keys")
        values = history["batches"]
        require(
            values.shape == (20, 730, 7)
            and np.isfinite(values).all()
            and (values >= 0).all()
            and (values[..., 4] <= 1).all(),
            "history shape/finiteness",
        )
        total = values[..., 1] if mode == "direct" else values[..., 1:4].sum(axis=-1)
        np.testing.assert_allclose(values[..., 0], total, atol=1e-12, rtol=1e-12)
        saved[mode], histories[mode] = p, values
    return saved, histories


def numpy_predict(p, x, mode):
    """Independent float64 forward for the output head only; no JAX model call."""
    if mode in ("weather", "canopy"):
        keep = 13 if mode == "weather" else 21
        x = np.array(x, copy=True)
        x[..., keep:] = 0
    affine = x @ p["w0"] + p["b0"]
    hidden = affine * np.exp(-np.logaddexp(0.0, -affine))
    raw = hidden @ p["w1"] + p["b1"]
    amount = np.logaddexp(0.0, raw[..., 1])
    return amount if mode == "direct" else amount * np.exp(-np.logaddexp(0.0, -raw[..., 0]))


def check_schedule(seed, f, histories, target):
    """Regenerate permutation bytes and the positive counts without optimizer calls."""
    rng = np.random.Generator(np.random.PCG64(seed))
    ordered = hashlib.sha256()
    event = target.ravel() > head.THRESHOLD
    require(event.size == 846800 and tuple(f["fields"]) == fit.FIELDS, "fit target/columns")
    for i in range(20):
        perm = rng.permutation(len(event)).astype(np.int32).reshape(730, 1160)
        ordered.update(perm.tobytes())
        epoch_sha = digest_array(perm)
        fractions = event[perm].mean(axis=1)
        for mode, values in histories.items():
            vals = values[i]
            row = f["fits"][mode]["epochs"][i]
            require(
                (row["epoch"], row["updates"], row["samples"], row["seed"], row["mode"])
                == (i + 1, 730, 846800, seed, mode)
                and row["order"] == epoch_sha,
                "permutation receipt",
            )
            np.testing.assert_allclose(vals[:, 4], fractions, atol=1e-15, rtol=0)
            for j, name in enumerate(fit.FIELDS):
                audit.close(float(vals[:, j].mean()), row[name], (mode, i, name))
            require(row["clipped"] == int((vals[:, 5] > 1).sum()), "clipped history")
            audit.close(float(vals[:, 5].max()), row["max_norm"], "maximum gradient")
    for mode in histories:
        require(ordered.hexdigest() == f["fits"][mode]["order"], "full schedule")
    return ordered.hexdigest()


def original_sample(site, source, slots):
    row, folder, case, _ = source
    weather = folder / "cases" / site / "weather"
    meta = audit.read_json(weather / "run.json", case["weather"])
    met = payload(weather / "atmosphere.npz", meta["forcing"])
    expected = 35040 + np.arange(1, 2190 * 48 + 1).reshape(2190, 48)
    np.testing.assert_array_equal(met["istp"], expected)
    index = np.arange(2190)[:, None], slots
    lit = np.r_[met["swdown"].ravel()[1:] > 1e-8, False].reshape((2190, 48))[index]
    air = met["qair"][index]
    values = []
    for arm in scoring.ARMS:
        teacher = payload(folder / "labels" / site / (arm + ".npz"), row["arms"][arm])
        np.testing.assert_array_equal(teacher["clock"], expected[:, -1])
        np.testing.assert_array_equal(teacher["qsurf"][1:, 0], teacher["next_qsurf"][:-1])
        end = np.column_stack((teacher["qsurf"][:, 1:], teacher["next_qsurf"]))
        values.append((end[index] - air) * 1000)
    return index, air, np.stack(values), lit


def sample_old(site, report, ticket, index, air):
    values = []
    for arm in scoring.ARMS:
        archived = payload(report["trace_path"] / site / (arm + ".npz"), ticket["arms"][arm]["sha"])
        end = np.r_[archived["qsurf"].ravel()[1:], archived["column.qsurf"]].reshape(2190, 48)
        values.append((end[index] - air) * 1000)
    return np.stack(values)


def compare_table(path, proof, rows):
    audit.checked(path, proof["sha"])
    with path.open(encoding="utf8", newline="") as stream:
        stored = csv.DictReader(stream, delimiter="\t")
        require(stored.fieldnames == list(rows[0]), f"table columns: {path.name}")
        found = 0
        for a, b in zip(stored, rows, strict=True):
            for k, v in b.items():
                if isinstance(v, float):
                    require(math.isclose(float(a[k]), v, abs_tol=1e-11, rel_tol=1e-11), (path.name, k, a[k], v))
                elif v is None:
                    require(a[k] == "", (path.name, k, "empty denominator"))
                else:
                    require(a[k] == str(v), (path.name, k, a[k], v))
            found += 1
        require(found == proof["count"], f"table count: {path.name}")
    return found


def primary_check(target, old, lit, predictions, result):
    """Calculate main MAEs separately by site, arm, and actual next-step light."""

    def arm_error(truth, pred, valid):
        return float(np.abs((pred - truth)[valid]).mean())

    for mode, pred in {"old": old, "floor": np.maximum(old, 0), **predictions}.items():
        levels = np.zeros(len(target))
        responses = levels.copy()
        for i in range(len(target)):
            levels[i] = np.mean([arm_error(target[i, j], pred[i, j], lit[i, j]) for j in range(5)])
            responses[i] = np.mean(
                [arm_error(target[i, j] - target[i, 0], pred[i, j] - pred[i, 0], lit[i, j]) for j in range(1, 5)]
            )
        lev = next(
            r
            for r in result["levels"]
            if r["mode"] == mode and r["period"] == "lit" and r["arm"] == "all" and r["floor"] == "all"
        )
        res = next(r for r in result["responses"] if r["mode"] == mode and r["period"] == "lit" and r["arm"] == "all")
        audit.close(float(levels.mean()), lev["mae"], (mode, "independent level"))
        audit.close(float(responses.mean()), res["error_abs"], (mode, "independent response"))
        rows = [r for r in result["sites"] if r["mode"] == mode]
        np.testing.assert_allclose(levels, [r["level_mae"] for r in rows], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(responses, [r["response_mae"] for r in rows], atol=1e-12, rtol=1e-12)


def comparisons(sites):
    result = []
    pairs = (
        ("floor", "old"),
        ("weather", "old"),
        ("canopy", "weather"),
        ("coupled", "canopy"),
        ("physical", "coupled"),
        ("direct", "coupled"),
        ("coupled", "old"),
        ("coupled", "floor"),
        ("direct", "old"),
    )
    modes = ("old", "floor", *head.VARIANTS)
    for seed in head.SEEDS:
        rows = [x for x in sites if x["seed"] == seed]
        ordered = {m: {r["site"]: r for r in rows if r["mode"] == m} for m in modes}
        for a, b in pairs:
            for field in ("level_mae", "response_mae"):
                x = [ordered[a][s][field] for s in sorted(ordered[a])]
                y = [ordered[b][s][field] for s in sorted(ordered[a])]
                result.append(pair_row(seed, a, b, field, x, y))
        for a in modes:
            x = [r["response_mae"] for r in ordered[a].values()]
            y = [r["physical_response_abs"] for r in ordered[a].values()]
            result.append(pair_row(seed, a, "zero_response", "response_mae", x, y))
    return result


def pair_row(seed, a, b, field, values, base):
    values, base = np.asarray(values), np.asarray(base)
    delta = values - base
    return dict(
        seed=seed,
        mode=a,
        reference=b,
        metric=field,
        sites=len(values),
        value=float(values.mean()),
        reference_value=float(base.mean()),
        delta=float(delta.mean()),
        lower=int((delta < 0).sum()),
        higher=int((delta > 0).sum()),
        equal=int((delta == 0).sum()),
    )


def run(root, output, cpu):
    import psutil

    import jax_orchidee

    c, t = process_time(), perf_counter()
    proc = psutil.Process()
    require(proc.cpu_affinity() == [cpu], "CPU affinity")
    sites, sources, reports = report_receipts(root)
    weights, histories, saved, predictions, test, hashes, controls = {}, {}, {}, {}, {}, {}, {}
    for seed, r in reports.items():
        weights[seed], histories[seed] = weights_and_history(seed, r)
        saved[seed] = payload(r["fit_path"] / r["fit"]["predictions"]["file"], r["fit"]["predictions"]["sha"])
        require(set(saved[seed]) == set(head.VARIANTS), "saved prediction keys")
        shape = (58, 5, 730, 2)
        require(
            all(
                a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all() and (a >= 0).all()
                for a in saved[seed].values()
            ),
            "saved prediction arrays",
        )
        predictions[seed] = {k: np.empty_like(a) for k, a in saved[seed].items()}
        test[seed] = dict(
            target=np.empty(shape), lit=np.empty(shape, bool), old=np.empty(shape), train=np.empty((58, 5, 1460, 2))
        )
        hashes[seed] = {split: {key: hashlib.sha256() for key in r["fit"][split]} for split in ("train", "test")}
        controls[seed] = dict(
            seed=seed,
            cache=r["cache_sha"],
            fit=r["fit_sha"],
            trace=r["cache"]["trace"],
            cache_bytes=0,
            replay_arms=0,
            replay_elements=0,
            replay_mismatches=0,
            replay_max_abs=0.0,
            carbon_max_abs=0.0,
            negative_days=0,
            independently_sampled_arms=0,
            sample_max_abs=0.0,
            prediction_max_abs=0.0,
            prediction_elements=0,
        )
    # The sampler's array ordering is regenerated independently.
    rng = np.random.Generator(np.random.PCG64(7241))
    first = rng.integers(0, 24, size=(58, 2190))
    draws = np.stack((first, first + 24), axis=-1)
    for i, site in enumerate(sites):
        packets = {}
        ref, _, _, _ = sources[site]
        original = original_sample(site, sources[site], draws[i]) if site in SAMPLE else None
        for seed, r in reports.items():
            ctl = controls[seed]
            receipt = r["cache"]["receipts"][site]
            ticket = audit.read_json(r["trace_path"] / site / "site.json", r["trace"]["receipts"][site])
            require(
                ticket["site"] == site
                and ticket["case"] == receipt["case"] == ref["case"]
                and ticket["report"] == receipt["report"] == ref["report"]
                and ticket["reference"] == ref["arms"],
                "site lineage",
            )
            for arm in scoring.ARMS:
                x, old = receipt["arms"][arm], ticket["arms"][arm]
                require(
                    old["status"] == "ok" and x["forecast"] == old["sha"] and x["teacher"] == ref["arms"][arm],
                    "arm lineage",
                )
                check, checks = x["comparison"], x["audit"]
                require(
                    check["pass_all"]
                    and check["mismatch"] == 0
                    and check["max_abs"] <= 1e-8
                    and checks["last_clock"] == 140160
                    and max(checks["closure"].values()) < 1e-8,
                    "replay gate",
                )
                ctl["replay_arms"] += 1
                ctl["replay_elements"] += check["count"]
                ctl["replay_mismatches"] += check["mismatch"]
                ctl["replay_max_abs"] = max(ctl["replay_max_abs"], check["max_abs"])
                ctl["carbon_max_abs"] = max(ctl["carbon_max_abs"], max(checks["closure"].values()))
                ctl["negative_days"] += checks["negative_days"]
            packet = payload(r["cache_path"] / receipt["file"], receipt["sha"])
            cache.validate_arrays(packet, draws[i])
            ctl["cache_bytes"] += receipt["bytes"]
            require((r["cache_path"] / receipt["file"]).stat().st_size == receipt["bytes"], "packet file length")
            packets[seed] = packet
            for split, take in (("train", slice(None, 1460)), ("test", slice(1460, None))):
                for k, stream in hashes[seed][split].items():
                    stream.update(memoryview(np.ascontiguousarray(packet[k][:, take])).cast("B"))
            test[seed]["train"][i] = packet["target"][:, :1460]
            for k in ("target", "lit", "old"):
                test[seed][k][i] = packet[k][:, 1460:]
            if original is not None:
                index, air, target, lit = original
                np.testing.assert_array_equal(packet["target"], target)
                np.testing.assert_array_equal(packet["lit"], np.broadcast_to(lit, packet["lit"].shape))
                old = sample_old(site, r, ticket, index, air)
                difference = np.max(abs(packet["old"] - old))
                require(difference <= 1e-8, "sampled forecast qsurf")
                ctl["sample_max_abs"] = max(ctl["sample_max_abs"], float(difference))
                ctl["independently_sampled_arms"] += 5
            for mode in head.VARIANTS:
                x = packet["physical" if mode == "physical" else "x"][:, 1460:]
                prediction = numpy_predict(weights[seed][mode], x, mode)
                target = saved[seed][mode][i]
                np.testing.assert_allclose(prediction, target, atol=1e-10, rtol=1e-11)
                require(np.isfinite(prediction).all() and (prediction >= 0).all(), "recomputed head")
                predictions[seed][mode][i] = prediction
                ctl["prediction_max_abs"] = max(ctl["prediction_max_abs"], float(abs(prediction - target).max()))
                ctl["prediction_elements"] += prediction.size
        a, b = packets[43], packets[71]
        for k in ("slots", "target", "physical", "lit"):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(a["x"][..., :13], b["x"][..., :13])
        if i % 10 == 9 or i == 57:
            print("packet", i + 1, site, round(process_time() - c, 2), flush=True)
    tables = {k: [] for k in ("levels", "responses", "sites", "epochs")}
    gates = {}
    for seed, r in reports.items():
        ctl, f, v = controls[seed], r["fit"], test[seed]
        for split, streams in hashes[seed].items():
            require({k: h.hexdigest() for k, h in streams.items()} == f[split], "fit split input digests")
        ctl["schedule"] = check_schedule(seed, f, histories[seed], v["train"])
        ctl["train_samples"] = v["train"].size
        ctl["test_samples"] = v["target"].size
        ctl["lit_samples"] = int(v["lit"].sum())
        ctl["physical_positive_lit"] = int((v["lit"] & (v["target"] > head.THRESHOLD)).sum())
        ctl["physical_deficit_max"] = max(0.0, -float(v["target"].min()))
        # The sealed scores use the exact saved values. Recompute once from
        # these and once from NumPy's independently evaluated weights.
        result = scoring.score(seed, sites, scoring.ARMS, v["target"], v["old"], v["lit"], saved[seed])
        independent = scoring.score(seed, sites, scoring.ARMS, v["target"], v["old"], v["lit"], predictions[seed])
        require(result["gate"] == f["gate"] and independent["gate"]["pass"] == f["gate"]["pass"], "registered gate")
        for k in ("levels", "responses", "sites"):
            for a, b in zip(result[k], independent[k], strict=True):
                require(a.keys() == b.keys(), "score keys")
                for field, value in a.items():
                    if isinstance(value, float):
                        audit.close(value, b[field], (seed, k, field))
                    else:
                        require(value == b[field], (seed, k, field))
        primary_check(v["target"], v["old"], v["lit"], predictions[seed], independent)
        gates[seed] = result.pop("gate")
        result["epochs"] = [e for mode in head.VARIANTS for e in f["fits"][mode]["epochs"]]
        ctl["table_rows"] = sum(
            compare_table(r["fit_path"] / (k + ".tsv"), f["files"][k], values) for k, values in result.items()
        )
        require(
            ctl["replay_arms"] == 290
            and ctl["independently_sampled_arms"] == 10
            and ctl["train_samples"] == 846800
            and ctl["test_samples"] == 423400
            and ctl["prediction_elements"] == 5 * 423400,
            "complete audit",
        )
        ctl.update(
            cache_cpu_s=r["cache"]["cpu_s"],
            cache_wall_s=r["cache"]["wall_s"],
            cache_peak_mib=r["cache"]["peak_mib"],
            fit_cpu_s=f["cpu_s"],
            fit_wall_s=f["wall_s"],
            fit_peak_mib=f["peak_mib"],
        )
        for k, values in result.items():
            tables[k].extend(values)
    output.mkdir(parents=True, exist_ok=False)
    tables["comparisons"] = comparisons(tables["sites"])
    tables["audit"] = list(controls.values())
    files = {k: audit.save(output / ("BRIDGE_EXCESS_A_" + k.upper() + ".tsv"), rows) for k, rows in tables.items()}
    record = dict(
        source=audit.digest(Path(__file__)),
        protocol=head.PROTOCOL,
        controls=controls,
        gates=gates,
        files=files,
        cpu=cpu,
        python=sys.executable,
        module=jax_orchidee.__file__,
        numpy=np.__version__,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    (output / "complete.json").write_text(
        json.dumps(dict(run=audit.digest(output / "run.json"))) + "\n", encoding="utf8"
    )
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    run(args.root, args.output, args.cpu)

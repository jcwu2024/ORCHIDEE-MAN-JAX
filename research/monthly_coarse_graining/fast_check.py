"""Audit continuity, CPU cost, four-parameter tangents and external physical parameter recovery."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .fast_assim import DAYS, FIELDS, PARAMS, check, kernels, load, observations, solve
from .paired_cost import pin


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import CPU, write_csv

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "cpu x64")
    args.output.mkdir(parents=True, exist_ok=False)
    fn, diff = kernels()
    baseline = []
    results = []
    receipts = {}
    zero = np.ones(4)

    def forward(inputs, q):
        return check(tuple(map(np.asarray, fn(*inputs, q))))

    def score(case, meta, inputs, y, truth, active, kind, months, loss="linear", radius=0.1):
        path = args.output / (case + ".csv")
        rows = []
        for i in months:
            for j in range(4):
                rows.append(
                    dict(
                        site=meta["site"],
                        year=meta["start"] + i // 12,
                        month=i % 12 + 1,
                        variable=FIELDS[j],
                        value=y[i, j],
                        sigma=max(0.01, abs(y[i, j]) * 0.01),
                    )
                )
        write_csv(path, rows)
        obs = observations(path, meta)
        t = time.perf_counter()
        scale, report = solve(diff, inputs, obs, active, trust=radius, loss=loss)
        elapsed = time.perf_counter() - t
        verify(report["success"], case)
        row = dict(
            case=case,
            loss=loss,
            radius=radius,
            kind=kind,
            fit_s=elapsed,
            calls=report["fit_calls"],
            rank=report["rank"],
            chi0=report["start_chi2"],
            chi1=report["final_chi2"],
        )
        for k, name in enumerate(PARAMS):
            row[name + "_truth"] = truth[k]
            row[name + "_estimate"] = scale[k]
        results.append(row)
        print(case, scale, round(elapsed, 4), flush=True)

    def monthly(daily):
        v = np.add.reduceat(daily, np.cumsum((0, *DAYS[:-1])), axis=0)
        v[:, :2] /= np.array(DAYS)[:, None]
        return v

    for key in ("359b", "109", "285", "295", "year"):
        path = args.packs / key
        meta, *inputs = load(path)
        verify(sha((path / "checks.npz").read_bytes()) == meta["checks"], "baseline outputs")
        with np.load(path / "checks.npz") as z:
            ref = z["reference"]
            ends = z["ends"]
        receipts[key] = dict(inputs=meta["inputs"], checks=meta["checks"])
        control = np.concatenate(
            [
                monthly(np.column_stack((block[:, :2], x[:, 0], block[:, 2:])))
                for block, x in zip(ref.reshape(-1, 365, 5), inputs[2].reshape(-1, 365, 6), strict=True)
            ]
        )
        y, err, end = map(np.asarray, fn(*inputs, zero))
        np.testing.assert_allclose(y[:, :6], control, rtol=0, atol=1e-8)
        np.testing.assert_allclose(end, ends, rtol=0, atol=1e-8)
        jac, aux = diff(*inputs, zero)
        np.testing.assert_allclose(check(aux), y, rtol=0, atol=1e-8)
        elapsed = []
        for _ in range(5):
            t = time.perf_counter()
            forward(inputs, zero)
            t1 = time.perf_counter()
            diff(*inputs, zero)
            elapsed.append([t1 - t, time.perf_counter() - t1])
        f, g = np.median(elapsed, axis=0)
        row = dict(
            key=key,
            site=meta["site"],
            years=len(end),
            state=float(abs(end - ends).max()),
            monthly=float(abs(y[:, :6] - control).max()),
            mass=float(err.max()),
            fwd_s=f,
            ad_s=g,
        )
        baseline.append(row)
        print(key, row, flush=True)
        if key == "359b":
            truth = np.array([1.04, 0.95, 1.03, 1.05])
            score("twin", meta, inputs, forward(inputs, truth), truth, PARAMS, "synthetic", range(0, len(y), 12))
            grad = []
            # Check both signs along all axes away from the unperturbed trajectory.
            jac, _ = diff(*inputs, truth)
            for j, d in enumerate(np.eye(4)):
                step = 1e-6
                fd = (forward(inputs, truth + step * d) - forward(inputs, truth - step * d)) / (2 * step)
                for i in range(4):
                    rel = np.linalg.norm(fd[:, i] - jac[:, i, j]) / max(1e-10, np.linalg.norm(fd[:, i]))
                    grad.append(
                        dict(
                            param=PARAMS[j],
                            output=FIELDS[i],
                            h=step,
                            rel=rel,
                            maximum=abs(fd[:, i] - jac[:, i, j]).max(),
                        )
                    )
            write_csv(args.output / "fd.csv", grad)
        if key == "109":
            # Three full months from the common year-entry state. Keep the
            # remaining days as drivers only to reuse the one-year JIT.
            subset = (*inputs[:2], inputs[2][:365])
            src = args.root / "outputs/research/monthly_coarse_graining/delivery_20261217/control/109"
            for pct in (100, 90, 110):
                folder = src / str(pct)
                m = json.loads((folder / "run.json").read_bytes())
                blob = (folder / "daily.jsonl").read_bytes()
                verify(
                    m["site"] == meta["site"] and m["year"] == 1962 and m["daily_sha256"] == sha(blob), "109 provenance"
                )
                receipts[f"dry{pct}"] = sha(blob)
                records = [json.loads(v) for v in blob.splitlines()][:90]
                verify([v["day"] for v in records] == list(range(1, 91)), "109 dates")
                data = np.array([[r[k] for k in FIELDS[:4]] for r in records])
                external = np.add.reduceat(data, [0, 31, 59], axis=0)
                external[:, :2] /= np.asarray(DAYS[:3])[:, None]
                truth = np.array(m["parameters"])[[2, 3, 1, 0]] / inputs[1]
                np.testing.assert_allclose(truth, [1, 1, 1, pct / 100], rtol=0, atol=1e-12)
                if pct == 100:
                    np.testing.assert_allclose(external, y[:3, :4], atol=1e-8, rtol=0)
                else:
                    for loss in ("linear", "cauchy"):
                        score(
                            f"dry{pct}_{loss}",
                            meta,
                            subset,
                            external,
                            truth,
                            ["VCMAX25"],
                            "delivery",
                            range(3),
                            loss,
                            0.15,
                        )
        if key != "year":
            continue
        source = args.root / "outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff/annual/ordinary/runs"
        for arm in ("base", "a+2", "a-2", "v+3", "v-3"):
            folder = source / arm
            daily = (folder / "daily.json").read_bytes()
            run = (folder / "annual.json").read_bytes()
            m = json.loads(run)
            verify(
                m["production_source_commit"] == CPU
                and m["site"] == meta["site"]
                and m["year"] == meta["start"]
                and m["end_clock"] == 35040 + 17520,
                "handoff",
            )
            receipts[arm] = dict(daily=sha(daily), run=sha(run), clock=m["end_clock"], production=CPU)
            r = json.loads(daily)

            def total(keys):
                return sum(np.asarray(r[k]) for k in keys.split()) * 0.02

            a = total("LEAF_M SAP_M_AB HEART_M_AB AGR_SAP_ST_M AGR_HRT_ST_M AGR_SAP_PN_M AGR_HRT_PN_M")
            b = total("ROOT_M SAP_M_BE HEART_M_BE")
            external = monthly(np.column_stack((a, b, r["GPP"], r["NPP"])))
            truth = np.array([m["effective_driver_operands"][k + "__00014"] for k in PARAMS]) / inputs[1]
            if arm == "base":
                np.testing.assert_allclose(external, y[:, :4], atol=1e-8, rtol=0)
                np.testing.assert_allclose(truth, zero, atol=1e-12, rtol=0)
                continue
            idx = 0 if arm.startswith("a") else 3
            verify(np.count_nonzero(abs(truth - 1) > 1e-12) == 1 and truth[idx] != 1, "arm")
            score(arm, meta, inputs, external, truth, [PARAMS[idx]], "delivery", range(12))
    write_csv(args.output / "baseline.csv", baseline)
    write_csv(args.output / "recovery.csv", results)
    report = dict(
        source=sha(Path(__file__).read_bytes()),
        solver=sha(Path(__file__).with_name("fast_assim.py").read_bytes()),
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        receipts=receipts,
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - tic,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "packs", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())

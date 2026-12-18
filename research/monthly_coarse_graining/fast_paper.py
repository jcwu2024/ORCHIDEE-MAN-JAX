"""Fit younger age bins from the unstandardized paper table and score older ages separately."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .fast_assim import PARAMS, check, export, kernels, load, observations, solve
from .paired_cost import pin


def records(rows, meta):
    import numpy as np

    grouped = {}
    for row in rows:
        if row["Igrid"] != meta["site"] or not row["age"]:
            continue
        age = float(row["age"])
        if not age.is_integer() or not meta["start"] <= 1960 + age <= meta["end"]:
            continue
        for variable in ("AGB", "BGB"):
            if row[variable] and float(row[variable]) > 0:
                grouped.setdefault((int(age), variable), []).append(float(row[variable]))
    ages = sorted({a for a, _ in grouped})
    verify(len(ages) >= 3, "at least three age bins")
    cut = ages[2 * len(ages) // 3]
    for (age, key), measurements in sorted(grouped.items()):
        v = float(np.mean(measurements))
        yield dict(
            site=meta["site"],
            year=1960 + age,
            month=0,
            variable=key,
            value=v,
            sigma=max(5.0, 0.2 * v),
            age=age,
            count=len(measurements),
            split="fit" if age < cut else "older",
        )


def pooled(scores, ages):
    """One vote per age-variable pair. Report stock errors separately as well."""
    import numpy as np

    for split in ("fit", "older"):
        for key in ("all", "AGB", "BGB"):
            rows = [r for r in ages if r["split"] == split and (key == "all" or r["variable"] == key)]
            if not rows:
                continue
            out = dict(split=split, variable=key, n=len(rows), sites=len({r["site"] for r in rows}))
            for i, field in enumerate(("baseline", "posterior")):
                d = np.array([r[field] - r["value"] for r in rows])
                z = d / np.array([r["sigma"] for r in rows])
                out[f"rmse{i}"] = np.mean(d * d) ** 0.5
                out[f"chi{i}"] = z @ z
            if key == "all":
                subset = [s for s in scores if s["split"] == split]
                out["sites_lower_rmse"] = sum(s["rmse1"] < s["rmse0"] for s in subset)
                out["sites_lower_chi"] = sum(s["chi1"] < s["chi0"] for s in subset)
            yield out


def run(args):
    tic = time.perf_counter()
    pin(args.cpu)
    import jax
    import numpy as np
    import scipy

    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    from .audit_v6 import write_csv

    verify(jax.config.x64_enabled and jax.default_backend() == "cpu", "CPU")
    fn, diff = kernels()
    source = args.root / "fortran_run_scripts/paper_250919/dt_obs_gf_extglo.csv"
    with source.open(encoding="utf-8-sig") as stream:
        data = list(csv.DictReader(stream))
    args.output.mkdir(parents=True, exist_ok=False)
    scores = []
    ages = []
    sites = {}
    for name in args.names:
        verify(Path(name).name == name and name not in (".", ".."), "pack name")
        meta, *inp = load(args.packs / name)
        dest = args.output / name
        dest.mkdir()
        rec = list(records(data, meta))
        sets = {}
        for split in ("fit", "older"):
            path = dest / (split + ".csv")
            write_csv(path, [r for r in rec if r["split"] == split])
            sets[split] = observations(path, meta)
        baseline = check(tuple(map(np.asarray, fn(*inp, np.ones(4)))))
        # Only years through the last fitting observation need sensitivities.
        years = max(r["year"] for r in rec if r["split"] == "fit") - meta["start"] + 1
        fit_inputs = (*inp[:2], inp[2][: 365 * years])
        diff(*fit_inputs, np.ones(4))
        t = time.perf_counter()
        theta, report = solve(diff, fit_inputs, sets["fit"], args.fit, prior=0.1)
        final = check(tuple(map(np.asarray, fn(*inp, theta))))
        elapsed = time.perf_counter() - t
        export(dest, meta["start"], final)
        # Read the archived Fortran estimates only after optimization.
        paper = resolve_paper_landpoint_reference(args.root, meta["site"]).modelout_csv
        with paper.open(encoding="utf-8-sig") as stream:
            lookup = {float(r["age"]): r for r in csv.DictReader(stream) if r["age"] and r["Igrid"] == meta["site"]}
        for split, (select, y, sigma) in sets.items():
            before, after = select(baseline), select(final)
            for row, a, b in zip([r for r in rec if r["split"] == split], before, after, strict=True):
                original = float(lookup[row["age"]][row["variable"] + "_model"])
                row.update(baseline=a, posterior=b, fortran_baseline=original, baseline_error=a - original)
            scores.append(
                dict(
                    site=meta["site"],
                    split=split,
                    n=len(y),
                    rmse0=np.mean((before - y) ** 2) ** 0.5,
                    rmse1=np.mean((after - y) ** 2) ** 0.5,
                    chi0=np.sum(((before - y) / sigma) ** 2),
                    chi1=np.sum(((after - y) / sigma) ** 2),
                    fit_seconds=elapsed,
                    converged=report["success"],
                )
            )
        write_csv(dest / "ages.csv", rec)
        ages.extend(rec)
        sites[name] = dict(
            site=meta["site"],
            inputs=meta["inputs"],
            modelout=sha(paper.read_bytes()),
            max_baseline_error=max(abs(r["baseline_error"]) for r in rec),
            fit_years=years,
            years=meta["end"] - meta["start"] + 1,
            theta=theta.tolist(),
            estimate=(inp[1] * theta).tolist(),
            **report,
        )
        print(name, theta, report["message"], elapsed, flush=True)
    write_csv(args.output / "scores.csv", scores)
    write_csv(args.output / "pooled.csv", list(pooled(scores, ages)))
    report = dict(
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        scipy=scipy.__version__,
        table=sha(source.read_bytes()),
        sites=sites,
        source=sha(Path(__file__).read_bytes()),
        solver=sha(Path(__file__).with_name("fast_assim.py").read_bytes()),
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - tic,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    if not all(row["converged"] for row in scores):
        raise SystemExit("fit did not converge; inspect scores.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "packs", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    cli.add_argument("--names", nargs="+", default=["285", "295"])
    cli.add_argument("--fit", nargs="+", choices=PARAMS, default=list(PARAMS[:2]))
    run(cli.parse_args())

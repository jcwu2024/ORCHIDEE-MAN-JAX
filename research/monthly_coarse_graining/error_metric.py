"""Fit a fixed second moment of forecast errors using completed training sites only."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_fit as fit
from . import daily_inverse as inverse
from . import shared_assess as assess
from . import shared_data as data
from . import shared_inverse as shared
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = tuple(dict.fromkeys(shared.SOURCES + ("error_metric",)))
PRIOR = (inverse.UPPER - inverse.LOWER) / 4
SIZE = 26 * (shared.CALIBRATION_DAYS // 365)


def moment(residuals):
    """Each site contributes its mean over five ordinary arms. No bias subtraction."""
    r = np.asarray(residuals, dtype=np.float64)
    if r.ndim != 3 or not r.shape[0] or r.shape[1:] != (len(fit.FIT_ARMS), SIZE) or not np.isfinite(r).all():
        raise ValueError("expected finite sites x ordinary arms x observations")
    x = r.reshape(-1, SIZE)
    matrix = np.eye(SIZE) + x.T @ x / len(x)
    return matrix, np.linalg.cholesky(matrix)


def whiten(prediction, jacobian, target, sigma, lower):
    """Return the weighted residual (zero target) and its Jacobian."""
    from scipy.linalg import solve_triangular

    dy = (np.asarray(prediction) - target) / sigma
    dj = np.asarray(jacobian) / sigma[:, None]
    joined = solve_triangular(lower, np.column_stack((dy, dj)), lower=True)
    return joined[:, 0], joined[:, 1:]


def solve(model, target, sigma, kind, lower=None):
    """Preserve the original forward, analytic four directions and bounded solver."""
    if kind not in ("metric", "prior", "physical"):
        raise ValueError("unknown estimator")
    q0 = np.ones(4)
    if kind != "metric":
        verify(lower is None, "unexpected covariance")
        return inverse.solve(model, target, sigma, q0, 40, PRIOR if kind == "prior" else None)
    verify(lower is not None and lower.shape == (len(target), len(target)), "missing error factor")

    def predict(q):
        (values, j), timing = model(q)
        return whiten(values, j, target, sigma, lower), timing

    return inverse.solve(predict, np.zeros_like(target), np.ones_like(sigma), q0, 40, PRIOR)


def projection(path, digest):
    verify(sha(path.read_bytes()) == digest, "changed archive")
    with np.load(path, allow_pickle=False) as z:
        clock = z["clock"]
        obs = z["obs"]
    verify(obs.shape == (shared.CHECK_DAYS, 6) and np.isfinite(obs).all(), "daily packet")
    np.testing.assert_array_equal(clock, 35040 + 48 * np.arange(1, shared.CHECK_DAYS + 1))
    return np.asarray(inverse.observe(obs[: shared.CALIBRATION_DAYS]))


def selected(freeze):
    plan = json.loads(freeze.read_bytes())
    name = plan["decision"]["winner"]
    key = plan["validation"][name]["candidate"]
    verify(plan["names"][0] == name and plan["authorized"][0] == key, "validation winner")
    return name, key, assess.guard("test", key, freeze)


def training_report(panel, folder, fit_path):
    record = json.loads((folder / "complete.json").read_bytes())
    verify(record["group"] == "train", "training only")
    raw = (folder / "run.json").read_bytes()
    verify(sha(raw) == record["run"], "training report changed")
    r = json.loads(raw)
    roster = data.roster(panel, "train")
    key = r["candidate"]
    verify(
        r["roster"] == roster and roster["prefix"] is None and Path(r["fit_path"]).resolve() == fit_path.resolve(),
        "training population",
    )
    ck = assess.provenance(fit_path, None, roster)
    meta = json.loads((fit_path / "run.json").read_bytes())
    weight = fit_path / meta["checkpoints"][str(ck["step"])]["file"]
    verify(sha(weight.read_bytes()) == ck["weights"] and key["fit"] == ck, "final training checkpoint")
    verify(key["source"] == scripts(tuple(key["source"])) and key["protocol"] == assess.protocol(), "forecast changed")
    verify(list(r["sites"]) == [s["site"] for s in roster["rows"]], "incomplete training population")
    return r, record["run"]


def residuals(panel, folder, report):
    selected_sites, values, excluded = [], [], {}
    for row in report["roster"]["rows"]:
        code = row["site"]
        run = report["sites"][code]
        if row["status"] != "admitted" or run["status"] != "ok":
            excluded[code] = run["status"]
            continue
        verify(set(row["arms"]) == set(run["arms"]) == set(fit.FIT_ARMS), "non-training arms")
        items = []
        for arm in fit.FIT_ARMS:
            packet = run["arms"][arm]
            verify(packet["status"] == "ok", "incomplete site")
            truth = projection(panel / "labels" / code / (arm + ".npz"), row["arms"][arm])
            predicted = projection(folder / code / (arm + ".npz"), packet["daily"])
            items.append((predicted - truth) / inverse.normalize(truth))
        selected_sites.append(code)
        values.append(np.stack(items))
    verify(len(values) > 0, "no complete sites")
    return np.stack(values), selected_sites, excluded


def load(folder, key, freeze):
    raw = (folder / "run.json").read_bytes()
    r = json.loads(raw)
    verify(
        json.loads((folder / "complete.json").read_bytes()) == dict(run=sha(raw), group="train")
        and r["source"] == scripts(SOURCES)
        and r["candidate"] == key
        and r["freeze"] == freeze
        and r["selection"] == data.SELECTION
        and r["arms"] == list(fit.FIT_ARMS)
        and r["prior"] == PRIOR.tolist()
        and len(r["sites"]) == len(set(r["sites"])) > 0,
        "error model identity",
    )
    a = package.read_npz(folder / "error.npz", r["archive"])
    verify(len(a["residuals"]) == len(r["sites"]), "error dataset")
    cov, lower = moment(a["residuals"])
    np.testing.assert_allclose(a["covariance"], cov, atol=1.0e-12, rtol=1.0e-13)
    np.testing.assert_allclose(a["factor"], lower, atol=1.0e-12, rtol=1.0e-13)
    return a["factor"], sha(raw)


def run(args):
    tick, work = perf_counter(), process_time()
    proc, ident = runtime(args)
    r = dict(**identity(args), runtime=ident, selection=data.SELECTION, source=scripts(SOURCES))
    report, digest = training_report(args.panel, args.training, args.fit)
    key = report["candidate"]
    verify(key["physics"] == r["physics"], "physical tree")
    frozen = None
    if args.freeze:
        name, chosen, frozen = selected(args.freeze)
        verify(key == chosen, "fit must be validation winner")
        r["winner"] = name
    x, sites, excluded = residuals(args.panel, args.training, report)
    cov, lower = moment(x)
    args.output.mkdir(parents=True, exist_ok=False)
    saved = package.save_npz(args.output / "error.npz", dict(residuals=x, covariance=cov, factor=lower))
    eigen = np.linalg.eigvalsh(cov)
    verify(
        sha((args.training / "run.json").read_bytes()) == digest and r["source"] == scripts(SOURCES), "inputs changed"
    )
    r.update(
        training=digest,
        candidate=key,
        freeze=frozen,
        arms=list(fit.FIT_ARMS),
        sites=sites,
        excluded=excluded,
        prior=PRIOR.tolist(),
        archive=saved,
        trace=float(np.trace(cov)),
        eigenvalues=eigen.tolist(),
        diagonal=np.diag(cov).tolist(),
        mean=x.mean((0, 1)).tolist(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        cpu_s=process_time() - work,
        wall_s=perf_counter() - tick,
    )
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))
    _, check = load(args.output, key, frozen)
    print("sites", len(sites), "excluded", excluded, "eigenvalues", eigen[0], eigen[-1], "run", check, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "fit", "training", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--cpu", default=4, type=int)
    run(parser.parse_args())

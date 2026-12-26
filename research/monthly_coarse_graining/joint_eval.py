"""Frozen D7 endpoints on train blocks only. The reference in every score is full JAX."""

import csv

import numpy as np

from . import expand_baseline, joint_fit, large_eval, large_eval_report
from . import joint_common as jc
from . import joint_plan as plan
from . import large_eval_core as core
from . import multisoil_common as common
from . import teacher50_store as store
from .delivery_capture import sha, verify
from .large_eval_score import MODES

MODELS = ("M96", "S", "B", "A", "C")
PANELS = {"prior": (*plan.OLD, plan.HARD), "new": tuple(plan.SITES)}
SOURCES = tuple(dict.fromkeys((*joint_fit.SOURCES, *large_eval.SOURCES, "large_eval_report", "joint_eval")))
ORIGINAL = "c18a2a46ee84c49a46d97d3d2201326f47ae91266a635dc7725654cc6ca74ee5"
HISTORY = "8e634b7a11baed9e52c3f76851fcdcbf56afa5d23b2ef5bda598f1a08a43bf3d"
COLUMNS = ("AGB", "BGB", "GPP", "NPP", "resp_maint", "resp_growth")
PROCESS = ("humrel", "qsurf", "shumdiag", "stempdiag")


def table(file, digest):
    raw = (plan.HERE / file).read_bytes()
    verify(sha(raw) == digest, "published comparison table")
    return list(csv.DictReader(raw.decode("utf8").splitlines(), delimiter="\t"))


def exposure():
    train = {r["site"]: int(r["last"]) for r in table("TEACHER_BULK_SITES.tsv", ORIGINAL) if r["reason"] == "OK"}
    seen = {s: train[s] for s in jc.SITES if s in train}
    verify(len(train) == 78 and set(seen) == {"021.0-111.0", "101.0-117.0", "319.0-073.0"}, "D4 coverage")
    verify(not set(train).intersection(plan.UNSEEN + plan.EXTRA), "pretrained site in D7 diagnostic")
    return seen


def d6_match(site, mode, physical, predicted):
    rows = [r for r in table("EXPAND_ANNUAL.tsv", HISTORY) if r["site"] == site]
    verify([int(r["year"]) for r in rows] == list(store.YEARS), "D6 annual history")
    suffix = mode if rows[0]["pair_ok"] == "1" else "direct_" + mode
    checks = {}
    for tag, series in (("native", physical), (suffix, predicted)):
        prior = np.array([[float(r[f"{k}_{tag}"]) for k in COLUMNS] for r in rows])
        np.testing.assert_allclose(prior, series, atol=1e-8, rtol=0)
        checks[tag] = float(np.max(abs(series - prior)))
    return checks


def process(boundary, target):
    """End vs end: daily_fit.sample already moves entry humidity by one half-hour."""
    result = np.empty((50, len(PROCESS), 2))
    for i, name in enumerate(PROCESS):
        a, b = (np.asarray(getattr(t, name)) for t in (boundary, target))
        verify(a.shape == b.shape and len(a) == jc.DAYS, "unmatched boundary")
        for k in range(50):
            sl = slice(k * 365, (k + 1) * 365)
            delta = a[sl] - b[sl]
            result[k, i] = abs(delta).mean(), delta.mean()
    verify(np.isfinite(result).all(), "nonfinite process residuals")
    return result


def reference(root, row):
    path = root / jc.OUT / "use" / f"{row['site']}-{row['attempt']:02}" / "reference.npz"
    a = store.pkg.read_npz(path, row["reference"])["native"]
    verify(a.shape == (jc.DAYS, 10), "reference days")
    target = a[:, :6].copy()
    large_eval_report.observations(target)
    return core.annual(target)


def model(root, name):
    verify(name in MODELS, "unknown endpoint")
    p, norm = joint_fit.frozen(root)
    if name == "M96":
        return core.Runner(p, norm), dict(model=name, step=1404, package=joint_fit.PACKAGE), {}
    _, r, token, _ = joint_fit.released(root, name)
    p, _, link = joint_fit.restore(root, name, norm, pin=token)
    used = {x[-1] for x in r["binding"]["order"]}
    verify(used <= set(plan.OLD + plan.EXTRA) and not used.intersection(plan.UNSEEN), "unexpected fit exposure")
    verify(jc.fingerprint(norm) == r["binding"]["normalization"], "normalization changed")
    return core.Runner(p, norm), link, {s: r["binding"]["panels"][s] for s in used}


def evaluate(args, record):
    verify(common.CAMPAIGN == plan.NAME, "D7 only")
    seen = exposure()
    runner, model_id, fitted = model(args.root, args.model)
    original = expand_baseline.frozen(args.root)[0]["original"] if args.model == "M96" else None
    record.update(model=model_id, panel=args.panel, columns=COLUMNS, process=PROCESS, sites={})
    for site in PANELS[args.panel]:
        row, pin = jc.use(args.root, site)
        verify(row["runtime"] == record["runtime"] and fitted.get(site, pin) == pin, "unmatched example")
        out = record["sites"][site] = dict(
            use=pin,
            group=jc.group(site),
            njsc=row["njsc"],
            pretrained_through=seen.get(site),
            joint_fit=site in fitted,
            strict_pair=row["strict"],
            supervision=row["supervision"],
            modes={},
        )
        path = args.output / site
        path.mkdir()
        joint_fit.capacity(args.root, 2 * 2**30)
        ref = reference(args.root, row)
        ex = jc.example(args.root, site, row)
        if original is not None:
            expand_baseline.check_transfer({"transfer": runner, "original": original}, ex.case.site)
        for mode in MODES:
            signed = mode == "signed"
            call, obs, boundary = runner.forecast(ex.case, signed=signed)
            result = out["modes"][mode] = dict(call=call, digest=None)
            np.testing.assert_array_equal(call["parameters"], row["params"])
            verify(call["initial_clock"] == 0, "autonomous origin")
            ok = large_eval.admissible(call, obs, boundary, signed, jc.DAYS)
            if original is not None and row["njsc"] == 2:
                result["original"] = expand_baseline.control(original, ex.case, signed, call, obs, boundary)
            print(args.model, site, mode, call["status"], call["call"], flush=True)
            if not ok:
                continue
            large_eval_report.observations(obs, call)
            annual = core.annual(obs)
            residual = process(boundary, ex.sample.target)
            result["digest"] = store.saved(path / (mode + ".npz"), dict(obs=obs, annual=annual, process=residual))
            result["error"] = expand_baseline.errors(annual[:, :2], ref[:, :2])
            if args.model == "M96" and row["provider"] == jc.D6:
                result["prior_control"] = d6_match(site, mode, ref, annual)
            del obs, boundary
        del ex


if __name__ == "__main__":
    parser = jc.parser(__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--panel", choices=PANELS, required=True)
    args = parser.parse_args()
    name = f"{args.panel}-{args.model}-{args.attempt:02}"
    jc.job(args, "forecast", args.root / jc.OUT / "eval" / name, SOURCES, evaluate)

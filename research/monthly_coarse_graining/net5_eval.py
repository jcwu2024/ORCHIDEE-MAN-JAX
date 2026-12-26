"""D8. Admit only the prescribed terminal fit, then score both entrances of the same 19 stations."""

import numpy as np

from . import joint_common as jc
from . import joint_eval as ev
from . import joint_fit as old
from . import joint_scores as scores
from . import large_checkpoint as ck
from . import net5_common as study
from . import net5_fit, net5_loss, shared_fit
from . import teacher50_store as store
from .delivery_capture import sha, verify

SOURCES = (*study.SOURCES, "joint_scores", "net5_eval")


def trace(history, binding):
    """Check entire draw order, constants, checks and teacher-only scales."""
    verify(len(history) == len(binding["order"]) == old.TOTAL, "incomplete history")
    scales = {}
    for i, row in enumerate(history):
        site = row["key"][-1]
        verify(
            row["key"] == binding["order"][i]
            and row["step"] == i + 1
            and row["days"] == jc.DAYS
            and row["summary"][7] < 1e-8
            and len(row["terms"]) == 15,
            "G update",
        )
        scale = scales.setdefault(site, row["scale"])
        verify(
            len(scale) == len(row["net5"]) == 2 and scale == row["scale"] and min(scale) >= net5_loss.FLOOR,
            "station scale changed",
        )
        values = np.r_[row["terms"], row["summary"], row["net5"], row["scale"], row["grad_norm"], row["update_norm"]]
        verify(np.isfinite(values).all() and min(row["net5"]) >= 0, "training values")
        base = np.mean(row["terms"][:5]) + np.mean(row["terms"][5:])
        np.testing.assert_allclose(
            [base, base + net5_loss.WEIGHT * np.mean(row["net5"])],
            [row["original"], row["loss"]],
            rtol=1e-12,
            atol=1e-12,
        )
    verify(set(scales) == set(study.TRAIN), "G training sites")
    return scales


def endpoint(root, attempt, pin):
    folder = root / study.OUT / f"fit-{attempt:02}"
    run, token = study.receipt(folder, "fit", study.SOURCES, pin)
    samples, pins = study.uses(root, study.TRAIN, run["runtime"])
    _, norm = old.frozen(root)
    a, c = net5_fit.control(root, run, norm, samples, pins)
    b = run["binding"]
    want = dict(
        c[1]["binding"],
        arm="G",
        parent=None,
        protocol=study.PROTOCOL,
        control=c[2],
        source=run["source"],
        growth=dict(weight=net5_loss.WEIGHT, fraction=net5_loss.FRACTION, floor=net5_loss.FLOOR, windows=46),
    )
    verify(
        b == want
        and ck.fingerprint(b) == run["signature"]
        and run["completed"] == old.TOTAL
        and run["replay"]["C"] == c[2]
        and run["replay"]["A"] == a[2]
        and [i["step"] for i in run["replay"]["checks"]] == [1, 141],
        "unmatched G arm",
    )
    rows = ck.history(folder, old.TOTAL, run["last"]["history"])
    scales = trace(rows, b)
    verify(run["duality"] == rows[0]["duality"], "duality missing")
    np.testing.assert_allclose(run["duality"]["reverse"], run["duality"]["forward"], rtol=1e-7, atol=1e-9)
    for step, stamp in run["checkpoints"].items():
        loc = folder / ck.name(int(step))
        meta, _ = store.sealed(loc, stamp)
        verify(
            meta["signature"] == run["signature"]
            and meta["step"] == int(step)
            and meta["history"] == ck.fingerprint(rows[: int(step)]),
            "G checkpoint",
        )
        for k in ("network", "adam"):
            verify(sha((loc / (k + ".npz")).read_bytes()) == meta[k], "checkpoint file")
            if step == "0":
                verify(meta[k] == run["replay"]["zero"][k], "changed start")
            if step == "140":
                verify(meta[k] != run["replay"]["fork"][k], "G used old branch")
    init, _ = shared_fit.optimizer(old.RATE)
    (p, _), final = net5_fit.read_step((folder, run, token, rows), old.TOTAL, norm, init)
    verify(all(run["last"][k] == final[k] for k in final), "G final")
    link = dict(model="G", release=token, attempt=attempt, step=old.TOTAL, checkpoint=run["last"]["digest"], **final)
    return ev.core.Runner(p, norm), link, scales


def controls(root, proof):
    """Use the exact D7 forecasts and receipts. Never refit C or select another checkpoint."""
    pins = study.run_pins()
    out = {}
    for panel in ev.PANELS:
        path = f"eval/{panel}-C-01"
        r, token = jc.receipt(root / jc.OUT / path, "forecast", pins[path])
        verify(
            r["source"] == study.common.scripts(ev.SOURCES) and r["model"]["release"] == pins["fit/C-01"],
            "old evaluation code or fit",
        )
        verify(scores.read_panel(root, panel, "C", proof)["release"] == token, "D7 prediction receipt")
        out[panel] = token
    return out


def label_scales(obs):
    """Independent NumPy verification of the two target-only scales."""
    years = np.asarray(obs).reshape(50, 365, 6)[:, -1, 2:4]
    windows = np.diff(np.vstack((np.zeros(2), years)), axis=0)
    delta = np.stack([windows[i : i + 5].sum(0) for i in range(46)])
    return np.maximum(0.25, 0.10 * np.sqrt(np.mean(delta**2, axis=0)))


def evaluate(args, record):
    runner, link, scales = endpoint(args.root, args.fit_attempt, args.fit_pin)
    prior = {}
    record.update(model=link, control=controls(args.root, prior), sites={})
    samples, pins = study.uses(args.root, jc.SITES, record["runtime"])
    seen = ev.exposure()
    for site in jc.SITES:
        source = samples[site]
        old.capacity(args.root, 2 * 2**30)
        output = args.output / site
        output.mkdir()
        item = record["sites"][site] = dict(use=pins[site], training=site in scales, d4=seen.get(site), modes={})
        ex = jc.example(args.root, site, source)
        if site in scales:
            np.testing.assert_allclose(label_scales(ex.obs), scales[site], rtol=1e-12, atol=1e-12)
        for mode in ev.MODES:
            verify(prior[site, "C", mode]["use"] == pins[site], "unmatched prior")
            signed = mode == "signed"
            call, obs, boundary = runner.forecast(ex.case, signed=signed)
            result = item["modes"][mode] = dict(call=call, digest=None)
            ok = ev.large_eval.admissible(call, obs, boundary, signed, jc.DAYS)
            verify(ev.large_eval_report.validate_call(call, "full", mode, source["params"]) == ok, "admission mismatch")
            print("G", site, mode, call["status"], call["call"], flush=True)
            if ok:
                ev.large_eval_report.observations(obs, call)
                data = dict(obs=obs, annual=ev.core.annual(obs), process=ev.process(boundary, ex.sample.target))
                result["digest"] = store.saved(output / (mode + ".npz"), data)
                del data
            del obs, boundary
        del ex


if __name__ == "__main__":
    cli = jc.parser(__doc__)
    cli.add_argument("--fit-attempt", type=int, default=1, choices=range(1, 10))
    cli.add_argument("--fit-pin", required=True)
    study.job(cli.parse_args(), "forecast", SOURCES, evaluate)

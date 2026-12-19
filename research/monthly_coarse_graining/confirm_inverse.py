"""Frozen daily hybrid inversion on independent blocks, including true no-change controls.

One estimator per process. The solver receives only a prepared three-year
hybrid callable and the synthetic observation vector and its assumed errors.
A separate six-year physical replay starts from the unchanged archive state.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import confirm_labels, error_inverse
from . import confirm_protocol as protocol
from . import daily_inverse as inv
from . import error_metric as metric
from . import shared_assess as assess
from . import shared_data as data
from . import shared_inverse as shared
from .compact_package import flatten
from .compact_run import PARAMS, audit, execute, interval
from .daily_fit import labels
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SELECTION = "3ef8b59ee1f550097f663d0090fb8af2c668799e855dd7a62c5f0e23f1aa11b6"
SOURCES = tuple(dict.fromkeys(error_inverse.SOURCES + confirm_labels.SOURCE_NAMES + ("confirm_inverse",)))
CAL = shared.CALIBRATION_DAYS
DAYS = shared.CHECK_DAYS
NUMERIC_ERRORS = (ValueError, AssertionError, FloatingPointError, RuntimeError, np.linalg.LinAlgError)


def contract(args, physics):
    verify(args.kind in protocol.MODES and physics == protocol.PHYSICS, "confirmation method or physical tree")
    name, key, frozen = metric.selected(args.freeze)
    verify(
        name == "roots_joint" and frozen == protocol.FREEZE and key["fit"]["weights"] == protocol.WEIGHTS,
        "confirmation freeze",
    )
    roster = data.roster(args.training_panel, "train")
    ck = assess.provenance(args.fit, None, roster)
    backend = error_inverse.backend_class(key["backend"])
    verify(assess.fingerprint(backend.name, ck, physics, scripts(backend.sources)) == key, "weight or model change")
    _, moment = metric.load(args.metric, key, frozen)
    verify(moment == protocol.MOMENT, "training moment change")
    plan, selected = protocol.read(args.panel)
    verify(
        selected == SELECTION and Path(plan["root"]).resolve() == args.root.resolve(), "unexpected confirmation draw"
    )
    verify(
        plan["calibration_days"] == CAL and plan["days"] == DAYS and plan["budget"] == 40,
        "observation or replay period",
    )
    proof, digest = confirm_labels.roster(args.panel)
    verify(proof["selection"] == selected, "input mismatch")
    rows = list(proof["sites"].values())
    return dict(
        group="confirm",
        winner=name,
        candidate=key,
        freeze=frozen,
        metric=moment,
        method=args.kind,
        prior=plan["prior"] if args.kind == "metric" else None,
        selection=selected,
        labels=digest,
        inputs=proof["inputs"],
        protocol=plan["protocol"],
        roster=dict(group="confirm", rows=rows),
        sites=[row["site"] for row in rows if row["status"] == "admitted"],
        trials=plan["trials"],
        tags=shared.expected_tags(protocol.ARMS, plan["noise"]),
        bounds=plan["bounds"],
        source=scripts(SOURCES),
        cpu=args.cpu,
        days=CAL,
        check_days=DAYS,
        budget=plan["budget"],
        root=str(args.root.resolve()),
        training_panel=str(args.training_panel.resolve()),
        fit=str(args.fit.resolve()),
        panel=str(args.panel.resolve()),
    )


def reference(panel, row, case, arm, trial):
    values, proof = labels(panel / "labels" / row["site"], case.origin, arm, case.days)
    verify(proof["report"] == row["run"] and proof["daily"] == row["arms"][arm], "changed physical trajectory")
    np.testing.assert_array_equal(proof["parameters"], case.params * np.asarray(trial["multipliers"][arm]))
    obs = values["obs"]
    verify(obs.shape == (DAYS, 6) and np.isfinite(obs).all(), "complete daily truth")
    return obs, proof


def targets(truth, trial, arm, noise):
    verify(arm in protocol.ARMS and noise in (0, 1), "fixed label arm and noise")
    clean = np.asarray(inv.observe(truth[:CAL]))
    sigma = inv.normalize(clean)
    seed = trial["seeds"][arm]
    normal = np.random.default_rng(seed).normal(size=clean.shape)
    return seed, clean, sigma, clean + normal * sigma * noise


def estimate(predict, y, sigma, kind, lower):
    if kind == "main":
        verify(lower is None, "unweighted inverse does not take the training metric")
        return inv.solve(predict, y, sigma, np.ones(4), 40)
    verify(kind == "metric" and lower is not None, "training moment required")
    return metric.solve(predict, y, sigma, kind, lower)


def physical(q, site, initial, baseline, days):
    from .compact_model import integrate

    values = baseline * q
    end, daily = integrate(site, initial, values, days)
    return end, daily, values


def checked_replay(exe, q, operands, case):
    import jax

    result, cost = execute(exe, q, *operands)
    end, daily, values = jax.device_get(result)
    np.testing.assert_array_equal(values, q * case.params)
    fields = flatten(daily)
    np.testing.assert_array_equal(fields["clock"], case.days.end_clock)
    summary = audit(fields, case.state, end, 0, 1963)
    return (
        dict(obs=fields["obs"], clock=fields["clock"], physical_parameters=values, multipliers=q),
        cost,
        summary["closure"],
    )


def score(item, actual, base, truth, clean, sigma, observed):
    verify(
        base.shape == truth.shape == actual.shape == (DAYS, 6) and np.isfinite(actual).all(), "physical replay shape"
    )
    item.update(
        baseline_physical=inv.physical_error(base, truth, clean, sigma, CAL),
        fitted_physical=inv.physical_error(actual, truth, clean, sigma, CAL),
        fitted_physical_noisy_cost=inv.physical_error(actual, truth, observed, sigma, CAL)["objective"],
    )


def trial_result(folder, tag, kind, inputs, case, trial, arm, noise, truth, receipt, base):
    predict, lower, replay, args_p = inputs
    seed, clean, sigma, observed = targets(truth, trial, arm, noise)
    row = dict(arm=arm, noise=noise, seed=seed, reference=receipt, observations=observed.tolist(), sigma=sigma.tolist())
    try:
        result = estimate(predict, observed, sigma, kind, lower)
        row["diagnostics"] = result
        q = np.asarray(result["q"])
        verify(q.shape == (4,) and np.all(q >= inv.LOWER) and np.all(q <= inv.UPPER), "estimated multipliers")
        params = q * case.params
        row["physical_parameters"] = params.tolist()
        fields, cost, closure = checked_replay(replay, q, args_p, case)
        actual = fields["obs"]
        score(row, actual, base, truth, clean, sigma, observed)
        expected = np.asarray(trial["multipliers"][arm])
        row.update(
            expected=expected.tolist(), relative_error_percent=((q / expected - 1.0) * 100).tolist(), replay_cost=cost
        )
        digest = shared.save_replay(folder / (tag + ".npz"), fields)
        row.update(status="ok", archive=digest, closure=closure)
    except NUMERIC_ERRORS as exc:
        row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return row


def restore(folder, record):
    raw = (folder / "run.json").read_bytes()
    old = json.loads(raw)
    verify(
        old["contract"] == record["contract"]
        and old["physics"] == record["physics"]
        and old["runtime"] == record["runtime"]
        and not (folder / "complete.json").exists(),
        "resume identity",
    )
    valid = record["contract"]
    for site, entry in old["sites"].items():
        results = entry.get("results", {})
        verify(
            not results or (site in valid["sites"] and list(results) == valid["tags"][: len(results)]), "resume order"
        )
        for tag, item in results.items():
            if item["status"] == "ok":
                verify(sha((folder / site / (tag + ".npz")).read_bytes()) == item["archive"], "physical replay changed")
    record.update(
        sites=old["sites"],
        previous_report=sha(raw),
        prior_cpu_s=old["cpu_s"],
        prior_wall_s=old["wall_s"],
        peak_mib=old["peak_mib"],
    )


def run(args):
    start, cpu = perf_counter(), process_time()
    verify(shared.available_virtual() > 9 * 2**30, "available commit")
    proc, ident = runtime(args)
    import jax
    import scipy

    verify(
        all(
            os.environ.get(k) == "1"
            for k in ("PJRT_NPROC", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        "single thread",
    )
    r = dict(
        **identity(args),
        runtime=ident,
        scipy=scipy.__version__,
        parameter_names=PARAMS,
        channels=inv.CHANNELS,
        sites={},
    )
    c = r["contract"] = contract(args, r["physics"])
    key = c["candidate"]
    backend = error_inverse.backend_class(key["backend"])
    model = backend(args.fit, key["fit"])
    lower = metric.load(args.metric, key, c["freeze"])[0] if args.kind == "metric" else None
    dest = args.output
    if args.resume:
        restore(dest, r)
    else:
        dest.mkdir(parents=True, exist_ok=False)
    shared.memory_watch(proc, dest)
    cache = shared.Executables()

    def save():
        r.update(
            cpu_s=process_time() - cpu + r.get("prior_cpu_s", 0),
            wall_s=perf_counter() - start + r.get("prior_wall_s", 0),
            peak_mib=max(r.get("peak_mib", 0), proc.memory_info().peak_wset / 2**20),
        )
        write(dest / "run.json", r)

    save()
    q0 = np.ones(4)
    for row in c["roster"]["rows"]:
        code = row["site"]
        if row["status"] != "admitted":
            r["sites"][code] = dict(status="physical_" + row["status"], reason=row["reason"])
            save()
            continue
        current = r["sites"].setdefault(code, dict(status="pending", results={}))
        done = current["results"]
        if list(done) == c["tags"]:
            continue
        case = data.load_case(args.panel, ident, r["physics"], row)
        current.update(
            case=case.origin["case"],
            initial=case.origin["initial"],
            weather=case.origin["weather"],
            baseline=case.params.tolist(),
        )
        trial = c["trials"][code]
        base, current["base_reference"] = reference(args.panel, row, case, "base", trial)
        first = interval(case.days, int(case.state.clock), 0, CAL)
        args_p = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, case.days)))
        try:
            predict, current["model_prepare"] = model.prepare(case, first)
            (v, j), current["first_call"] = predict(q0)
            verify(np.isfinite(v).all() and np.isfinite(j).all(), "nonfinite initial prediction")
            current.update(initial_projection=np.asarray(v).tolist(), initial_jacobian=np.asarray(j).tolist())
            replay, current["replay_build"] = cache.get("replay", physical, q0, *args_p)
            fields, current["initial_physical_cost"], current["initial_closure"] = checked_replay(
                replay, q0, args_p, case
            )
            origin = fields["obs"]
            np.testing.assert_allclose(origin, base, atol=1.0e-8, rtol=0.0)
            np.testing.assert_array_equal(np.asarray(origin)[:, 0] == 0.0, base[:, 0] == 0.0)
        except NUMERIC_ERRORS as exc:
            current.update(status="site_failed", reason=f"{type(exc).__name__}: {exc}")
            for tag in c["tags"]:
                done.setdefault(tag, dict(status="failed", reason=current["reason"]))
            save()
            continue
        (dest / code).mkdir(exist_ok=True)
        save()
        for arm in protocol.ARMS:
            truth, proof = (
                (base, current["base_reference"]) if arm == "base" else reference(args.panel, row, case, arm, trial)
            )
            for noise in (0, 1):
                tag = f"{arm}-noise{noise}"
                if tag in done:
                    continue
                item = trial_result(
                    dest / code,
                    tag,
                    args.kind,
                    (predict, lower, replay, args_p),
                    case,
                    trial,
                    arm,
                    noise,
                    truth,
                    proof,
                    base,
                )
                done[tag] = item
                current["status"] = (
                    "ok" if list(done) == c["tags"] and all(v["status"] == "ok" for v in done.values()) else "partial"
                )
                save()
                print(
                    code,
                    tag,
                    item["status"],
                    item.get("diagnostics", {}).get("executions"),
                    item.get("reason", ""),
                    flush=True,
                )
    verify(c == contract(args, r["physics"]), "confirmation source or identity changed")
    verify(
        list(r["sites"]) == [v["site"] for v in c["roster"]["rows"]]
        and all(list(r["sites"][s]["results"]) == c["tags"] for s in c["sites"]),
        "incomplete denominator",
    )
    r["complete"] = True
    save()
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes()), group="confirm"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "panel", "training-panel", "fit", "freeze", "metric", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kind", required=True, choices=protocol.MODES)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())

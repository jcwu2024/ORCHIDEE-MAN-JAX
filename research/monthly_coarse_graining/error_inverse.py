"""Prespecified physical reference and alternate inverse objectives at frozen weights.

All estimates go through the original six-year physical replay. No optimizer
receives the reference parameters, future observations or test residuals.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import daily_inverse as inv
from . import error_metric as metric
from . import shared_assess as assess
from . import shared_data as data
from . import shared_inverse as shared
from .compact_run import PARAMS, execute, interval
from .daily_labels import ARMS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SOURCES = metric.SOURCES + ("inverse_backend", "error_inverse")
SEED = 20261219
KINDS = ("prior", "metric", "physical")


def selected_sites(roster, kind):
    verify(kind in KINDS and roster["group"] == "test" and roster["prefix"] is None, "supplemental scope")
    codes = [r["site"] for r in roster["rows"] if r["status"] == "admitted"]
    return codes[:2] if kind == "physical" else codes


def targets(truth, arm, noise):
    verify(arm in inv.HOLDOUTS and noise in (0.0, 1.0), "fixed target")
    clean = np.asarray(inv.observe(truth[: shared.CALIBRATION_DAYS]))
    sigma = inv.normalize(clean)
    seed = SEED + inv.HOLDOUTS.index(arm)
    observed = clean + np.random.default_rng(seed).normal(size=clean.shape) * sigma * noise
    return seed, clean, sigma, observed


def backend_class(name):
    if name == "daily":
        return shared.Daily
    if name == "rooted":
        from .inverse_backend import Rooted

        return Rooted
    raise ValueError("unregistered model")


class Physics:
    def __init__(self):
        self.cache = shared.Executables()

    def prepare(self, case, days):
        import jax

        q0 = np.ones(4)
        values = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, days)))
        exe, build = self.cache.get("direct", inv.matrix(inv.physical), q0, *values)

        def call(q):
            return execute(exe, q, *values)

        return call, dict(inverse_build=build)


def authority(args, physics):
    name, key, frozen = metric.selected(args.freeze)
    roster = data.roster(args.panel, "train")
    ck = assess.provenance(args.fit, None, roster)
    backend = backend_class(key["backend"])
    verify(assess.fingerprint(backend.name, ck, physics, scripts(backend.sources)) == key, "registered selection")
    factor, moment = metric.load(args.metric, key, frozen)
    # Check authorization and training-only error weights before reading any test status.
    group = data.roster(args.panel, "test")
    chosen = selected_sites(group, args.kind)
    contract = dict(
        freeze=frozen,
        winner=name,
        candidate=key,
        roster=group,
        sites=chosen,
        source=scripts(SOURCES),
        method=args.kind,
        metric=moment,
        prior=None if args.kind == "physical" else metric.PRIOR.tolist(),
        budget=40,
        days=shared.CALIBRATION_DAYS,
        check_days=shared.CHECK_DAYS,
        seed=SEED,
        bounds=[inv.LOWER.tolist(), inv.UPPER.tolist()],
        tags=shared.expected_tags(inv.HOLDOUTS, [0.0, 1.0]),
        fit=str(args.fit.resolve()),
        panel=str(args.panel.resolve()),
        cpu=args.cpu,
    )
    model = Physics() if args.kind == "physical" else backend(args.fit, ck)
    return contract, model, factor if args.kind == "metric" else None


def run(args):
    start, cpu = perf_counter(), process_time()
    verify(shared.available_virtual() > 9 * 2**30, "insufficient available commit")
    proc, ident = runtime(args)
    import jax
    import scipy

    verify(
        all(
            os.environ.get(k) == "1"
            for k in ("PJRT_NPROC", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        "single-thread execution",
    )
    r = dict(
        **identity(args),
        runtime=ident,
        scipy=scipy.__version__,
        parameter_names=PARAMS,
        channels=inv.CHANNELS,
        sites={},
    )
    contract, model, lower = authority(args, r["physics"])
    r["contract"] = contract
    dest = args.output
    if args.resume:
        old = json.loads((dest / "run.json").read_bytes())
        verify(
            old["contract"] == contract and not (dest / "complete.json").exists(), "changed resume inputs or complete"
        )
        for code, item in old["sites"].items():
            for tag, t in item.get("results", {}).items():
                if t["status"] == "ok":
                    verify(sha((dest / code / (tag + ".npz")).read_bytes()) == t["archive"], "replay changed")
        r.update(
            sites=old["sites"],
            prior_cpu_s=old["cpu_s"],
            prior_wall_s=old["wall_s"],
            previous_report=sha((dest / "run.json").read_bytes()),
        )
    else:
        dest.mkdir(parents=True, exist_ok=False)
    shared.memory_watch(proc, dest)
    replay_cache = shared.Executables()
    tags = contract["tags"]
    q0 = np.ones(4)

    def save():
        r.update(
            cpu_s=process_time() - cpu + r.get("prior_cpu_s", 0),
            wall_s=perf_counter() - start + r.get("prior_wall_s", 0),
            peak_mib=max(r.get("peak_mib", 0), proc.memory_info().peak_wset / 2**20),
        )
        write(dest / "run.json", r)

    save()
    errors = (ValueError, AssertionError, FloatingPointError, RuntimeError, np.linalg.LinAlgError)
    for row in contract["roster"]["rows"]:
        site = row["site"]
        if row["status"] != "admitted":
            r["sites"][site] = dict(status="physical_" + row["status"], reason=row["reason"])
            continue
        if site not in contract["sites"]:
            r["sites"][site] = dict(status="not_scheduled")
            continue
        current = r["sites"].setdefault(site, dict(status="pending", results={}))
        done = current["results"]
        if all(tag in done for tag in tags):
            continue
        case = data.load_case(args.panel, ident, r["physics"], row)
        current.update(
            case=case.origin["case"],
            initial=case.origin["initial"],
            weather=case.origin["weather"],
            baseline=case.params.tolist(),
        )
        train = interval(case.days, int(case.state.clock), 0, shared.CALIBRATION_DAYS)
        args_p = jax.block_until_ready(jax.device_put((case.site, case.state, case.params, case.days)))
        base, proof = shared.panel_reference(args.panel, row, case, "base")
        current["base_reference"] = proof
        base = base["obs"].copy()
        try:
            predict, current["model_prepare"] = model.prepare(case, train)
            (p0, j0), current["first_call"] = predict(q0)
            verify(np.isfinite(p0).all() and np.isfinite(j0).all(), "nonfinite initial value")
            current.update(initial_projection=np.asarray(p0).tolist(), initial_jacobian=np.asarray(j0).tolist())
            replay, current["replay_build"] = replay_cache.get("replay", inv.physical, q0, *args_p)
            origin, current["initial_physical_cost"] = execute(replay, q0, *args_p)
            np.testing.assert_allclose(origin, base, atol=1e-8, rtol=0.0)
            np.testing.assert_array_equal(np.asarray(origin)[:, 0] == 0.0, base[:, 0] == 0.0)
            if args.kind == "physical":
                np.testing.assert_allclose(p0, inv.observe(base[: shared.CALIBRATION_DAYS]), rtol=0.0, atol=1e-8)
        except errors as exc:
            current["status"] = "site_failed"
            current["reason"] = f"{type(exc).__name__}: {exc}"
            for tag in tags:
                done.setdefault(tag, dict(status="failed", reason=current["reason"]))
            save()
            continue
        (dest / site).mkdir(exist_ok=True)
        save()
        for arm in inv.HOLDOUTS:
            source, receipt = shared.panel_reference(args.panel, row, case, arm)
            truth = source["obs"].copy()
            del source
            for noise in (0.0, 1.0):
                tag = f"{arm}-noise{noise:g}"
                if tag in done:
                    continue
                seed, clean, sigma, obs = targets(truth, arm, noise)
                item = dict(
                    arm=arm, noise=noise, seed=seed, reference=receipt, observations=obs.tolist(), sigma=sigma.tolist()
                )
                try:
                    result = metric.solve(predict, obs, sigma, args.kind, lower)
                    q = np.asarray(result["q"])
                    item.update(diagnostics=result, physical_parameters=(q * case.params).tolist())
                    out, cost = execute(replay, q, *args_p)
                    actual = np.asarray(out)
                    verify(np.isfinite(actual).all(), "nonfinite physical replay")
                    digest = shared.save_replay(
                        dest / site / (tag + ".npz"), dict(obs=actual, clock=case.days.end_clock)
                    )
                    expected = np.asarray(ARMS[arm])

                    def score(x, y=clean):
                        return inv.physical_error(x, truth, y, sigma, shared.CALIBRATION_DAYS)

                    item.update(
                        status="ok",
                        replay_cost=cost,
                        archive=digest,
                        expected=expected.tolist(),
                        relative_error_percent=((q / expected - 1.0) * 100).tolist(),
                        baseline_physical=score(base),
                        fitted_physical=score(actual),
                        fitted_physical_noisy_cost=score(actual, obs)["objective"],
                    )
                except errors as exc:
                    item.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                done[tag] = item
                current["status"] = "partial"
                if len(done) == len(tags) and all(t["status"] == "ok" for t in done.values()):
                    current["status"] = "ok"
                save()
                print(
                    site,
                    tag,
                    item["status"],
                    item.get("diagnostics", {}).get("executions"),
                    item.get("reason", ""),
                    flush=True,
                )
    verify(
        contract["source"] == scripts(SOURCES)
        and sha(args.freeze.read_bytes()) == contract["freeze"]
        and contract["metric"] == sha((args.metric / "run.json").read_bytes()),
        "method changed",
    )
    verify(all(set(r["sites"][site]["results"]) == set(tags) for site in contract["sites"]), "missing results")
    r["complete"] = True
    save()
    write(dest / "complete.json", dict(run=sha((dest / "run.json").read_bytes()), group="test"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "panel", "fit", "freeze", "metric", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())

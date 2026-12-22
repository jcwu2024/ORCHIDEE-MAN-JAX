"""B20 real six- and 24-year controls against B10, including complete gradients."""

import numpy as np

from . import bridge_pair_control as old
from . import bridge_rain_fit as fit
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts


def compare(left, right, update, initial, p, adam):
    """Separate the unchanged parameter block from the actual new gradient."""
    import jax

    before, g0, oracle = left
    row, g, trial = right
    errors = dict(
        daily=old.gap(oracle["obs"], trial["obs"]),
        labels=old.gap(oracle["labels"], trial["labels"]),
        adjoint=old.gap(oracle["adj"], trial["adj"]),
        gradient=old.gap(g0, g["m48"]),
        arm_gradients=old.gap(oracle["grads"], [item["m48"] for item in trial["grads"]]),
    )
    for pair in zip(oracle["obs"], trial["obs"], strict=True):
        np.testing.assert_array_equal(*(np.sign(x[:, 0]) for x in pair))
    for a, b in zip(before["examples"], row["examples"], strict=True):
        verify(a["key"] == b["key"] and a["years"] == b["years"], "B20 arm or year mismatch")
        np.testing.assert_array_equal(np.asarray(a["stats"])[[4, 5, 6, 8]], np.asarray(b["stats"])[[4, 5, 6, 8]])
        for k in ("stats", "parts", "loss", "term", "error", "trajectory"):
            errors[k] = max(errors.get(k, 0.0), old.gap(a[k], b[k]))
    for k in ("original", "A", "B", "D", "smooth_B", "smooth_D", "loss", "scales", "cotangent_norm"):
        errors["batch_" + k] = old.gap(before[k], row[k])
    original = p["m48"]
    zero = dict(m48=g["m48"], rain=jax.tree.map(lambda x: np.zeros_like(x), g["rain"]))
    expected = jax.block_until_ready(update(original, initial, g0))
    fixed = jax.block_until_ready(update(p, adam, zero))
    actual = jax.block_until_ready(update(p, adam, g))
    fit.finite((fixed, actual))
    errors["weights"] = old.gap(expected[0], fixed[0]["m48"])
    errors["adam"] = old.gap(
        (expected[1][1][0].mu, expected[1][1][0].nu, expected[1][1][0].count),
        (fixed[1][1][0].mu["m48"], fixed[1][1][0].nu["m48"], fixed[1][1][0].count),
    )
    errors["norms"] = old.gap(expected[2:], fixed[2:])
    verify(
        all(np.count_nonzero(a) == 0 for a in jax.tree.leaves(g["rain"]["rate"])),
        "zero injection should not train upstream features on the first step",
    )
    injection = float(np.linalg.norm(g["rain"]["inject"]))
    shift = float(np.linalg.norm(actual[0]["rain"]["inject"]))
    verify(injection > 0 and shift > 0 and int(actual[1][1][0].count) == 1, "missing B20 injection gradient or update")
    return dict(
        errors=errors,
        max_abs=max(errors.values()),
        injection_norm=injection,
        inject_update=shift,
        full_norm=float(actual[2]),
        full_update=float(actual[3]),
        discrete_equal=True,
    ), actual[0]


def segmented(src, p, norm, site):
    """Verify feedback is causal and survives a split at a real year boundary after an update."""
    import jax

    from . import bridge_rain as rain
    from . import signed_audit

    static, column, params, days, _ = src.get(site, "base")
    use = rain.flags(src.spec["feedback"])
    amounts = np.asarray(days.air.precip_rain)
    rates = np.asarray(days.met[..., 7])
    np.testing.assert_allclose(amounts, 1800.0 * rates, rtol=1e-13, atol=1e-12)
    verify(
        amounts.shape == (len(days.end_clock), 48) and np.isfinite(amounts).all() and (amounts >= 0).all(),
        "B20 rain input",
    )
    unit_error = float(np.max(abs(amounts - 1800.0 * rates)))
    start = rain.begin(p, column)
    builds = {}
    tool = signed_audit.Compiler(builds)

    def run(state, i, j):
        part = jax.tree.map(lambda x: x[i:j], days)
        return tool.run("split", rain.block, static, state, params, part, p, norm, use)[0]

    whole = run(start, 0, 368)
    state, early = run(start, 0, 365)
    final, tail = run(state, 365, 368)
    reconstructed = (final, jax.tree.map(lambda a, b: np.concatenate((a, b)), early, tail))
    delta = old.gap(whole, reconstructed)
    duplicate = old.gap(whole, run(start, 0, 368))
    rain_norm = float(np.linalg.norm(state.memory[48:]))
    vectors = np.asarray([rain.features(state.memory[48:], np.asarray(x), use) for x in (0.0, 1.0)])
    inject = float(np.linalg.norm(vectors @ p["rain"]["inject"]))
    verify(
        bool(days.new_year[365])
        and state.memory.shape == (rain.PACKED,)
        and np.all(state.memory[48:] >= 0)
        and (bool(rain_norm > 0) == bool(use[0]))
        and inject > 0,
        "B20 matched rain history and active injection",
    )
    return dict(
        max_abs=delta,
        repeat=duplicate,
        rain_norm=rain_norm,
        injected_norm=inject,
        input_error=unit_error,
        steps=amounts.size,
        builds=builds,
    )


def checked(path, mode, seed, spec, report, tasks, sources):
    r = fit.replay.read(path / "run.json")
    stamp = fit.replay.file_sha(path / "run.json")
    examples = fit.pair.representatives(tasks, spec["contract"]["years"])
    verify(
        fit.replay.read(path / "complete.json") == dict(run=stamp)
        and not (path / "failure.json").exists()
        and r["control"] is True
        and r["physics"] == fit.replay.PHYSICS
        and r["runtime"] == spec["expected_runtime"]
        and r["backend"] == "cpu"
        and r["precision"] == "float64"
        and r["network"] == dict(spec["network"], feedback=mode)
        and r["contract"]["seed"] == seed
        and r["contract"]["protocol"] == fit.PLAN_SHA
        and r["contract"]["joint"] == report
        and r["source"] == sources
        and r["starting"] == spec["starting"]
        and r["feedback"] == mode
        and set(r["checks"]) == set(examples) == {"6", "24"}
        and r["segment"]["max_abs"] <= old.ATOL
        and r["segment"]["repeat"] <= old.ATOL
        and r["segment"]["injected_norm"] > 0
        and r["segment"]["input_error"] <= old.ATOL
        and r["segment"]["steps"] == 6 * 365 * 48
        and (r["segment"]["rain_norm"] > 0) == (mode != "today")
        and set(r["checkpoints"]) == {"0"},
        "B20 missing, mismatched or unsealed control",
    )
    for n, site in examples.items():
        v = r["checks"][n]
        verify(
            v["site"] == site
            and v["discrete_equal"]
            and v["max_abs"] == max(v["errors"].values()) <= old.ATOL
            and v["injection_norm"] > 0
            and v["inject_update"] > 0
            and np.isfinite((v["full_norm"], v["full_update"])).all(),
            "B20 incomplete zero-change control",
        )
    fit.pair.old.batch.check_files(path, r)
    ck = r["checkpoints"]["0"]
    return stamp, dict(sha=ck["sha"], optimizer_sha=ck["optimizer_sha"])


def run(args):
    import jax

    path = args.output
    verify(path.resolve() == fit.location(args.root, "control", args.mode, args.seed).resolve(), "B20 control path")
    src = fit.Source(args, control=True)
    path.mkdir(parents=True, exist_ok=False)
    record = src.record
    try:
        p, norm, adam, update = src.initial()
        original = p["m48"]
        initial = fit.shared_fit.optimizer(src.spec["rate"])[0](original)
        name, opt = fit.window_fit.ck_files(0)
        record["checkpoints"]["0"] = dict(
            file=name,
            optimizer=opt,
            sha=fit.shared_fit.fit.save(path / name, p, norm),
            optimizer_sha=fit.shared_fit.save_tree(path / opt, adam),
        )
        jax.tree.map(np.testing.assert_array_equal, (p, norm, adam), fit.restore(path, record, 0))
        sites = fit.pair.representatives(src.tasks, src.years)
        fit.pair.Source.prepare(src, original, norm)
        prior = {}
        for n, site in sites.items():
            prior[n], timing = fit.measured(src.station, original, norm, site, "joint")
            record.setdefault("reference", {})[n] = timing
        record["original_builds"] = record["builds"]
        record["builds"] = {}
        src.kernels = {}
        jax.clear_caches()
        src.prepare(p, norm)
        record["checks"] = {}
        for n, site in sites.items():
            trial, timing = fit.measured(src.station, p, norm, site, "joint")
            check, changed = compare(prior[n], trial, update, initial, p, adam)
            record["checks"][n] = dict(site=site, timing=timing, **check)
            print("control", n, site, check["max_abs"], check["inject_update"], src.info(), flush=True)
            if n == "6":
                active = changed
        record["segment"] = segmented(src, active, norm, sites["6"])
        verify(
            scripts(fit.SOURCES) == record["source"] and fit.sha(fit.PLAN.read_bytes()) == fit.PLAN_SHA,
            "changed B20 control",
        )
        record.update(**src.info())
        write(path / "run.json", record)
        write(path / "complete.json", dict(run=fit.replay.file_sha(path / "run.json")))
        print("complete", args.mode, args.seed, src.info(), flush=True)
    except Exception as exc:
        write(
            path / "failure.json",
            dict(
                reason=f"{type(exc).__name__}: {exc}",
                checks=record.get("checks", {}),
                source=record["source"],
                **src.info(),
            ),
        )
        raise


if __name__ == "__main__":
    run(fit.options(control=True))

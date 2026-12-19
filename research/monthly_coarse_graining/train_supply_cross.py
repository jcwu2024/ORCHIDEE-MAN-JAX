"""Conditional separation of the learned humrel threshold and amount in training."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_run as forward
from . import shared_data as shared
from . import shared_score
from . import train_attribution as attribution
from .compact_run import compile_checked, execute
from .compact_score import metrics
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .shared_assess import SOURCES as ASSESS_SOURCES

MODES = ("ordinary", "amount_common", "gate", "full_h")
THRESHOLD = 1e-8
CONFUSION = ("both_open", "both_closed", "false_open", "missed_open")


def replace_supply(raw, amount, truth, mode):
    """Keep the activity threshold and amount intervention definitions distinct."""
    import jax.numpy as jnp

    common = (raw > THRESHOLD) & (truth > THRESHOLD)
    matched = jnp.where(common, truth, raw)
    gated = jnp.where(truth > THRESHOLD, amount, truth)
    return jnp.where(mode == 0, raw, jnp.where(mode == 1, matched, jnp.where(mode == 2, gated, truth)))


def block(site, initial, params, days, p, norm, truth_h, mode):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import daily_boundary as net
    from . import daily_reduced as model

    encoded = model.encode(p, norm, days)

    def step(old, data):
        day, teacher = data
        state = model.opening(site, old, day)
        features = net.dawn(site, state.plant, state.inundation, day.new_year)
        memory, prediction = net.decode(p, norm, state.memory, features, day.code, day.air.qair)
        raw = prediction.end
        used = raw._replace(humrel=replace_supply(raw.humrel, prediction.amount, teacher, mode))
        checkify.check(
            jnp.all(jnp.isfinite(memory))
            & jnp.all(jnp.isfinite(used.qsurf))
            & (jnp.min(used.qsurf) >= 0.0)
            & jnp.all(jnp.isfinite(used.humrel)),
            "invalid fast state at {clock}",
            clock=day.end_clock,
        )
        fields = net.inlet(used, state.humrel, state.qsurf)
        plant, rec, _ = model.living(site, state, params, day, fields)
        new = model.State(plant, memory, used.humrel[-1], used.qsurf[-1], state.inundation, day.end_clock)
        invalid = jnp.stack(
            (
                jnp.any(~jnp.isfinite(raw.humrel)),
                jnp.any(~jnp.isfinite(raw.qsurf) | (raw.qsurf < 0.0)),
                jnp.any(~jnp.isfinite(prediction.amount)),
            )
        )
        return new, (rec, raw.humrel, prediction.amount, used.humrel, invalid)

    return jax.lax.scan(step, initial, (encoded, truth_h))


def simulated(case, params, p, norm, truth_h, mode, cache):
    import jax

    from . import daily_reduced as model

    initial = model.begin(p, case.state)
    state = initial
    rows = []
    timing = []
    builds = {}
    for start in range(0, attribution.DAYS, attribution.BLOCK):
        sl = slice(start, start + attribution.BLOCK)
        days = jax.tree.map(lambda a: a[sl], case.days)
        args = jax.block_until_ready(
            jax.device_put((case.site, state, params, days, p, norm, truth_h[sl], np.asarray(mode, np.int32)))
        )
        leaves, tree = jax.tree.flatten(args)
        key = (tree, tuple((x.shape, x.dtype, x.weak_type) for x in leaves))
        if key not in cache:
            exe, build = compile_checked(block, *args)
            cache[key] = exe
            builds[str(len(cache))] = build
        (state, result), time = execute(cache[key], *args)
        rows.append(jax.device_get(result))
        timing.append(time)
    daily, raw, amount, used, invalid = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *rows)
    final = jax.device_get(state)
    fields = package.flatten(daily)
    checks = forward.audit(fields, jax.device_get(initial), final)
    checks.update(
        raw_invalid_days=dict(
            zip(("humrel", "qsurf", "amount"), invalid.sum(axis=0).astype(int).tolist(), strict=True)
        ),
        timing={k: sum(t[k] for t in timing) for k in ("cpu_s", "wall_s")},
        builds=builds,
    )
    return fields, final, (raw, amount, used), checks


def entries(ends, initial):
    """Recover the actual C3 input positions including the previous day's last end."""
    verify(ends.ndim == 2 and ends.shape[1] == 48, "end interval layout")
    return np.concatenate((np.asarray(initial).reshape(1), ends.ravel()[:-1])).reshape(ends.shape)


def confusion(truth, used, select):
    """Daily counts of each source-relative gate outcome."""
    x, y = truth > THRESHOLD, used > THRESHOLD
    return np.stack([((m & select).sum(axis=1)) for m in (x & y, ~x & ~y, ~x & y, x & ~y)], axis=1)


def gate_summary(daily):
    return dict(
        intervals=dict(zip(CONFUSION, daily.sum(axis=0).astype(int).tolist(), strict=True)),
        error_days=int(((daily[:, 2] + daily[:, 3]) > 0).sum()),
        false_open_days=int((daily[:, 2] > 0).sum()),
        missed_open_days=int((daily[:, 3] > 0).sum()),
    )


def amount_stats(truth, estimate, selected):
    valid = selected & np.isfinite(estimate) & np.isfinite(truth)
    delta = np.where(valid, estimate - truth, 0.0)
    n = int(valid.sum())
    return dict(
        count=n,
        invalid=int(selected.sum()) - n,
        bias=float(delta.sum() / n) if n else None,
        mae=float(np.abs(delta).sum() / n) if n else None,
        rmse=float(np.sqrt(np.square(delta).sum() / n)) if n else None,
        max_abs=float(np.abs(delta).max(initial=0.0)) if n else None,
    )


def magnitude_counts(x):
    return dict(
        negative=int((x < 0.0).sum()),
        zero=int((x == 0.0).sum()),
        tiny_positive=int(((x > 0.0) & (x <= THRESHOLD)).sum()),
        gate_open=int((x > THRESHOLD).sum()),
        nonfinite=int((~np.isfinite(x)).sum()),
    )


def supply_stats(truth, raw, amount, used, light):
    verify(truth.shape == raw.shape == amount.shape == used.shape == light.shape, "supply entry alignment")
    valid_light = light > THRESHOLD
    selected = {"all": np.ones(truth.shape, dtype=bool), "daylight": valid_light}
    daily = {}
    for name, v in (("raw", raw), ("used", used)):
        for region, mask in selected.items():
            daily[f"{name}.{region}"] = confusion(truth, v, mask)
    summaries = {k: gate_summary(v) for k, v in daily.items()}
    amounts = {}
    emitted = np.ones(truth.shape, dtype=bool)
    emitted[0, 0] = False  # The initial restart has no learned amount.
    for name, mask in selected.items():
        open_true = (truth > THRESHOLD) & mask
        common = open_true & (raw > THRESHOLD)
        used_common = open_true & (used > THRESHOLD)
        latent_open = open_true & emitted
        amounts[name] = dict(
            raw_common_open=amount_stats(truth, raw, common),
            used_common_open=amount_stats(truth, used, used_common),
            latent_true_open=amount_stats(truth, amount, latent_open),
            latent_true_open_below_threshold=int((latent_open & (amount <= THRESHOLD)).sum()),
        )
    counts = {k: magnitude_counts(x) for k, x in (("truth", truth), ("raw", raw), ("used", used))}
    counts["latent"] = magnitude_counts(amount[emitted])
    return dict(gate=summaries, amount=amounts, magnitude=counts), daily


def prior_attribution(args, roster, ck, baseline_sha):
    raw = (args.attribution / "run.json").read_bytes()
    record = json.loads(raw)
    verify(
        record["fit"] == ck
        and record["roster"] == roster
        and record["baseline"] == baseline_sha
        and record["site_order"] == list(attribution.SITES),
        "same training attribution evidence",
    )
    verify(record["source"] == scripts(ASSESS_SOURCES + ("train_attribution",)), "attribution sources changed")
    return record, sha(raw)


def evaluate_site(args, case, row, p, norm, baseline, prior, cache):
    site = row["site"]
    verify(prior["status"] == baseline["status"] == "ok" and prior["controls_passed"], "complete original controls")
    original = package.read_npz(args.attribution / (site + ".npz"), prior["trajectory_sha256"])
    results = {name: dict(arms={}) for name in MODES}
    forecasts = {name: {} for name in MODES}
    physical = {}
    archive = {"clock": original["clock"]}
    for arm in attribution.ARMS:
        params, z = shared.reference(args.panel, row, case, arm)
        truth = attribution.teacher_ends(z, case.state).humrel
        physical[arm] = np.asarray(z["obs"])
        np.testing.assert_array_equal(physical[arm], original["physical." + arm + ".obs"])
        np.testing.assert_array_equal(z["clock"], original["clock"])
        ref = baseline["arms"][arm]
        np.testing.assert_array_equal(params, ref["parameters"])
        initial_h = np.asarray(case.state.fast.humrel)
        truth_entry = entries(truth, initial_h)
        np.testing.assert_array_equal(truth_entry, z["humrel"])
        light = np.asarray(case.days.air.swdown)
        for mode, name in enumerate(MODES):
            try:
                fields, end, (raw, amount, used), checks = simulated(case, params, p, norm, truth, mode, cache)
                raw_entry = entries(raw, initial_h)
                amount_entry = entries(amount, np.nan)
                used_entry = entries(used, initial_h)
                supply, daily = supply_stats(truth_entry, raw_entry, amount_entry, used_entry, light)
                result = dict(status="ok", metrics=metrics(physical[arm], fields["obs"]), supply=supply, **checks)
                if mode == 0:
                    previous = package.read_npz(args.baseline / site / (arm + ".npz"), ref["daily"])
                    final = package.read_npz(args.baseline / site / (arm + "-end.npz"), ref["final"])
                    result["control"] = attribution.compare_fields(previous, fields)
                    result["control_final"] = attribution.compare_fields(final, package.flatten(dict(column=end)))
                    np.testing.assert_array_equal(used_entry, raw_entry)
                if mode == 1:
                    np.testing.assert_array_equal(used_entry > THRESHOLD, raw_entry > THRESHOLD)
                if mode == 2:
                    np.testing.assert_array_equal(
                        used_entry[truth_entry <= THRESHOLD], truth_entry[truth_entry <= THRESHOLD]
                    )
                if mode == 3:
                    np.testing.assert_array_equal(used_entry, truth_entry)
                if mode in (0, 3):
                    prior_mask = 0 if mode == 0 else 1
                    result["attribution_control"] = attribution.compare_fields(
                        dict(obs=original[f"{prior_mask:02d}.{arm}.obs"]), dict(obs=fields["obs"])
                    )
                forecasts[name][arm] = fields["obs"]
                archive[f"{name}.{arm}.obs"] = fields["obs"]
                archive.update({f"{name}.{arm}.{k}": v for k, v in daily.items()})
                results[name]["arms"][arm] = result
            except Exception as exc:
                results[name]["arms"][arm] = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
        archive[f"physical.{arm}.obs"] = physical[arm]
        del z, truth
        print(site, arm, {name: results[name]["arms"][arm]["status"] for name in MODES}, flush=True)
    for name, result in results.items():
        result["status"] = "complete" if set(forecasts[name]) == set(attribution.ARMS) else "partial"
        if result["status"] == "complete":
            result["score"] = shared_score.score(physical, forecasts[name])
    ordinary, full = results[MODES[0]], results[MODES[-1]]
    control = ordinary["status"] == full["status"] == "complete"
    if control:
        for arm in attribution.ARMS:
            base, end = ordinary["arms"][arm], full["arms"][arm]
            control = (
                control
                and base["control"]["all_exact"]
                and base["control_final"]["all_exact"]
                and base["attribution_control"]["carbon_and_boundary_passed"]
                and end["attribution_control"]["carbon_and_boundary_passed"]
            )
    proof = package.save_npz(args.output / (site + ".npz"), archive)
    return dict(
        status="ok" if control and all(v["status"] == "complete" for v in results.values()) else "incomplete",
        controls_passed=control,
        source=row,
        modes=results,
        trajectory_sha256=proof,
    )


def aggregate(sites):
    common = [r for r in sites.values() if r["status"] == "ok"]
    if not common:
        return None
    result = {}
    for name in MODES:
        modes = [s["modes"][name] for s in common]
        row = {k: float(np.mean([m["score"][k] for m in modes])) for k in ("A", "D", "selection")}
        row["zero_mismatches"] = sum(
            a["metrics"]["missed_zeros"] + a["metrics"]["false_zeros"] for m in modes for a in m["arms"].values()
        )
        row["base_gpp_abs_error_mean"] = float(
            np.mean([abs(m["arms"]["base"]["metrics"]["metrics"]["GPP"]["difference"]) for m in modes])
        )
        result[name] = row
    return dict(n_sites=len(common), modes=result)


def run(args):
    proc, ident = runtime(args)
    verify(proc.cpu_affinity() == [22] and os.getenv("PJRT_NPROC") == "1", "CPU22 x64 single process")
    verify(
        all(os.getenv(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single thread",
    )
    t, c = perf_counter(), process_time()
    roster = shared.roster(args.panel, "train")
    p, norm, ck, baseline, baseline_sha = attribution.fit_check(args, roster)
    prior, prior_sha = prior_attribution(args, roster, ck, baseline_sha)
    rows = {r["site"]: r for r in roster["rows"]}
    verify(all(rows[s]["status"] == "admitted" for s in attribution.SITES), "selected admitted training sites")
    sources = ASSESS_SOURCES + ("train_attribution", "train_supply_cross")
    record = dict(
        **identity(args),
        runtime=ident,
        source=scripts(sources),
        fit=ck,
        baseline=baseline_sha,
        attribution=prior_sha,
        site_order=attribution.SITES,
        selection="post-hoc four training sites",
        threshold=THRESHOLD,
        modes=MODES,
        confusion_columns=CONFUSION,
        arms=attribution.ARMS,
        roster=roster,
        sites={},
    )
    args.output.mkdir(parents=True, exist_ok=True)
    verify(not (args.output / "run.json").exists(), "fresh supply experiment")
    cache = {}
    for site in attribution.SITES:
        case = shared.load_case(args.panel, ident, record["physics"], rows[site])
        result = evaluate_site(args, case, rows[site], p, norm, baseline["sites"][site], prior["sites"][site], cache)
        record["sites"][site] = result
        record.update(
            aggregate=aggregate(record["sites"]),
            peak_mib=proc.memory_info().peak_wset / 2**20,
            wall_s=perf_counter() - t,
            cpu_s=process_time() - c,
        )
        verify(record["peak_mib"] < 1.7 * 1024, "1.7 GiB ceiling")
        write(args.output / "run.json", record)
        print(site, result["status"], record["aggregate"], record["peak_mib"], flush=True)
    verify(record["source"] == scripts(sources), "supply experiment source changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "panel", "fit", "baseline", "attribution", "output", "cache"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--step", type=int)
    p.add_argument("--cpu", type=int, default=22)
    run(p.parse_args())

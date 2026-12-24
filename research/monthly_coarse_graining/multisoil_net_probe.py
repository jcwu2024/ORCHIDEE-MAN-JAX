"""D5 seven-day cold network probe. Read the six authorized training origins only."""

import argparse
import os
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_run as run
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import teacher50_store as store
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEED = 43
WINDOW = 7
STATS = 30
SOURCES = (
    *inputs.SOURCES,
    "teacher50_run",
    "multisoil_labels",
    "bridge_origin_data",
    "teacher50_data",
    "daily_fit",
    "daily_boundary",
    "daily_reduced",
    "daily_joint",
    "signed_rooted",
    "bridge_origin_loss",
    "rooted_model",
    "daily_canopy",
    "rooted_boundary",
    "root_replay",
    "compact_run",
    "feedback",
    "carbon_pilot",
    "large_data",
    "large_boundary",
    "large_model",
    "large_loss",
    "bridge_cold_model",
    "negative_gpp",
    "checked_fit",
    "multisoil_net",
    "multisoil_net_probe",
)


def load(root, key):
    """Load one sealed first block, then retain only the first month."""
    from . import bridge_origin_data, daily_fit, large_data, multisoil_net, teacher50_data
    from . import multisoil_labels as labels_api

    verify(key in common.SITES, "outside primary D5 pilot")
    folder = common.station(root, key)
    origin = folder / "input-01"
    archive = folder / "labels-01"
    labels, pin = common.verified(archive, key, "labels")
    digest = labels["inputs"]
    info, _ = common.verified(origin, key, "input", digest)
    start, days, _, _ = inputs.load(origin, key, last=1965, digest=digest, with_raw=True)

    site = start["site"]
    code = site.heat.njsc
    raw = np.asarray(multisoil_net.properties(code))
    verify(int(code[0]) == common.SITES[key], "active texture and pilot disagree")
    material = info["materials"]
    keys = [k if k in material else k + "_mineral" for k in multisoil_net.CHANNELS]
    np.testing.assert_array_equal(raw, [material[k] for k in keys])
    expected = labels["arms"]["base"]["1965"]["report"]
    [(end, _, z, _, _)] = labels_api.read(archive, labels, start["params"], through=1965)
    verify(end == 1965, "unexpected teacher block")
    np.testing.assert_array_equal(z["clock"], days.end_clock)
    days = run.interval(days, 0, 0, STATS)
    fields = {k: z[k][:STATS].copy() for k in large_data.FIELDS}
    del z
    sample = daily_fit.sample(site, start["column"], days, fields)
    case = bridge_origin_data.Case(**start, days=days)
    example = teacher50_data.Example(case, start["params"], sample, fields["obs"])
    evidence = dict(
        njsc=common.SITES[key],
        inputs=digest,
        labels=pin,
        block=expected,
        materials=dict(zip(keys, raw.tolist(), strict=True)),
        features=multisoil_net.features(code).tolist(),
    )
    return example, evidence


def prefix(example, n):
    import jax

    verify(0 < n <= len(example.obs), "requested prefix exceeds loaded observations")
    days = run.interval(example.case.days, 0, 0, n)
    sample = example.sample
    rows = jax.tree.map(lambda x: x[:n], sample[1:])
    return example._replace(
        case=example.case._replace(days=days), sample=type(sample)(sample.initial, *rows), obs=example.obs[:n]
    )


def autonomous(p, norm, site, column, params, seed, days, target):
    """Measure autonomous ten-component auxiliary loss. Keep the carbon columns as separate diagnostics."""
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import large_loss, rooted_boundary

    _, (daily, pred) = large_loss.unroll(p, norm, site, column, params, seed, days)
    checkify.check(
        jnp.all(daily.carbon.valid) & jnp.all(jnp.abs(daily.carbon.balance) < 1e-8),
        "invalid daily plant or live carbon",
    )
    terms = rooted_boundary.losses(pred, target.end, norm, target.moisture, target.roots)
    return terms.mean(), (terms, daily.obs, pred.end, jnp.max(jnp.abs(daily.carbon.balance)))


def derivative(fn):
    import jax

    from . import checked_fit

    return jax.value_and_grad(checked_fit.preserve_checks(fn), has_aux=True)


def difference(x, y):
    import jax

    return max(
        float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        for a, b in zip(jax.tree.leaves(x), jax.tree.leaves(y), strict=True)
    )


def inspect(exe, values, code, *, joint):
    """Compare the material projection against the same weights with soil contribution removed."""
    import jax
    import jax.numpy as jnp

    p, *data = values
    ((loss, aux), grad), timing = run.execute(exe, *values)
    verify(all(np.isfinite(x).all() for x in jax.tree.leaves((loss, aux, grad))), "nonfinite loss or derivative")
    gsoil = np.asarray(grad["soil"])
    norm = float(np.linalg.norm(gsoil))
    report = dict(
        loss=float(loss),
        terms=aux[0].tolist(),
        grad_norm=float(np.sqrt(sum(np.vdot(a, a) for a in jax.tree.leaves(grad)))),
        soil_grad_norm=norm,
        row_norm=np.linalg.norm(gsoil, axis=1).tolist(),
        evaluation=timing,
    )
    verify(np.isfinite(report["grad_norm"]) and report["grad_norm"] > 0, "missing derivative")
    control = dict(p, soil=jnp.zeros_like(p["soil"]))
    ((base, ref), _), report["control_time"] = run.execute(exe, control, *data)
    verify(all(np.isfinite(x).all() for x in jax.tree.leaves((base, ref))), "nonfinite control")
    report.update(control_loss=float(base), terms_delta_max=difference(aux[0], ref[0]))
    if joint:
        report.update(
            obs=aux[1].tolist(),
            negative_gpp=int(np.sum(np.asarray(aux[1])[:, 0] < 0)),
            max_carbon_balance=float(aux[3]),
            obs_delta_max=np.max(np.abs(np.asarray(aux[1]) - np.asarray(ref[1])), axis=0).tolist(),
            fields_delta_max=difference(aux[2], ref[2]),
        )
    if code == 2:
        verify(
            norm == 0.0 and difference(aux, ref) == 0.0 and float(base) == float(loss), "USDA2 zero-condition control"
        )
        report.update(derivative_match=None)
        return report
    verify(norm > 0.0 and report["terms_delta_max"] > 0.0, "missing soil response")
    direction = grad["soil"] / norm
    slopes = []
    for step in (1e-4, 1e-6):
        pair = []
        for sign in (1, -1):
            trial = dict(p, soil=p["soil"] + sign * step * direction)
            ((value, _), _), _ = run.execute(exe, trial, *data)
            verify(np.isfinite(value), "nonfinite directional probe")
            pair.append(float(value))
        fd = (pair[0] - pair[1]) / (2 * step)
        slopes.append(dict(step=step, slope=fd, relative_gap=abs(fd - norm) / norm))
    gap = min(x["relative_gap"] for x in slopes)
    report.update(central=slopes, min_relative_gap=gap, derivative_match=gap <= 1e-5)
    return report


def original(p, norm, site, column, params, seed, days, target):
    from . import large_loss

    _, (daily, pred) = large_loss.unroll(p, norm, site, column, params, seed, days)
    return daily.obs, pred.end


def run_batch(examples, sites, record):
    """One untrained shared probe, with an independent failure ledger for each input and mode."""
    import jax

    from . import large_boundary, large_data, large_loss, multisoil_net, rooted_boundary

    stats = None
    for example in examples.values():
        stats = large_data.merge(stats, large_data.moments(example.sample, 1.0))
    norm = large_data.normalizer(stats)
    p = large_boundary.initialize("m96_soil", seed=SEED)
    plain = large_boundary.initialize("m96", seed=SEED)
    jax.tree.map(np.testing.assert_array_equal, plain, {k: p[k] for k in plain})
    record.update(
        normalization=large_data.encode(norm),
        fit_sites=list(examples),
        parameters=sum(a.size for a in jax.tree.leaves(p)),
        channels=multisoil_net.CHANNELS,
        terms=rooted_boundary.TERMS,
        builds={},
    )
    for kind, fn in (("conditional", large_loss.conditional), ("joint", autonomous)):
        exe = None
        for key, ex in examples.items():
            before = perf_counter(), process_time()
            row = sites[key][kind] = {}
            try:
                args = jax.device_put((p, norm, *multisoil_net.item(prefix(ex, WINDOW), kind)))
                if exe is None:
                    exe, record["builds"][kind] = run.compile_checked(derivative(fn), *args)
                result = inspect(exe, args, common.SITES[key], joint=kind == "joint")
                row.update(result)
                if kind == "joint":
                    row["teacher"] = ex.obs[:WINDOW].tolist()
                    if common.SITES[key] == 2:
                        prior = (plain, *args[1:])
                        old, record["builds"]["m96"] = run.compile_checked(original, *prior)
                        legacy, row["m96_time"] = run.execute(old, *prior)
                        ((_, aux), _), _ = run.execute(exe, *args)
                        row["m96_max_abs"] = difference(legacy, aux[1:3])
                        row["m96_match"] = row["m96_max_abs"] <= 1e-10
                        del old
                row.update(passed=True)
                print(key, kind, row["loss"], row["soil_grad_norm"], flush=True)
            except Exception:
                row.update(passed=False, failure=traceback.format_exc())
                print(key, kind, row["failure"], flush=True)
            row.update(**store.elapsed(before))
        del exe
        jax.clear_caches()


def probe(args):
    """Only immutable receipts, timings and small summaries leave this job."""
    started = perf_counter(), process_time()
    folder = args.output
    allowed = tuple(s for s in common.SITES if s in args.sites)
    verify(tuple(args.sites) == allowed and allowed, "pilot order or scope")
    verify(
        folder.resolve().parent == (args.root / common.OUT).resolve() and folder.name.startswith("net-probe-"),
        "probe path",
    )
    verify(args.cache.resolve().is_relative_to(folder.resolve()) and args.cpu == 17, "cache path or affinity")
    folder.mkdir(exist_ok=False)
    record = dict(
        stage="net-probe",
        plan=common.PLAN,
        requested=allowed,
        order=list(common.SITES),
        model="m96_soil",
        weight_seed=SEED,
        gradient_tolerance=1e-5,
        updates=0,
        days=WINDOW,
        normalizer_days=STATS,
        axes=run.OBS,
        sites={},
    )
    proc = None
    try:
        proc, ident = runtime(args)
        record.update(identity(args), runtime=ident, source=scripts(SOURCES), env={k: os.getenv(k) for k in run.ENV})
        verify(record["physics"] == common.native.PHYSICS and ident["source_sha256"] == store.PACKAGE, "physics")
        verify(Path(record["module"]).resolve().parents[1] == common.HERE.parents[1], "checkout")
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "jax_orchidee"], check=True)
        write(folder / "inputs.json", record)
        examples = {}
        for key in allowed:
            before = perf_counter(), process_time()
            info = record["sites"][key] = {}
            try:
                ex, evidence = load(args.root, key)
                examples[key] = ex
                info.update(evidence)
            except Exception:
                info.update(failure=traceback.format_exc())
                print(key, info["failure"], flush=True)
            info["reading"] = store.elapsed(before)
        verify(examples, "no verified examples")
        run_batch(examples, record["sites"], record)
        verify(record["source"] == scripts(SOURCES), "numerical source changed")
        record.update(
            **store.elapsed(started),
            peak_mib=proc.memory_info().peak_wset / 2**20,
            complete_sites=[
                key
                for key, row in record["sites"].items()
                if all(row.get(k, {}).get("passed") for k in ("conditional", "joint"))
            ],
        )
        receipt = store.seal(folder, record)
        print("sealed", receipt, record["complete_sites"], record["peak_mib"], flush=True)
    except BaseException as exc:
        record.update(**store.elapsed(started), error=traceback.format_exc(), reason=str(exc))
        if proc is not None:
            record.update(peak_mib=proc.memory_info().peak_wset / 2**20)
        write(folder / "failure.json", record)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sites", nargs="+", choices=tuple(common.SITES), default=list(common.SITES))
    parser.add_argument("--cpu", type=int, default=17)
    probe(parser.parse_args())

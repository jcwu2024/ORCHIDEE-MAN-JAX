"""Evaluate saved decoder weights under prescribed surface exchange, never supplied flows."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from .delivery_capture import sha, verify
from .fit_water import identity, restore, scripts
from .paired_cost import pin


def variants(folder, info, norm):
    import jax
    import numpy as np

    from .water_decoder import init

    for key, trial in info["trials"].items():
        seed, feedback = trial["seed"], trial["arm"] == "feedback"
        yield key + "_fresh", init(seed, feedback), norm
        verify(len(trial["phases"]) == 2, "incomplete fit")
        for phase in trial["phases"]:
            suffix = str(phase["length"])
            choices = [(suffix, phase["checkpoint"])]
            if "budget_checkpoint" in phase:
                choices.append(("budget", phase["budget_checkpoint"]))
            for label, digest in choices:
                name = key + "_" + label
                p, saved = restore(folder / (name + ".npz"), digest, seed, feedback, norm)
                jax.tree.map(np.testing.assert_array_equal, norm, saved)
                yield name, p, saved


def metrics(f, labels, q, out, continuous, env, diagnostic):
    import jax
    import numpy as np

    from .decoder_metrics import summarize

    verify(all(np.isfinite(x).all() for x in jax.tree.leaves((q, out))), "non-finite forecast")
    record = summarize(f, labels, q, out, continuous=continuous)
    exit_h = out.soil.us.sum(-1)
    dawn_h = f["inlet_us"][:, 0].sum(-1)
    if continuous:
        dawn_h[1:] = exit_h[:-1, -1]
    h = np.column_stack((dawn_h, exit_h[:, :-1]))
    gpp = diagnostic(dict(env, humrel=h))
    record.update(
        diagnostic_gpp=float(gpp.sum()),
        gpp_abs_days=float(np.abs((gpp - f["gpp"]).sum(1)).sum()),
        face_rmse=float(np.sqrt(np.mean((q[..., 1:11] - labels.proposal[..., 1:11]) ** 2))),
        light_supply_steps=int(((h > 1e-8) & (f["swdown"] > 1e-8)).sum()),
        under_steps=int(out.under.sum()),
        below_zero_steps=int((out.before_corrections <= 0).any(-1).sum()),
        peak_correction_mm=float(np.max(abs(out.drain - q[..., 11]))),
        removed_overflow_mm=float((out.drain - out.drain_used).sum()),
    )
    return record


def evaluate(p, norm, dz, sample, f, labels, advance, env, diagnostic):
    """Compare independent single days, a new start at Jan 5 and continuous use from Jan 1."""
    import jax
    import numpy as np

    def take(tree, i):
        return jax.tree.map(lambda x: x[i], tree)

    p, norm, dz = jax.device_put((p, norm, dz))
    result = {}
    intervals = [("reset", 0, len(f["istp"])), ("continuous", 0, len(f["istp"]))]
    if len(f["istp"]) >= 101:
        intervals.append(("jan5_7", 4, 7))
    for label, lo, hi in intervals:
        continuous = label != "reset"
        history = []
        for i in range(lo, hi):
            if i == lo or not continuous:
                state = take(sample.dawn, i)
            state, output = advance(p, norm, dz, state, take(sample.days, i))
            history.append(jax.device_get(output))
        q, out = jax.tree.map(lambda *v: np.stack(v), *history)
        reference, truth, environment = take((f, labels, env), slice(lo, hi))
        result[label] = metrics(reference, truth, q, out, continuous, environment, diagnostic)
    return result


def run(args):
    start = perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .canopy_cost import capture, prepare
    from .decoder_learning import load_site, scales
    from .delivery_feedback import canopy
    from .interface_resolution import calculate, environment
    from .water_decoder import day_step, weather_code

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [args.cpu], "CPU x64")
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    data = {s: load_site(args.source, s) for s in ("109", "359")}
    frames, _, _, _, template_hash = capture(args.root)
    template = prepare(frames)
    c3 = jax.jit(jax.vmap(canopy, in_axes=(0, None)))

    def diagnostic(env):
        return calculate(c3, env, template)

    @jax.jit
    def advance(p, norm, dz, state, day):
        code = weather_code(p, norm, day.weather[None])[0]
        return day_step(p, norm, dz, state, day, code)

    report = dict(
        **identity(args),
        scripts=scripts(["check_water", "decoder_metrics"]),
        template=template_hash,
        inputs={s: item[3] for s, item in data.items()},
        reference={},
        experiments={},
    )
    environments = {}
    for site, (_, f, _, _) in data.items():
        env = environments[site] = environment(f)
        np.testing.assert_allclose(diagnostic(env), f["gpp"], atol=1e-10, rtol=0)
        report["reference"][site] = dict(
            gpp=float(f["gpp"].sum()),
            light=int((f["swdown"] > 1e-8).sum()),
            active=int(((f["swdown"] > 1e-8) & (f["humrel"] > 1e-8)).sum()),
            drain=float(f["drain"].sum()),
            uptake=float(f["sink"].sum()),
        )
    for folder in args.fits:
        raw = (folder / "run.json").read_bytes()
        info = json.loads(raw)
        verify(info["physics"] == report["physics"], "different physics")
        verify(len(info["trials"]) == 2 * len(info["seeds"]), "incomplete comparison")
        verify({s: d[3] for s, d in data.items() if s in info["train"]} == info["inputs"], "different inputs")
        verify(scripts(list(info["scripts"])) == info["scripts"], "source changed after fitting")
        norm = scales([data[s] for s in info["train"]]).network
        exp = report["experiments"][folder.name] = dict(fit=sha(raw), train=info["train"], trials={})
        for name, p, saved in variants(folder, info, norm):
            trial = exp["trials"][name] = {}
            for site, (sample, f, labels, _) in data.items():
                rec = evaluate(p, saved, f["dz"][0, 0], sample, f, labels, advance, environments[site], diagnostic)
                trial[site] = rec
                full = rec["continuous"]
                print(
                    folder.name,
                    name,
                    site,
                    "face",
                    round(full["face_rmse"], 6),
                    "mc",
                    round(full["mc_rmse"], 6),
                    "root/light",
                    full["root_days"],
                    full["light_gate_steps"],
                    "infeasible",
                    full["infeasible_steps"],
                    "GPP",
                    round(full["diagnostic_gpp"], 3),
                    flush=True,
                )
        report.update(
            wall_s=perf_counter() - start, cpu_s=process_time(), peak_mib=proc.memory_info().peak_wset / 2**20
        )
        (dest / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "source", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--fits", nargs="+", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    run(parser.parse_args())

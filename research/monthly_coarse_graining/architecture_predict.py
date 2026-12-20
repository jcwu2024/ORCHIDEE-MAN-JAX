"""Independent strict and signed predictors for the registered encoder/gate comparison."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_run, rooted_assess, shared_fit, signed_audit, weak_directions, window_fit
from . import training_catalog as catalog
from . import training_replay as replay
from .compact_audit import sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

PLAN = Path(__file__).with_name("ARCHITECTURE_PROTOCOL.md")
PROTOCOL = "295f881b4df8e1d4eab1e5ca6b5adcc34ddc58efa799db511e54f40dd3f24302"
SOURCES = tuple(
    dict.fromkeys(
        window_fit.SOURCES
        + rooted_assess.Rooted.sources
        + signed_audit.SOURCES
        + ("architecture_network", "architecture_model", "architecture_predict")
    )
)
BASE = window_fit.BASE / "architecture_526334f9"
COUNTS = {"control": 34512, "attention": 34680, "timescale": 34512}
PREVIOUS = "fa12b03f81b2c9416736f3278c7ee7b685185bc975bfa2c24ee8092767e41ec9"


def config(variant):
    verify(variant in COUNTS, "unknown candidate")
    return dict(**replay.CONFIG, variant=variant)


def restore(path, digest, network):
    from . import architecture_network
    from .daily_boundary import Norm, Scale

    def scale(n):
        return Scale(np.zeros(n), np.ones(n))

    verify(network == config(network["variant"]), "unexpected network layout")
    template = (architecture_network.initialize(**network), Norm(scale(13), scale(()), scale(11)))
    p, norm = shared_fit.load_tree(path, digest, template)
    verify(all(np.all(s.divisor > 0) for s in norm), "invalid scales")
    return p, norm


def load_fit(folder, which=None):
    folder = Path(folder)
    r = replay.read(folder / "run.json")
    verify(
        all(r["source"][k] == v for k, v in scripts(SOURCES).items())
        and r["contract"]["protocol"] == PROTOCOL == sha(PLAN),
        "changed forecast code or protocol",
    )
    step = r["completed"] if which is None else which
    ck = r["checkpoints"][str(step)]
    p, norm = restore(folder / ck["file"], ck["sha"], r["network"])
    return p, norm, dict(step=step, network=r["network"], weights=ck["sha"], report=sha(folder / "run.json"))


class Predict:
    """Strict three-year blocks carry every state, signed forecasts run the whole window once."""

    def __init__(self, p, norm, variant, backend, builds):
        verify(variant in COUNTS and backend in ("strict", "signed"), "unknown candidate or backend")
        self.p, self.norm = p, norm
        self.variant, self.backend = variant, backend
        self.compiler = signed_audit.Compiler(builds)

    def __call__(self, case, params):
        import jax

        from . import architecture_model as model
        from . import rooted_model

        variant = self.variant
        initial = rooted_model.begin(self.p, case.state)
        key = variant + "_" + self.backend
        if self.backend == "strict":

            def block(site, state, values, part, p, norm):
                encoded = model.encode(p, norm, part, variant=variant)
                return model.scan(site, state, values, encoded, p, norm, variant=variant, signed=False)

            state, parts, times = initial, [], []
            for i in range(0, len(case.days.end_clock), 1095):
                days = jax.tree.map(lambda x: x[i : i + 1095], case.days)
                (state, part), timing = self.compiler.run(key, block, case.site, state, params, days, self.p, self.norm)
                parts.append(jax.device_get(part))
                times.append(timing)
            daily = jax.tree.map(lambda *xs: np.concatenate(xs, axis=0), *parts)
            end = jax.device_get(state)
            costs = dict(segments=len(parts), samples=[{k: sum(t[k] for t in times) for k in ("wall_s", "cpu_s")}])
        else:

            def continuous(site, column, values, days, p, norm):
                end, (daily, pred, _) = model.integrate(
                    site, column, values, days, p, norm, variant=variant, trace=True, remat=True
                )
                return end, daily, pred.end

            (end, daily, _), timing = self.compiler.run(
                key, continuous, case.site, case.state, params, case.days, self.p, self.norm
            )
            end, daily = jax.device_get((end, daily))
            costs = dict(timing=timing)
        fields = package.flatten(daily)
        return end, fields, dict(**daily_run.audit(fields, jax.device_get(initial), end), **costs)


def predictors(folder, ck, builds):
    p, norm, actual = load_fit(folder, ck["step"])
    verify(ck == actual, "checkpoint provenance")
    return {k: Predict(p, norm, ck["network"]["variant"], k, builds) for k in ("strict", "signed")}


def control(args):
    """Require both new entry points to replay the archived M48 result, without fitting or selecting."""
    start, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    from . import rooted_boundary

    source = scripts(SOURCES)
    old = args.root / window_fit.BASE / "window29_3ab85a80"
    prior, digest = weak_directions.complete_report(old / "weak/short")
    verify(digest == PREVIOUS and prior["runtime"] == ident and sha(PLAN) == PROTOCOL, "fixed training-only control")
    site = "021.0-111.0"
    meta = window_fit.verify_fit(args.root, old / "fit/short")
    _, _, inputs, _ = window_fit.checked_inputs(args.root, "short")
    case = catalog.TrainingWindows("core29", inputs, ident).case(site, 6)
    p, norm, ck = rooted_boundary.load_fit(old / "fit/short")
    verify(
        ck == prior["candidate"]["fit"]
        and ck["network"] == replay.CONFIG
        and ck["step"] == 730
        and meta["physics"] == replay.PHYSICS,
        "unchanged M48 weights",
    )
    builds, results, checks = {}, {}, {}
    for kind in ("strict", "signed"):
        forecast = Predict(p, norm, "control", kind, builds)
        out = weak_directions.attempt(forecast, case, case.params)
        verify(out[0] is not None, out[2].get("reason", "original forecast failed"))
        results[kind] = out
        previous = prior["sites"][site]["arms"]["base"][kind]
        checks[kind] = weak_directions.repeat_check(old / "weak/short" / site, kind, "base", previous, out)
        verify(checks[kind]["passed"], "archived weather/plant trajectory changed")
    match = weak_directions.overlap(**results)
    verify(match["passed"] and scripts(SOURCES) == source and sha(PLAN) == PROTOCOL, "entry points or sources changed")
    record = dict(
        **identity(args),
        source=source,
        runtime=ident,
        protocol=PROTOCOL,
        builds=builds,
        reference=digest,
        site=site,
        weights=ck,
        overlap=match,
        checks=checks,
        audit={k: v[2] for k, v in results.items()},
        cpu_s=process_time() - c,
        wall_s=perf_counter() - start,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha(args.output / "run.json")))
    print({k: v["max_abs"] for k, v in checks.items()}, match["max_abs"], record["cpu_s"], record["wall_s"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    control(cli.parse_args())

"""B24b autonomous daily entry LAI and original allocation-direction forecasts."""

import argparse
import os
from pathlib import Path
from time import perf_counter, process_time

ENV = dict(
    PJRT_NPROC="1",
    JAX_ENABLE_X64="1",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
BASE = Path("outputs/research/monthly_coarse_graining/bridge_644ca7bf/trials")
PLAN = Path(__file__).with_name("BRIDGE_LEAF_PROTOCOL.md")
PLAN_SHA = "c7d2da5206247834dae1a26b8463cd3c9b3b511ced2f7cb73fdbed9d4769f688"
NAMES, SEEDS = ("leaf", "leaf_pair"), (43, 71)
ARMS = ("base", "alloc_minus", "alloc_plus")
GROUPS = {"training": 38, "diagnostic": 8, "legacy": 8}
REQUIRED = {"training": 38, "diagnostic": 8, "legacy": 7}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--name", choices=NAMES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--kind", choices=("forecast", "report"), default="forecast")
    args = parser.parse_args(argv)
    if args.kind == "forecast" and (args.name is None or args.seed is None):
        parser.error("forecast requires --name and --seed")
    if args.kind == "report" and (args.name is not None or args.seed is not None):
        parser.error("report reads all models and seeds")
    return args


# ruff: noqa: E402
if __name__ == "__main__":
    import psutil

    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])

import numpy as np

from . import bridge_canopy_probe as canopy
from . import bridge_direction_weak as direction
from . import compact_package as package
from . import daily_run, signed_audit
from . import weak_directions as weak
from .compact_audit import read_json
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .spatial_evidence import digest

DAYS = canopy.DAYS
BACKENDS = weak.BACKENDS
OLD_FAILURE = direction.OLD_FAILURE
LIMIT = canopy.LIMIT
LEAF_FIELDS = ("leaf.lai", "leaf.carbon_end", "leaf.half_gpp", "leaf.half_active", "leaf.layers")


def protocol_digest():
    value = sha(PLAN.read_bytes())
    verify(value == PLAN_SHA, "registered B24b leaf protocol")
    return value


def location(root, name, seed):
    verify(name in NAMES and seed in SEEDS, "B24b leaf prediction scope")
    return Path(root) / BASE / name / "leaf" / str(seed)


def source_ids():
    # The extensible trial registry is re-verified by accepted() instead of
    # freezing its whole module when other models are registered later.
    return canopy.source_ids() | scripts(("bridge_leaf_probe", "rooted_model", "signed_rooted", "daily_run"))


def trial_fit(root, name, seed, ident, active, physics):
    from . import bridge_trials as trials

    verify(trials.BASE == BASE and tuple(trials.SEEDS) == SEEDS, "B24b trial registry")
    path, meta, roster, ck, proof = trials.accepted(root, name, seed, ident)
    verify(
        active == set(roster)
        and meta["physics"] == physics
        and meta["runtime"] == ident
        and meta["completed"] == ck["step"] == 232
        and meta["variant"] == "m48"
        and meta["epochs"] == 4
        and meta["contract"]["total_years"] == 9840
        and proof["protocol"] == PLAN_SHA
        and proof["nlong"] == 8
        and proof["name"] == name
        and proof["seed"] == seed
        and ck["network"] == meta["network"]
        and digest(Path(path) / meta["checkpoints"]["232"]["file"]) == ck["weights"],
        "B24b accepted M48 checkpoint",
    )
    return Path(path).resolve(), meta, ck, proof


def original(root, ident, seed):
    """Reuse the signed B24a replay and its frozen B18 joint prediction receipt."""
    record, key = canopy.sealed(root, "joint", seed, ident)
    base = read_json(direction.forecast_path(root, "joint", seed) / "run.json", canopy.ORIGINAL["joint", seed])
    verify(record["original"] == canopy.ORIGINAL["joint", seed], "B24a frozen joint receipt")
    return record, base, key


def check_groups(groups, context):
    verify(
        groups == context["groups"]
        and {g: len(sites) for g, sites in groups.items()} == GROUPS
        and len({s for sites in groups.values() for s in sites}) == sum(GROUPS.values()) == 54
        and OLD_FAILURE in groups["legacy"],
        "B24b original B24a group roster",
    )


def scan_trace(site, initial, params, days, p, norm, advance):
    """The original transition supplies its own actual entry LAI and end leaf carbon."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import rooted_model

    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0)
        & (jnp.abs(site.initial_roots.sum() - 1) < 1e-10),
        "B24b original rooted domain",
    )
    encoded = rooted_model.encode(p, norm, days)

    def step(state, day):
        new, (daily, _, exchange) = advance(site, state, params, day, p, norm, trace=True)
        # Native annual opening modifies inundation and the season flag,
        # leaving the entry leaf area unchanged.
        fields = dict(
            lai=state.plant.lai,
            carbon_end=new.plant.carbon[0],
            half_gpp=exchange.gpp,
            half_active=exchange.assimilate,
        )
        return new, (daily, fields)

    return jax.lax.scan(step, initial, encoded)


def signed_trace(site, column, params, days, p, norm):
    from . import rooted_model, signed_rooted

    return scan_trace(site, rooted_model.begin(p, column), params, days, p, norm, signed_rooted.advance)


def strict_trace(site, initial, params, days, p, norm):
    from . import rooted_model

    return scan_trace(site, initial, params, days, p, norm, rooted_model.advance)


def validate_trace(fields, final, case, table, backend):
    """Verify actual leaf timing, native half-hour GPP and the original strict daily condition."""
    n = len(case.days.end_clock)
    verify(backend in BACKENDS and n == DAYS and all(k in fields for k in LEAF_FIELDS), "B24b leaf trace schema")
    lai, carbon = fields["leaf.lai"], fields["leaf.carbon_end"]
    gpp, active, layers = fields["leaf.half_gpp"], fields["leaf.half_active"], fields["leaf.layers"]
    verify(
        lai.shape == carbon.shape == layers.shape == (n,)
        and gpp.shape == active.shape == (n, 48)
        and active.dtype == np.bool_
        and all(np.isfinite(v).all() for v in (lai, carbon, gpp, layers))
        and (lai >= 0).all()
        and (carbon >= 0).all(),
        "B24b entry and end leaf carbon trace",
    )
    np.testing.assert_array_equal(fields["clock"], case.days.end_clock)
    np.testing.assert_array_equal(lai[0], case.state.plant.lai)
    np.testing.assert_allclose(lai[1:], 0.0153 * carbon[:-1], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(carbon[-1], final["column.plant.carbon"][0])
    np.testing.assert_allclose(final["column.plant.lai"], 0.0153 * carbon[-1], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(layers, canopy.layers(lai, table))
    np.testing.assert_array_equal(gpp[~active], 0.0)
    np.testing.assert_array_equal(active.sum(1), fields["active"])
    np.testing.assert_array_equal((gpp < 0).sum(1), fields["carbon.negative_half_hours"])
    np.testing.assert_allclose(gpp.sum(1), fields["obs"][:, 0], atol=LIMIT, rtol=0)
    verify(
        int(final["column.clock"]) == int(fields["clock"][-1]) == 140160
        and (backend != "strict" or (fields["obs"][:, 0] >= 0).all()),
        "B24b strict native nonnegative daily GPP or clock",
    )


class Predictor:
    def __init__(self, p, norm, compiler, backend):
        self.p, self.norm, self.compiler, self.backend = p, norm, compiler, backend

    def __call__(self, case, params):
        import jax

        from . import rooted_model

        initial = rooted_model.begin(self.p, case.state)
        values = (case.site, params, self.p, self.norm)
        if self.backend == "signed":
            (end, (daily, probe)), timing = self.compiler.run(
                "leaf_signed", signed_trace, case.site, case.state, params, case.days, self.p, self.norm
            )
            daily, probe = jax.device_get((daily, probe))
            times = dict(timing=timing)
        else:
            state, chunks, timings = initial, [], []
            for start in range(0, DAYS, 1095):
                days = jax.tree.map(lambda v: v[start : start + 1095], case.days)
                (state, result), timing = self.compiler.run(
                    "leaf_strict", strict_trace, values[0], state, values[1], days, values[2], values[3]
                )
                chunks.append(jax.device_get(result))
                timings.append(timing)
            end = state
            daily, probe = jax.tree.map(lambda *parts: np.concatenate(parts, axis=0), *chunks)
            times = dict(segments=len(chunks), samples=timings)
        end = jax.device_get(end)
        fields = package.flatten(daily)
        checks = daily_run.audit(fields, jax.device_get(initial), end)
        fields.update({"leaf." + k: v for k, v in probe.items()})
        table = np.asarray(case.site.exchange.parameters["lai_light"].laitab)
        fields["leaf.layers"] = canopy.layers(fields["leaf.lai"], table)
        validate_trace(fields, package.flatten(dict(column=end)), case, table, self.backend)
        return end, fields, dict(**checks, **times)


def upstream(group, reason):
    return dict(
        group=group,
        status="upstream_failed",
        reason=reason,
        arms={
            arm: {
                **{b: dict(status="upstream_failed", reason=reason) for b in BACKENDS},
                "comparison": dict(status="upstream_failed"),
            }
            for arm in ARMS
        },
    )


def arm_case(case, original_site, arm):
    changed, params, config = direction.training_secants.intervention(case, arm)
    verify(
        config == original_site["configuration"][arm]
        and original_site["case"] == case.origin["case"]
        and original_site["initial"] == case.origin["initial"]
        and original_site["forcing"] == case.origin["forcing"],
        "B24b original state, weather and intervention identity",
    )
    np.testing.assert_array_equal(params, original_site["reference"][arm]["parameters"])
    np.testing.assert_array_equal(changed.site.arjv, case.site.arjv)
    return changed, params, config


def record_site(args, context, prior, baseline, site, group, predictors):
    old = baseline["sites"][site]
    if site == OLD_FAILURE:
        verify(old["status"] == prior["sites"][site]["status"] == "upstream_failed", "B24b upstream failure")
        return upstream(group, old["reason"])
    verify(old["status"] == "physically_admitted", "B24b original physical admission")
    case = direction.case_for(context, group, site)
    folder = args.output / site
    for backend in BACKENDS:
        (folder / backend).mkdir(parents=True)
    table = np.asarray(case.site.exchange.parameters["lai_light"].laitab)
    result = dict(
        group=group,
        status="physically_admitted",
        case=case.origin["case"],
        initial=case.origin["initial"],
        forcing=case.origin["forcing"],
        table=table.tolist(),
        arms={},
    )
    start, wall = process_time(), perf_counter()
    for arm in ARMS:
        changed, params, config = arm_case(case, old, arm)
        verify(prior["sites"][site]["arms"][arm]["table"] == table.tolist(), "B24a same optical layer table")
        outcomes = {}
        entry = result["arms"][arm] = {
            "configuration": config,
            "reference": prior["sites"][site]["arms"][arm]["reference"],
        }
        for backend in BACKENDS:
            tick, t = process_time(), perf_counter()
            outcomes[backend] = fields, final, attempt = weak.attempt(predictors[backend], changed, params)
            attempt.update(attempt_cpu_s=process_time() - tick, attempt_wall_s=perf_counter() - t)
            entry[backend] = attempt
            weak.persist(folder / backend, arm, fields, final, attempt)
        entry["comparison"] = weak.overlap(**outcomes)
    result.update(cpu_s=process_time() - start, wall_s=perf_counter() - wall)
    return result


def check_scope(record, context, prior, baseline):
    check_groups(record["groups"], context)
    verify(
        record["groups"] == prior["groups"] == baseline["groups"]
        and record["inputs"] == prior["inputs"] == baseline["inputs"] == context["proof"],
        "B24b frozen group and input identity",
    )
    sites = {s: g for g, members in record["groups"].items() for s in members}
    verify(set(record["sites"]) == set(sites), "B24b all planned sites")
    for site, group in sites.items():
        item, old = record["sites"][site], baseline["sites"][site]
        verify(item["group"] == group and set(item["arms"]) == set(ARMS), "B24b site group and arm roster")
        if site == OLD_FAILURE:
            verify(item == upstream(group, old["reason"]), "B24b original failed site")
        else:
            verify(
                item["status"] == old["status"] == "physically_admitted"
                and all(item[k] == old[k] for k in ("case", "initial", "forcing")),
                "B24b original admitted site",
            )
            for arm in ARMS:
                actual = item["arms"][arm]
                verify(
                    actual["configuration"] == old["configuration"][arm]
                    and actual["reference"] == prior["sites"][site]["arms"][arm]["reference"],
                    "B24b frozen arm source",
                )


def seal(name, seed, report_digest):
    return dict(run=report_digest, name=name, seed=seed, planned=54 * len(ARMS))


def summary(record):
    return {
        group: {
            backend: dict(
                planned=len(sites) * len(ARMS),
                ok=sum(record["sites"][s]["arms"][a][backend]["status"] == "ok" for s in sites for a in ARMS),
                failed=sum(record["sites"][s]["arms"][a][backend]["status"] == "failed" for s in sites for a in ARMS),
                upstream=sum(
                    record["sites"][s]["arms"][a][backend]["status"] == "upstream_failed" for s in sites for a in ARMS
                ),
            )
            for backend in BACKENDS
        }
        for group, sites in record["groups"].items()
    }


def storage(folder):
    paths = list(folder.rglob("*.npz"))
    return dict(files=len(paths), bytes=sum(p.stat().st_size for p in paths))


def run(args):
    from . import batch_parents

    start, wall = process_time(), perf_counter()
    verify(
        args.output.resolve() == location(args.root, args.name, args.seed).resolve() and not args.output.exists(),
        "B24b fresh registered forecast",
    )
    proc, ident, worktree = direction.b16.environment(args)
    context = direction.load_inputs(args.root, ident)
    context["data"].cache_size = 1
    prior, baseline, key = original(args.root, ident, args.seed)
    check_groups(prior["groups"], context)
    verify(prior["inputs"] == baseline["inputs"] == context["proof"], "B24b frozen B18 inputs")
    ids = identity(args)
    path, meta, ck, proof = trial_fit(args.root, args.name, args.seed, ident, set(context["data"].rows), ids["physics"])
    p, norm, _ = batch_parents.restore(path, meta, 232)
    verify(ck["network"] == prior["candidate"]["network"], "B24b same M48 network")
    source = source_ids()
    record = dict(
        **ids,
        runtime=ident,
        worktree=worktree,
        environment=ENV,
        source=source,
        protocol=protocol_digest(),
        name=args.name,
        seed=args.seed,
        fit=ck,
        fit_path=str(path),
        fit_proof=proof,
        fit_receipt=digest(path / "complete.json"),
        canopy=key,
        original=prior["original"],
        inputs=context["proof"],
        groups=prior["groups"],
        arms=list(ARMS),
        sites={},
        builds={},
    )
    compiler = signed_audit.Compiler(record["builds"])
    predictors = {b: Predictor(p, norm, compiler, b) for b in BACKENDS}
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    for group, members in record["groups"].items():
        for site in members:
            try:
                record["sites"][site] = record_site(args, context, prior, baseline, site, group, predictors)
            except Exception as exc:
                write(
                    args.output / "failure.json",
                    dict(
                        site=site,
                        group=group,
                        reason=repr(exc),
                        cpu_s=process_time() - start,
                        wall_s=perf_counter() - wall,
                    ),
                )
                raise
            record.update(
                cpu_s=process_time() - start,
                wall_s=perf_counter() - wall,
                peak_mib=proc.memory_info().peak_wset / 2**20,
                peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
            )
            write(args.output / "run.json", record)
            print(args.name, args.seed, group, site, flush=True)
    check_scope(record, context, prior, baseline)
    final, _, final_key = original(args.root, ident, args.seed)
    verify(
        final_key == key
        and final["groups"] == prior["groups"]
        and direction.load_inputs(args.root, ident)["proof"] == context["proof"]
        and trial_fit(args.root, args.name, args.seed, ident, set(context["data"].rows), ids["physics"])
        == (path, meta, ck, proof)
        and source_ids() == source
        and protocol_digest() == record["protocol"],
        "B24b original case or accepted checkpoint changed",
    )
    record.update(
        summary=summary(record),
        storage=storage(args.output),
        cpu_s=process_time() - start,
        wall_s=perf_counter() - wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        peak_private_mib=proc.memory_info().peak_pagefile / 2**20,
    )
    write(args.output / "run.json", record)
    write(args.output / "complete.json", seal(args.name, args.seed, digest(args.output / "run.json")))
    return record


if __name__ == "__main__":
    if cli.kind == "report":
        from . import bridge_leaf_report

        bridge_leaf_report.run(cli)
    else:
        run(cli)

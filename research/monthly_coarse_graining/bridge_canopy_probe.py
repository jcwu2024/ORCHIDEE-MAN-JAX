"""B24a replay from sealed B18 checkpoints. Only the separate C3 diagnostic sees reference LAI."""

import os
from pathlib import Path
from time import perf_counter, process_time

from . import bridge_direction_weak as forecast

if __name__ == "__main__":
    import psutil

    cli = forecast.options()
    os.environ.update(forecast.ENV)
    psutil.Process().cpu_affinity([cli.cpu])

# ruff: noqa: E402
import numpy as np

from . import batch_parents, bridge_annual
from . import bridge_direction_weak_report as post
from . import bridge_root_long as replay
from . import compact_package as package
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts

BASE = forecast.BASE.parent / "canopy"
PLAN = Path(__file__).with_name("BRIDGE_CANOPY_PROTOCOL.md")
PLAN_SHA = "671bb1e8530bc4f2904d610ad90dd910387ec99db45f07b74e399dfe7f17be92"
KINDS, SEEDS = forecast.KINDS, forecast.SEEDS
ARMS = ("base", "alloc_minus", "alloc_plus")
GROUPS = ("diagnostic", "legacy", "training")
PILOT = "293.0-085.0"
DAYS, LIMIT = 2190, 1e-8
SOURCES = ("bridge_canopy_probe", "bridge_root_long", "bridge_annual", "batch_parents")
ORIGINAL = {
    ("joint", 43): "9eb84aac15d42ac0b8331fb7309b7619a996b444b8723a147522efe53f75145f",
    ("joint", 71): "6906a94ce47b7d75b849c64699ca6556dce1c7ff7d9b2b4f100edd4c6f24325c",
    ("rotate", 43): "2dd948b05e141fb85d5939a56ba655eea621102288259bf4a92887db474956dd",
    ("rotate", 71): "fd336687978e2b5b826494876fdede89ec557e8ab6fcee256d9eccce4ed8a775",
}
COLUMNS = tuple(
    (
        "clock lai physical_lai layers physical_layers gpp physical_gpp changed_gpp "
        "active physical_active changed_active active_changes sun h_abs_sum h_bias_sum q_abs_sum q_bias_sum "
        "vcmax physical_vcmax"
    ).split()
)


def location(root, kind, seed):
    verify(kind in KINDS and seed in SEEDS, "B24 model")
    return Path(root) / BASE / kind / str(seed)


def source_ids():
    return post.source_ids() | scripts(SOURCES)


def layers(lai, table):
    """Potential illuminated layers, independent of the activity mask (DIFFUCO 2524)."""
    table = np.asarray(table)
    verify(
        table.shape == (21,) and np.all(np.diff(table) > 0) and np.isfinite(table).all(), "B24 original optical table"
    )
    return np.sum(table[None, :-1] <= np.asarray(lai)[:, None], axis=-1)


def autonomous(site, column, params, days, p, norm):
    """Preserve the public signed daily transition. No target operands."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import signed_rooted as model

    checkify.check(
        jnp.all(site.heat.njsc == 2)
        & (site.initial_roots[0] == 0.0)
        & jnp.all(site.initial_roots >= 0)
        & (jnp.abs(site.initial_roots.sum() - 1) < 1e-10),
        "B24 single column roots",
    )
    encoded = model.model.encode(p, norm, days)

    def step(state, day):
        new, (daily, pred, x) = model.advance(site, state, params, day, p, norm, trace=True)
        fields = model.model.net.inlet(pred.end, state.humrel, state.qsurf)
        # Annual opening updates firstcall and inundation, not these four fields.
        plant = state.plant
        packet = dict(
            lai=plant.lai,
            veget=plant.veget,
            vcmax=plant.vcmax,
            temp_growth=plant.temp_growth,
            inundation=daily.inundation,
            humrel=fields.humrel,
            qsurf=fields.qsurf,
        )
        return new, (daily, packet, x.gpp, x.assimilate)

    return jax.lax.scan(step, model.model.begin(p, column), encoded)


def isolated(site, template, air, packet, lai):
    """Re-evaluate C3 without any propagation to the evolving plant or root weights."""
    import jax

    from . import daily_canopy

    def one(inputs):
        weather, z, value = inputs
        plant = template._replace(lai=value, veget=z["veget"], temp_growth=z["temp_growth"], vcmax=z["vcmax"])
        x = daily_canopy.evaluate(site, plant, weather, z["inundation"], z["humrel"], z["qsurf"])
        return x.gpp, x.assimilate

    return jax.lax.map(one, (air, packet, lai))


def daily_values(days, table, packet, truth, original, control, changed):
    gpp, active = original
    direct, mask = changed
    for value in (gpp, direct, control[0]):
        verify(value.shape == (DAYS, 48) and np.isfinite(value).all(), "B24 half-hour GPP")
    np.testing.assert_array_equal(active, control[1])
    np.testing.assert_array_equal(np.sign(gpp), np.sign(control[0]))
    np.testing.assert_array_equal(direct[~mask], 0.0)
    gap = float(np.abs(gpp - control[0]).max())
    verify(gap <= LIMIT, "B24 re-evaluated GPP differs")
    a, b = layers(packet["lai"], table), layers(truth["lai"], table)
    change = (active != mask).sum(1)
    unaffected = (a == b) & (change == 0)
    np.testing.assert_allclose(gpp[unaffected], direct[unaffected], atol=LIMIT, rtol=0)
    sun = np.asarray(days.air.swdown) > 1e-8
    fields = dict(
        clock=np.asarray(days.end_clock),
        lai=packet["lai"],
        physical_lai=truth["lai"],
        layers=a,
        physical_layers=b,
        gpp=gpp.sum(1),
        physical_gpp=truth["obs"][:, 0],
        changed_gpp=direct.sum(1),
        active=active.sum(1),
        physical_active=truth["active"].sum(1),
        changed_active=mask.sum(1),
        active_changes=change,
        sun=sun.sum(1),
        vcmax=packet["vcmax"],
        physical_vcmax=truth["vcmax"],
    )
    for key, name, factor in (("h", "humrel", 1.0), ("q", "qsurf", 1000.0)):
        diff = np.where(sun, (packet[name] - truth[name]) * factor, 0.0)
        fields[key + "_abs_sum"] = np.abs(diff).sum(1)
        fields[key + "_bias_sum"] = diff.sum(1)
    validate(fields, table)
    return fields, gap


def validate(z, table):
    verify(
        set(z) == set(COLUMNS) and all(v.shape == (DAYS,) and np.isfinite(v).all() for v in z.values()),
        "B24 daily fields",
    )
    np.testing.assert_array_equal(z["clock"], 35040 + 48 * np.arange(1, DAYS + 1))
    for pre in ("", "physical_"):
        np.testing.assert_array_equal(z[pre + "layers"], layers(z[pre + "lai"], table))
    for name in ("active", "physical_active", "changed_active", "active_changes", "sun"):
        verify(z[name].dtype.kind in "iu" and np.all((z[name] >= 0) & (z[name] <= 48)), "B24 half-hour counts")
    verify(np.all(np.abs(z["active"] - z["changed_active"]) <= z["active_changes"]), "B24 activity change count")
    for k in ("h", "q"):
        verify(np.all(np.abs(z[k + "_bias_sum"]) <= z[k + "_abs_sum"] + 1e-10), "B24 daylight errors")


def label(root, context, base, site, arm, case):
    info = base["sites"][site]
    group = info["group"]
    if arm == "base":
        _, _, folder, row = context["data"].paths[(site, 6)]
        folder = folder / "labels" / site
        report = row["report"]
    else:
        folder, report, _, _ = forecast.supplement_location(root, context, group, site, info["reference"])
    data, proof = forecast.daily_fit.labels(folder, case.origin, arm, case.days)
    original = info["reference"][arm]
    verify(
        report == proof["report"] == original["report"]
        and proof["daily"] == original["daily"]
        and proof["parameters"] == original["parameters"]
        and data["carbon.valid"].all()
        and np.max(np.abs(data["carbon.balance"])) < LIMIT,
        "B24 changed physical reference",
    )
    np.testing.assert_array_equal(data["lai"][0], case.state.plant.lai)
    np.testing.assert_allclose(data["lai"][1:], 0.0153 * data["carbon"][:-1, 0], atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(data["gpp"].sum(1), data["obs"][:, 0], atol=LIMIT, rtol=0.0)
    return data, dict(folder=folder.relative_to(root).as_posix(), **proof)


def replay_arm(args, context, base, site, arm, case, compiler, p, norm):
    import jax

    started = process_time(), perf_counter()
    original = base["sites"][site]
    adjusted, params, config = forecast.training_secants.intervention(case, arm)
    verify(
        config == original["configuration"][arm]
        and original["case"] == case.origin["case"]
        and original["forcing"] == case.origin["forcing"]
        and original["initial"] == case.origin["initial"],
        "B24 arm",
    )
    np.testing.assert_array_equal(adjusted.site.arjv, case.site.arjv)
    np.testing.assert_array_equal(params, original["reference"][arm]["parameters"])
    entry = original["arms"][arm]
    native = entry["signed"]
    verify(native["status"] == "ok", "B24 expected all existing signed forecasts")
    directory = forecast.forecast_path(args.root, args.kind, args.seed) / site / "signed"
    ref = package.read_npz(directory / (arm + ".npz"), native["daily"])
    prior = package.read_npz(directory / (arm + "-end.npz"), native["final"])
    result, execution = compiler.run("autonomous", autonomous, adjusted.site, case.state, params, case.days, p, norm)
    final, (daily, packet, gpp, active) = jax.device_get(result)
    error, gs = replay.compare_dict(ref, package.flatten(daily))
    end, _ = replay.compare_dict(prior, package.flatten(dict(column=final)))
    np.testing.assert_array_equal(daily.active, active.sum(1))
    np.testing.assert_allclose(gpp.sum(1), daily.obs[:, 0], rtol=0, atol=LIMIT)
    np.testing.assert_array_equal(daily.clock, case.days.end_clock)
    np.testing.assert_array_equal(packet["lai"][0], case.state.plant.lai)
    # Only after an autonomous run and comparison do we read physical labels.
    truth, proof = label(args.root, context, base, site, arm, case)
    same = (adjusted.site, case.state.plant, case.days.air, packet)
    control, first = compiler.run("isolated", isolated, *same, packet["lai"])
    changed, second = compiler.run("isolated", isolated, *same, truth["lai"])
    table = np.asarray(adjusted.site.exchange.parameters["lai_light"].laitab)
    fields, gap = daily_values(
        case.days, table, packet, truth, (gpp, active), jax.device_get(control), jax.device_get(changed)
    )
    path = args.output / site / (arm + ".npz")
    digest = package.save_npz(path, fields)
    for k, v in package.read_npz(path, digest).items():
        np.testing.assert_array_equal(v, fields[k])
    strict = entry["strict"]
    return dict(
        status="ok",
        strict_status=strict["status"],
        strict_reason=strict.get("reason", ""),
        sha=digest,
        control_max_abs=max(error, end),
        control_gs=gs,
        control_c3=gap,
        control_activity=True,
        table=table.tolist(),
        daily=native["daily"],
        final=native["final"],
        reference=proof,
        parameters=params.tolist(),
        autonomous=execution,
        original_c3=first,
        changed_c3=second,
        cpu_s=process_time() - started[0],
        wall_s=perf_counter() - started[1],
    )


def metric_identity(root, kind, seed, record, base):
    verify(
        record["original"] == ORIGINAL[kind, seed]
        and record["groups"] == base["groups"]
        and record["candidate"] == base["training"]["fit"]
        and record["inputs"] == base["inputs"]
        and record["seed"] == seed
        and record["kind"] == kind
        and record["model"] == "signed"
        and record["physics"] == base["physics"]
        and record["runtime"] == base["runtime"]
        and record["backend"] == "cpu"
        and record["precision"] == "float64"
        and record["source"] == source_ids()
        and record["protocol"] == sha(PLAN) == PLAN_SHA,
        "B24 model provenance",
    )
    verify(set(record["sites"]) == set(base["sites"]) and list(record["sites"])[0] == PILOT, "B24 site list")
    for site, item in record["sites"].items():
        old = base["sites"][site]
        verify(item["group"] == old["group"] and set(item["arms"]) == set(ARMS), "B24 arm grid")
        if site == forecast.OLD_FAILURE:
            verify(
                item["status"] == old["status"] == "upstream_failed"
                and item["reason"] == old["reason"]
                and all(x["status"] == x["strict_status"] == "upstream_failed" for x in item["arms"].values()),
                "B24 upstream failure",
            )
            continue
        verify(item["status"] == "ok" and old["status"] == "physically_admitted", "B24 status")
        for arm, x in item["arms"].items():
            signed = old["arms"][arm]["signed"]
            strict = old["arms"][arm]["strict"]
            truth = old["reference"][arm]
            verify(
                x["status"] == signed["status"] == "ok"
                and x["strict_status"] == strict["status"]
                and x["strict_reason"] == strict.get("reason", "")
                and x["daily"] == signed["daily"]
                and x["final"] == signed["final"]
                and x["reference"]["report"] == truth["report"]
                and x["reference"]["daily"] == truth["daily"]
                and x["parameters"] == truth["parameters"]
                and x["control_activity"] is True
                and all(0 <= x[k] <= LIMIT for k in ("control_max_abs", "control_c3"))
                and np.isfinite(x["control_gs"])
                and x["control_gs"] >= 0,
                "B24 changed comparison or missing control",
            )
    folder = Path(base["fit_path"])
    checkpoint = record["candidate"]
    metadata = read_json(folder / "run.json", checkpoint["report"])
    verify(
        sha(folder / metadata["checkpoints"]["232"]["file"]) == checkpoint["weights"]
        and sha(forecast.forecast_path(root, kind, seed) / "run.json") == record["original"],
        "B24 changed inputs",
    )


def read(root, record, site, arm):
    """Independent read of the reduced daily output and its actual label archive."""
    entry = record["sites"][site]["arms"][arm]
    folder = location(root, record["kind"], record["seed"])
    verify(
        arm in ARMS and site in record["groups"][record["sites"][site]["group"]] and entry["status"] == "ok",
        "B24 unavailable forecast",
    )
    fields = package.read_npz(folder / site / (arm + ".npz"), entry["sha"])
    validate(fields, entry["table"])
    origin = entry["reference"]
    physical = Path(root) / origin["folder"]
    verify(physical.resolve().is_relative_to(Path(root).resolve()), "B24 physical label path")
    receipt = read_json(physical / "run.json", origin["report"])
    verify(receipt["arms"][arm]["sha"] == origin["daily"], "B24 original label receipt")
    truth = bridge_annual.selected_npz(
        physical / (arm + ".npz"), origin["daily"], ("clock", "lai", "vcmax", "obs", "active")
    )
    np.testing.assert_array_equal(fields["clock"], truth["clock"])
    np.testing.assert_array_equal(fields["physical_gpp"], truth["obs"][:, 0])
    np.testing.assert_array_equal(fields["physical_active"], truth["active"].sum(1))
    for k in ("lai", "vcmax"):
        np.testing.assert_array_equal(fields["physical_" + k], truth[k])
    saved = forecast.forecast_path(root, record["kind"], record["seed"]) / site / "signed"
    daily = package.read_npz(saved / (arm + ".npz"), entry["daily"])
    np.testing.assert_array_equal(daily["clock"], fields["clock"])
    np.testing.assert_array_equal(daily["active"], fields["active"])
    np.testing.assert_allclose(daily["obs"][:, 0], fields["gpp"], atol=LIMIT, rtol=0)
    return fields


def sealed(root, kind, seed, ident):
    folder = location(root, kind, seed)
    seal = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", seal["run"])
    verify(
        not (folder / "failure.json").exists()
        and r["runtime"] == ident
        and r["environment"] == forecast.ENV
        and seal == dict(run=seal["run"], planned=162, replayed=159),
        "B24 seal",
    )
    base = read_json(forecast.forecast_path(root, kind, seed) / "run.json", ORIGINAL[kind, seed])
    metric_identity(root, kind, seed, r, base)
    return r, seal["run"]


def run(args):
    cpu, wall = process_time(), perf_counter()
    root, kind, seed, path = args.root, args.kind, args.seed, args.output
    verify(
        path.resolve() == location(root, kind, seed).resolve() and not path.exists() and sha(PLAN) == PLAN_SHA,
        "B24 fresh registered location",
    )
    proc, ident, tree = forecast.b16.environment(args)
    context = forecast.load_inputs(root, ident)
    context["data"].cache_size = 1
    base, evidence = post.load_model(root, context, ident, kind, seed)
    verify(evidence["run"] == ORIGINAL[kind, seed], "B24 B18 source")
    entry = evidence["fit"]
    fit = Path(evidence["fit_path"])
    p, norm, _ = batch_parents.restore(fit, read_json(fit / "run.json", entry["report"]), 232)
    groups = {k: context["groups"][k] for k in GROUPS}
    r = dict(
        **identity(args),
        runtime=ident,
        worktree=tree,
        source=source_ids(),
        environment=forecast.ENV,
        protocol=PLAN_SHA,
        seed=seed,
        kind=kind,
        model="signed",
        groups=groups,
        inputs=context["proof"],
        original=evidence["run"],
        candidate=entry,
        sites={},
        builds={},
    )
    path.mkdir(parents=True)
    compiler = forecast.signed_audit.Compiler(r["builds"])

    def measure():
        m = proc.memory_info()
        r.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - wall,
            peak_mib=m.peak_wset / 2**20,
            private_mib=m.peak_pagefile / 2**20,
        )
        verify(proc.cpu_affinity() == [args.cpu] and r["peak_mib"] < 3072, "B24 local CPU or memory")

    slots = [(s, g) for g, sites in groups.items() for s in sites]
    slots.sort(key=lambda pair: pair[0] != PILOT)
    current = arm = None
    write(path / "run.json", r)
    try:
        for i, (current, group) in enumerate(slots, 1):
            original = base["sites"][current]
            if original["status"] == "upstream_failed":
                fail = dict(status="upstream_failed", strict_status="upstream_failed", strict_reason=original["reason"])
                item = dict(
                    group=group, status="upstream_failed", reason=original["reason"], arms=dict.fromkeys(ARMS, fail)
                )
            else:
                case = forecast.case_for(context, group, current)
                (path / current).mkdir()
                item = dict(group=group, status="ok", reason="", arms={})
                for arm in ARMS:
                    item["arms"][arm] = replay_arm(args, context, base, current, arm, case, compiler, p, norm)
            r["sites"][current] = item
            if i == 1:
                verify(current == PILOT and item["status"] == "ok", "B24 pilot")
                for arm in ARMS:
                    read(root, r, current, arm)
            measure()
            write(path / "run.json", r)
            if i == 1 or i % 5 == 0 or i == len(slots):
                print(kind, seed, i, current, round(r["cpu_s"], 2), r["peak_mib"], flush=True)
        metric_identity(root, kind, seed, r, base)
        measure()
        write(path / "run.json", r)
        write(path / "complete.json", dict(run=sha(path / "run.json"), planned=162, replayed=159))
        print("sealed", sealed(root, kind, seed, ident)[1], flush=True)
    except Exception as exc:
        write(
            path / "failure.json",
            dict(site=current, arm=arm, reason=repr(exc), cpu_s=process_time() - cpu, wall_s=perf_counter() - wall),
        )
        raise


if __name__ == "__main__":
    run(cli)

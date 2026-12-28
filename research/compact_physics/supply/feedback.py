"""Bounded 141 research replay. No restart, label, candidate, or publication writes.

The remote trace starts at the two archived Linux checkpoints. The optional
host comparison evaluates only the isolated, single-PFT canopy exchange on
the captured operands, never the soil model or a trajectory.
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from jax_orchidee.sechiba import diffuco as df
from research.compact_physics import phase_long as base
from research.compact_physics import phase_scan as scan
from research.compact_physics.supply import match, panel, portable, quota, remote, resume, stream
from research.monthly_coarse_graining import compact_exchange as exchange
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, compact_safe_c3
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import sha, verify

PANEL = "63b08f7774d9be5d4fe82b1560d42049c13e3909"
CLOCKS = (*range(1029, 1036), 2999, 3000, 3529, 3530, 20568, 20569, 20570)
WINDOW = 73
SWAPS = ("qsurf", "humrel", "vcmax", "lai", "temp_growth", "veget")
STEPS = ("gsmean", "temp_sol", "gpp", "transpir", "wet", "bare", "growth", "stempdiag", "active")


def plain(site, e):
    return scan.interval(site, e["plant"], e["inundation"], (e["fast"], e["liq"]), e["air"], observe=True)


def save_entries(site, state, params, days):
    interval = scan.interval

    def before(site, plant, inundation, carry, air, *, observe):
        nxt, (forcing, ledger, ice, stats, detail) = interval(site, plant, inundation, carry, air, observe=observe)
        e = dict(plant=plant, inundation=inundation, fast=carry[0], liq=carry[1], air=air)
        return nxt, (forcing, ledger, ice, stats, dict(**detail, inlet=e))

    with patch.object(scan, "interval", before):
        return scan.integrate(site, state, params, days, labels=True, observe=True)


def measured(site, e):
    """Observe exchange operands and outputs without feeding them back."""
    original = scan.model.exchange_step
    c3 = compact_safe_c3.exchange
    row = {}

    def supply(template, x):
        row["input"] = x
        return c3(template, x)

    def hook(*args):
        out = original(*args)
        row.update(aero=out[0], gas=out[1], energy=out[2])
        return out

    with patch.object(compact_safe_c3, "exchange", supply), patch.object(scan.model, "exchange_step", hook):
        main = plain(site, e)
    return main, row


def leaf(template, x):
    """Expose native DIFFUCO internals on active, non-calm observations."""
    native = df.diffuco_pft14_c3_chain_with_inter_explicit
    out = {}

    def tap(**kw):
        y = native(**kw)
        t = y.trans_co2
        c = t.canopy
        p = t.vpd_boundary
        raw = template.parameters["a1"] - template.parameters["b1"] * p.vpd[0]
        out.update(
            vpd=p.vpd[0],
            fvpd=p.fvpd[0, 0],
            raw=raw,
            upper=raw >= 1 - df.MIN_SECHIBA,
            lower=raw <= df.MIN_SECHIBA,
            min_sechiba=df.MIN_SECHIBA,
            ilai=c.ilai[0],
            layers=c.calculate[0],
            fallback=c.fallback[0],
            limit=c.info_limitphoto[0],
            gs=c.gs[0],
            ci=c.leaf_ci[0],
            rstruct_floor=t.output.rstruct[0, 0] == df.MIN_SECHIBA,
        )
        return y

    with patch.object(df, "diffuco_pft14_c3_chain_with_inter_explicit", tap):
        output = exchange.exchange(template, x)
    return dict(**out, gas=output)


def checked(fn, a, b):
    exe, timing = compact_run.compile_checked(fn, a, b)

    def call(inp):
        y, _ = compact_run.execute(exe, a, inp)
        return jax.device_get(y)

    return call, timing


def array_fields(x):
    return {f"v{n}": np.asarray(v) for n, v in enumerate(jax.tree.leaves(x))}


def delta(a, b):
    return control.delta(array_fields(a), array_fields(b))


def item(archive, k, name):
    day, t = divmod(k - 1, 48)
    if name in ("lai", "temp_growth", "veget", "vcmax"):
        return archive[name][day]
    return archive[name][day, t]


def exchange_rows(template, rows):
    first = next(iter(rows.values()))
    verify(all(x.u != 0 or x.v != 0 for x in rows.values()), "calm: outside diagnostic")
    original, t1 = checked(exchange.exchange, template, first)
    captured, t2 = checked(leaf, template, first)
    safe, t3 = checked(compact_safe_c3.exchange, template, first)
    observed = {}
    controls = {}
    for k, x in rows.items():
        z = original(x)
        t = captured(x)
        b = safe(x)
        verify(z.assimilate and b.assimilate, "inactive row")
        controls[k] = {"hook": delta(z, t["gas"]), "safe": delta(z, b)}
        observed[k] = dict(**t, original=z, safe=b)
    return pkg.flatten(stack(list(observed.values()))), dict(timings=[t1, t2, t3], checks=controls)


def make_inputs(inputs, windows):
    rows = {}
    for k, x in inputs.items():
        rows[f"k{k}"] = x
        for key in SWAPS:
            rows[f"k{k}_{key}"] = x._replace(**{key: item(windows, k, key)})
        rows[f"k{k}_combined"] = x._replace(**{key: item(windows, k, key) for key in SWAPS})
    return rows


def read_control(kit):
    m = panel.payload(kit)
    data = kit / "data"
    case = portable.Packet(data, m, portable.CONTROL)
    old = match.archived(data, case)
    windows = base.read(data / "windows/labels", old["runs"]["labels"], "labels-1962")
    return case, windows


def anchors(site, case, home, r, report):
    days, _ = case.met()
    linux = base.read(home / "labels", r["runs"]["labels"], "labels-1962")
    x = case.start["params"]
    exe = None
    entries = {}
    for start, name in ((1, "day1"), (365, "1961")):
        y = base.restore(base.read(home / "plain", r["runs"]["plain"], name), start * 48)
        args = (site, y, x, stream.cut(days, start, start + WINDOW))
        if exe is None:
            exe, report["build"] = compact_run.compile_checked(save_entries, *args)
        (_, (daily, _, edge, detail, _)), elapsed = compact_run.execute(exe, *args)
        labels = {**pkg.flatten(jax.device_get(daily)), **base.split(jax.device_get(edge))}
        ref = {key: v[start : start + WINDOW] for key, v in linux.items()}
        verify(len(labels) == 54, "label schema")
        check = control.delta(ref, labels)
        report[name] = dict(
            start=start * 48,
            end=(start + WINDOW) * 48,
            source=r["runs"]["plain"]["files"][name],
            recorded=check,
            elapsed=elapsed,
        )
        print("window", name, elapsed, check["bits_different"], check["max_abs"], flush=True)
        source = jax.device_get(detail["inlet"])
        for k in CLOCKS:
            i, j = divmod(k - 1, 48)
            if start <= i < start + WINDOW:
                entries[k] = jax.tree.map(lambda v: v[i - start, j], source)
    verify(tuple(entries) == CLOCKS, "missed clock")
    return entries, linux


def stack(rows):
    return jax.tree.map(lambda *xs: np.stack(xs, axis=0), *rows)


def row_at(x, index):
    return jax.tree.map(lambda v: v[index], x)


def summary(e, result):
    ((new, _), (_, ledger, _, _, d)), row = result
    return dict(
        **{name: d[name] for name in STEPS},
        soilcap=d["soilcap"],
        soilflx=d["soilflx"],
        thermal_in=e["fast"].thermal.stempdiag[0],
        cap_in=e["fast"].thermal.soilcap[0],
        flux_in=e["fast"].thermal.soilflx[0],
        rstruct_in=e["fast"].rstruct,
        qsurf_in=e["fast"].qsurf,
        humrel_in=e["fast"].humrel,
        t_in=e["fast"].ground_temperature,
        limit_in=e["fast"].soil.limit,
        store_in=e["fast"].soil.store,
        limit=new.soil.limit,
        store=new.soil.store,
        humrel=new.humrel,
        qsurf=new.qsurf,
        ledger=ledger,
        **row,
    )


def next_inlet(entry, result):
    new, water = result[0][0]
    return dict(entry, fast=new, liq=water)


def isolate(before, after):
    """Each perturbation originates at the same 1032 qsurf substitution. No clipping or reintegration of a teacher."""
    a, b = before["fast"], after["fast"]
    for name in ("rstruct", "qsurf", "humrel", "ground_temperature", "soil", "thermal", "surface"):
        yield name, dict(before, fast=a._replace(**{name: getattr(b, name)}))
    for name in ("store", "limit"):
        soil = a.soil._replace(**{name: getattr(b.soil, name)})
        yield name, dict(before, fast=a._replace(soil=soil))
    for name in ("soilflx", "soilcap"):
        thermal = a.thermal._replace(**{name: getattr(b.thermal, name)})
        yield name, dict(before, fast=a._replace(thermal=thermal))


def trace(site, entries, linux, windows, report):
    run, report["measured"] = checked(measured, site, entries[1032])
    zero, report["original"] = checked(plain, site, entries[1032])
    rows = {}
    check = {}
    inputs = {}
    for k, e in entries.items():
        a = run(e)
        check[str(k)] = dict(instrumentation=delta(zero(e), a[0]), repeat=delta(a, run(e)))
        rec = summary(e, a)
        check[str(k)]["archive"] = control.delta(
            {name: np.asarray(item(linux, k, name)) for name in STEPS}, {name: np.asarray(rec[name]) for name in STEPS}
        )
        rows[f"k{k}"] = rec
        inputs[k] = a[1]["input"]
        for name in ("qsurf", "humrel"):
            z = dict(e, fast=e["fast"]._replace(**{name: item(windows, k, name)}))
            alternate = run(z)
            rows[f"k{k}_{name}"] = summary(z, alternate)
            if k == 1032 and name == "qsurf":
                same = next_inlet(entries[k + 1], a)
                changed = next_inlet(entries[k + 1], alternate)
                for label, inlet in (("step", same), ("swap", changed), *isolate(same, changed)):
                    rows["through_" + label] = summary(inlet, run(inlet))
                check[str(k)]["next_entry"] = delta(entries[k + 1], same)
                for clock in (1033, 1034, 1035):
                    left, right = run(same), run(changed)
                    rows[f"step_{clock}"] = summary(same, left)
                    rows[f"swap_{clock}"] = summary(changed, right)
                    if clock < 1035:
                        same = next_inlet(entries[clock + 1], left)
                        changed = next_inlet(entries[clock + 1], right)
    report.update(rows=list(rows), checks=check)
    print(
        "step controls",
        max(c["instrumentation"]["bits_different"] for c in check.values()),
        max(c["archive"]["max_abs"] for c in check.values()),
        flush=True,
    )
    return pkg.flatten(stack(list(rows.values()))), inputs


def save(home, name, z):
    f = home / (name + ".npz")
    digest = pkg.save_npz(f, z)
    verify(not control.delta(z, pkg.read_npz(f, digest))["bits_different"], "changed saved observations")
    return digest


def replay(home, kit, prior, report):
    case, windows = read_control(kit)
    site = case.start["site"]
    base_dir, r = panel.legacy(prior, "sites/" + portable.CONTROL, "52fb5b1bc53c4558b7f248219c0f8060", panel.CONTROL)
    report.update(integrated_days=2 * WINDOW, anchors={}, trace={}, clocks=list(CLOCKS), control=panel.CONTROL)
    entries, linux = anchors(site, case, base_dir, r, report["anchors"])
    # Full selected inlet arrays are retained for a reproducible common-state replay.
    report["entry_pin"] = save(home, "entries", pkg.flatten(stack(list(entries.values()))))
    detail, inputs = trace(site, entries, linux, windows, report["trace"])
    report["detail_pin"] = save(home, "steps", detail)
    input_fields = pkg.flatten(stack(list(inputs.values())))
    report["input_pin"] = save(home, "inputs", input_fields)
    variants = make_inputs(inputs, windows)
    z, report["exchange"] = exchange_rows(site.exchange, variants)
    report["variants"] = list(variants)
    report["leaf_pin"] = save(home, "leaf", z)
    verify(panel.payload(kit)["code"] == panel.ORIGIN, "kit changed")


def only_exchange(kit, remote_home, report_pin, folder):
    """Small CPU-only replay of the same ExchangeInputs. No scan, integration, training, or reference regeneration."""
    r = json.loads(portable.decode(remote_home / "run.json", report_pin))
    verify(
        r["control"] == panel.CONTROL
        and r["clocks"] == list(CLOCKS)
        and r["plan"] == panel.PLAN
        and r["code"] == PANEL
        and r["script"] == sha(Path(__file__).read_bytes()),
        "wrong trace",
    )
    case, windows = read_control(kit)
    fields = pkg.read_npz(remote_home / "inputs.npz", r["input_pin"])
    packed = exchange.ExchangeInputs(**fields)
    inputs = {k: row_at(packed, i) for i, k in enumerate(CLOCKS)}
    variants = make_inputs(inputs, windows)
    verify(list(variants) == r["variants"], "different cases")
    old = pkg.read_npz(remote_home / "leaf.npz", r["leaf_pin"])
    z, info = exchange_rows(case.start["site"].exchange, variants)
    info.update(
        source=report_pin,
        script=r["script"],
        measured=control.delta(old, z),
        jax=jax.__version__,
        numpy=np.__version__,
        backend=jax.default_backend(),
        precision64=bool(jax.config.jax_enable_x64),
        system=platform.system(),
        python=sys.version,
        release=False,
        integrated_steps=0,
    )
    folder.mkdir()
    info["leaf_pin"] = save(folder, "leaf", z)
    print("component", resume.write(folder / "run.json", info), info["measured"]["max_abs"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("script")
    p.add_argument("--local", nargs=3, metavar=("KIT", "TRACE", "PIN"))
    args = p.parse_args()
    verify(
        sha(Path(__file__).read_bytes()) == args.script
        and jax.config.jax_enable_x64
        and os.environ["JAX_PLATFORMS"] == "cpu"
        and not os.getenv("SLURM_JOB_ID"),
        "code or mode",
    )
    if args.local:
        verify(
            platform.system() == "Windows"
            and portable.experiment.git("rev-parse", "HEAD:jax_orchidee") == portable.source.PHYSICS
            and portable.experiment.git("rev-parse", "HEAD:" + portable.registry.BASE) == portable.MOTHER,
            "component checkout",
        )
        kit, trace, pin = args.local
        only_exchange(Path(kit), Path(trace), pin, args.output)
        return
    rt = quota.RT
    out = rt / "outputs/research" / ("compact-feedback-" + args.script[:12])
    wp = rt / "worktrees" / ("compact-panel-" + PANEL[:12])
    kit = rt / "transfer" / panel.OLD / "payload"
    prior = rt / "outputs/research" / panel.OLD
    verify(
        platform.node().split(".")[0] in ("ibtest01", "ibtest02", "ibtest03", "ibtest04")
        and len(os.sched_getaffinity(0)) == 1
        and Path.cwd() == wp == portable.REPO
        and portable.experiment.git("rev-parse", "HEAD") == PANEL
        and not portable.experiment.git("status", "--porcelain", "--untracked-files=all")
        and args.output.parent == out
        and args.output.resolve() == args.output
        and Path(__file__).resolve() == rt / "transfer" / out.name / "feedback.py"
        and args.output.name.startswith("feedback-")
        and not (prior / "sites" / portable.CONTROL / "restart.json").exists(),
        "free 141 test only",
    )
    stamp = quota.capture(out, 900)
    args.output.mkdir()
    info = dict(
        code=PANEL,
        host=platform.node(),
        env=remote.environment(),
        script=args.script,
        plan=panel.PLAN,
        quota=stamp,
        release=False,
        training_ready=False,
        production=False,
    )
    replay(args.output, kit, prior, info)
    print("study", resume.write(args.output / "run.json", info), "release=False")


if __name__ == "__main__":
    main()

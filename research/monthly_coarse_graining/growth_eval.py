"""Evaluate only the locked D3 and D4 endpoints. The runner never receives targets."""

from time import perf_counter, process_time

import numpy as np

from . import growth_dev as dev
from . import growth_fit as cont
from . import growth_plan as plan
from . import growth_run as run
from . import large_checkpoint as ck
from . import large_eval as ev
from . import large_eval_core as core
from . import large_eval_report as audit
from . import large_training_report as train
from . import teacher50_store as store
from .delivery_capture import verify

OLD = ("m48", "m96", "lstm")
NEW = ("m96-18", "lstm-18")
LABELS = (*OLD, *NEW)
SOURCES = tuple(dict.fromkeys((
    *ev.SOURCES, *cont.SOURCES, "growth_dev", "large_cost_report", "large_eval_report", "growth_eval",
)))


def check_extension(history, roster):
    steps = plan.extension(roster)
    verify(len(history) == len(steps) == cont.OFFSET and plan.plan.fingerprint(steps) == cont.SUFFIX, "schedule")
    for i, (row, key) in enumerate(zip(history, steps, strict=True), 1):
        days = 365 * (roster[key[1]]["last"] - 1960)
        verify(row["step"] == i and tuple(row["key"]) == key and row["days"] == days, "changed training item")
        for t in (row, row["read"], row["compute"]):
            train.checks._timing(t)
        verify(row["wall_s"] >= row["read"]["wall_s"] + row["compute"]["wall_s"], "timing")
        terms, summary = row["terms"], row["summary"]
        stats = [row["grad_norm"], row["update_norm"], row["loss"]]
        verify(
            len(terms) == 15 and len(summary) == 9 and np.isfinite(terms + summary + stats).all()
            and min(stats) >= 0 and 0 <= summary[7] < 1e-8 and 0 <= summary[8] <= days,
            "update loss, gradient or carbon checks",
        )
        train.checks._same(row["loss"], np.mean(terms[:5]) + np.mean(terms[5:]), "joint loss")


def end_weights(root, label, digest):
    """Read the terminal update, including a check of both endpoints' Adam states."""
    model = label.removesuffix("-18")
    verify(label in NEW and digest and len(digest) == 64, "D4 endpoint not pinned")
    path, r, pin = run.sealed(root, model, "fit", cont.SOURCES, digest)
    ds, _, norm, _, init, _, prior, old = cont.start(root, model, r["runtime"])
    verify(
        r["previous"] == dict(terminal=prior, adam=old["last"]["adam"], checkpoint=old["last"]["digest"])
        and r["global_step"] == 1404 and r["completed"] == cont.OFFSET
        and r["schedule"]["schedule"] == cont.SUFFIX and r["trained_years"] == 23526
        and all(r[k] == old[k] for k in ("release", "prepare", "admission", "parameters", "rate", "norm")),
        "continuation identity",
    )
    history = ck.history(path, cont.OFFSET, r["last"]["history"])
    check_extension(history, ds.roster)
    train.check_files(path, r, history)
    seed_path = path
    if "resumed" in r:
        seed_path = path.parent / r["resumed"]["source"]
        verify(seed_path.resolve().parent == path.parent.resolve(), "resume origin")
    seed, _ = store.sealed(seed_path / ck.name(0))
    verify(all(seed[k] == old["last"][k] for k in ("network", "adam")), "initial checkpoint differs from D3")
    p, end = ck.load(path, r["last"]["digest"], ck.fingerprint(r["binding"]), cont.OFFSET, model, norm)
    verify(all(r["last"][k] == v for k, v in end.items()), "terminal checkpoint")
    moments = cont.shared_fit.load_tree(path / ck.name(cont.OFFSET) / "adam.npz", end["adam"], init(p))
    cont.adam_step(moments, 1404)
    fit = dict(
        model=model, cohort="P3", report=pin, step=1404, weights=end["network"], adam=end["adam"],
        release=r["release"], prepare=r["prepare"], schedule=cont.SUFFIX,
    )
    return p, norm, ds.roster, fit


def frozen(root, label, digest, row):
    manifest = plan.manifest()
    if label in NEW:
        p, norm, roster, fit = end_weights(root, label, digest)
        row.update(evaluation=ev.contract(), fit=fit, trained=tuple(roster), roster=roster)
    else:
        verify(label in OLD and digest is None, "D3 endpoint")
        old = manifest["models"]["P3-" + label]["training"]["joint"]
        p, norm, roster = ev.setup(root, "P3", label, old["report"], manifest["release"], row)
        verify(row["fit"] == old["final"], "D3 weights")
    verify(
        len(roster) == 78 and tuple(roster) == tuple(row["trained"])
        and set(roster).isdisjoint(dev.ORDER) and row["fit"]["release"] == dev.P3 == manifest["release"],
        "development inputs in fitting roster",
    )
    return core.Runner(p, norm), roster


def dev_roster(root):
    dev.source_scope(root)
    result = {s: dev.status(root / dev.OUT, s) for s in dev.ORDER}
    verify(len(result) == 8 and all(x["status"] in ("ok", "failed") for x in result.values()), "pending reference")
    return result


def cross_site(root, folder, site, spec, runner, row):
    tick = perf_counter(), process_time()
    verify(spec["status"] == "ok" and spec == dev.status(root / dev.OUT, site), "development reference")
    case, z = dev.load(root / dev.OUT, site)
    verify(core._admit(case) == ev.ref.DAYS and not np.any(case.column.plant.carbon), "cold origin")
    audit.observations(z["obs"])
    folder.mkdir()
    row.update(
        site=site, reference=spec, params=case.params.tolist(), ARJV=float(case.site.arjv), modes={},
        physical=store.saved(folder / "physical.npz", dict(obs=z["obs"], annual=core.annual(z["obs"]))),
        reading=store.elapsed(tick),
    )
    del z
    for mode in ev.score.MODES:
        m = row["modes"][mode] = dict(calls={}, checksum=None)
        obs, boundary = ev.forecast(runner, case, mode, "full", m["calls"])
        del boundary
        if obs is not None:
            audit.observations(obs, m["calls"]["full"])
            m["checksum"] = store.saved(folder / (mode + ".npz"), dict(obs=obs, annual=core.annual(obs)))
    row.update(store.elapsed(tick))
    return store.seal(folder, row)


def read_cross(folder, site, spec, pin):
    row, _ = store.sealed(folder, pin)
    verify(
        row["site"] == site and row["reference"] == spec and spec["status"] == "ok"
        and tuple(row["modes"]) == ev.score.MODES, "cross-site evaluation",
    )

    def checked(name, digest, call=None):
        a = ev.ref.pkg.read_npz(folder / (name + ".npz"), digest)
        verify(set(a) == {"obs", "annual"}, "unexpected arrays")
        audit.observations(a["obs"], call)
        np.testing.assert_array_equal(core.annual(a["obs"]), a["annual"])
        return a

    ref = checked("physical", row["physical"])
    passed, series = {}, {}
    for mode, item in row["modes"].items():
        verify(tuple(item["calls"]) == ("full",), "only nominal development trajectories are allowed")
        call = item["calls"]["full"]
        valid = audit.validate_call(call, "full", mode, row["params"])
        verify(valid == bool(item["checksum"]), "failed forecast entered scores")
        if valid:
            passed[mode] = checked(mode, item["checksum"], call)
        series[mode] = (passed[mode]["annual"] if valid else None, None)
    gap = float(np.max(abs(passed["strict"]["obs"] - passed["signed"]["obs"]))) if len(passed) == 2 else None
    return dict(
        params=row["params"], arjv=row["ARJV"], physical=row["physical"], target=ref["annual"],
        modes=row["modes"], series=series, entrance_max_abs=gap,
    )


def work(args, row):
    cross = args.stage == "cross"
    verify(cross or args.model in NEW, "reuse published D3 training-site evaluations")
    runner, training = frozen(args.root, args.model, args.fit, row)
    if cross:
        roster = dev_roster(args.root)
        row.update(
            references=roster, physical_contract=dev.contract(), physical_source=dev.source_stamp(),
            response_sites=(),
        )
    else:
        roster = training
        row.update(response_sites=ev.ref.SITES)
    row["sites"] = {}
    for i, (site, spec) in enumerate(roster.items(), 1):
        if cross and spec["status"] == "failed":
            print(args.model, i, site, "physical failure", spec["reason"], flush=True)
            row["sites"][site] = None
            continue
        row["active"] = sub = dict(site=site)
        evaluate = cross_site if cross else ev.site_result
        row["sites"][site] = evaluate(args.root, args.output / site, site, spec, runner, sub)
        del row["active"]
        print(
            args.model, args.stage, i, site,
            *[sub["modes"][k]["calls"]["full"]["status"] for k in ev.score.MODES], round(sub["wall_s"], 2),
            flush=True,
        )
    verify(row["evaluation"] == ev.contract(), "changed evaluation protocol")
    verify(training == ev.data.Dataset(args.root, "P3", dev.P3).roster, "changed roster")
    if cross:
        verify(roster == dev_roster(args.root) and row["physical_source"] == dev.source_stamp(), "changed references")


if __name__ == "__main__":
    parser = run.options(__doc__, LABELS)
    parser.add_argument("--stage", choices=("cross", "train-eval"), required=True)
    parser.add_argument("--fit", help="D4 fit report SHA-256, required only for the two extended fits")
    args = parser.parse_args()
    run.job(args, args.stage, SOURCES, work)

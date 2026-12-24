"""Export a pinned P3 joint-training schedule, with reusable site inputs and Adam checkpoints."""

import argparse
import shutil
from collections import defaultdict
from pathlib import Path
from time import perf_counter, process_time
from zipfile import ZIP_DEFLATED, ZipFile

from .delivery_capture import verify
from .growth_port_format import FORMAT, configure, digest, manifest, peak_mib, publish, write_json


def export_site(folder, ds, site, arms):
    import jax
    import numpy as np

    from . import compact_package as pkg
    from . import large_data

    spec = ds.roster[site]
    forcing_name = f"{site}-forcing.npz"
    targets_name = f"{site}-targets.npz"
    forcing = None
    n = 365 * (spec["last"] - 1960)
    groups = defaultdict(list)
    for arm in arms:
        groups[large_data.group_of(arm)].append(arm)
    targets_path = folder / targets_name
    with ZipFile(targets_path, "x", compression=ZIP_DEFLATED, compresslevel=1) as output:
        for group, group_arms in groups.items():
            window = ds.window(site, group)
            for arm in group_arms:
                item = large_data.example(window, arm)
                verify(len(item.obs) == n, "example outside permitted years")
                a, b, p, seed, days, target = item.item("joint")
                verify(int(b.clock) == 0 and int(days.end_clock[-1]) == 48 * n, "same cold clock")
                shared = dict(site=a, column=b, seed=seed, days=days)
                if forcing is None:
                    forcing = pkg.save_npz(folder / forcing_name, pkg.flatten(shared))
                    reference = shared
                else:
                    jax.tree.map(np.testing.assert_array_equal, reference, shared)
                labels = pkg.flatten(dict(params=p, target=target))
                for key, value in labels.items():
                    with output.open(arm + "." + key + ".npy", "w", force_zip64=True) as member:
                        np.lib.format.write_array(member, value, allow_pickle=False)
                del item, target, labels
            del window
    return dict(
        last=spec["last"],
        arms=list(arms),
        inputs=spec["inputs"],
        groups={group: spec["groups"][group] for group in groups},
        forcing_file=forcing_name,
        forcing=forcing,
        target_file=targets_name,
        targets=digest(targets_path),
    )


def export_teacher(folder, ds, prepare, schedule, steps):
    existing = (folder / "manifest.json").exists()
    if existing:
        old, pin = manifest(folder, "teacher")
        verify(
            (old["release"], old["prepare"], old["schedule"]) == (ds.digest, prepare, schedule)
            and old["steps"][: len(steps)] == [list(x) for x in steps],
            "existing teacher does not cover requested locked schedule",
        )
        return old, pin
    folder.mkdir(parents=True, exist_ok=False)
    arms = defaultdict(dict)
    for _, site, arm in steps:
        arms[site][arm] = None
    result = {}
    for site, choices in arms.items():
        t = perf_counter()
        result[site] = export_site(folder, ds, site, choices)
        nbytes = sum((folder / result[site][key]).stat().st_size for key in ("forcing_file", "target_file"))
        print("teacher", site, len(choices), nbytes, round(perf_counter() - t, 3), flush=True)
    record = dict(
        cohort=ds.cohort,
        release=ds.digest,
        prepare=prepare,
        schedule=schedule,
        steps=[list(x) for x in steps],
        sites=result,
    )
    return record, publish(folder, "teacher", record)


def export_model(root, folder, model, report_pin, release, prepare, norm):
    from . import large_checkpoint as ck
    from . import large_data
    from . import large_fit as fit
    from . import large_schedule as plan

    source, run, actual_pin = fit.stage_record(root, "P3", model, "joint", report_pin)
    checkpoint = run["last"]
    step = checkpoint["step"]
    verify(
        run["release"] == release
        and run["prepare"] == prepare
        and run["norm"] == large_data.encode(norm)
        and run["schedule"]["schedule"] == run["binding"]["schedule"]["schedule"]
        and run["rate"] == fit.large_check.RATE["joint"]
        and step == 78 * plan.PASSES["joint"],
        "joint checkpoint does not match P3 training",
    )
    p, stamp = ck.load(source, checkpoint["digest"], checkpoint["signature"], step, model, norm)
    init, _ = fit.shared_fit.optimizer(run["rate"])
    original = source / ck.name(step)
    moments = fit.shared_fit.load_tree(original / "adam.npz", stamp["adam"], init(p))
    verify(int(moments[1][0].count) == step, "Adam count does not match the checkpoint")
    if (folder / "manifest.json").exists():
        old, pin = manifest(folder, "model")
        verify(old["report"] == actual_pin and old["checkpoint"] == checkpoint, "different initial checkpoint")
        return pin
    folder.mkdir(parents=True, exist_ok=False)
    for label in ("network", "adam"):
        target = folder / (label + ".npz")
        shutil.copyfile(original / target.name, target)
        verify(digest(target) == stamp[label], f"copied {label} changed")
    return publish(
        folder,
        "model",
        dict(
            model=model,
            release=release,
            prepare=prepare,
            report=actual_pin,
            checkpoint=checkpoint,
            rate=run["rate"],
            norm=run["norm"],
            source=run["source"],
            physics=run["physics"],
            package=run["runtime"]["source_sha256"],
            parameters=run["parameters"],
            seed=plan.SEED,
        ),
    )


def run(args):
    proc = configure("cpu", args.cpu, 1)
    from . import growth_plan, large_run, large_schedule

    t, c = perf_counter(), process_time()
    frozen = growth_plan.manifest()
    base = frozen["models"]["P3-" + args.model]["training"]
    dataset, norm, prepared = large_run.prepared(args.root, "P3", frozen["release"], base["prepare"])
    extension = growth_plan.extension(dataset.roster)
    limit = len(extension) if args.all else args.updates
    verify(0 < limit <= len(extension), "requested step count")
    verify(args.all or limit <= 4, "choose --all for anything larger than a small offline test")
    verify(not args.all or not args.capture_gradients, "gradient retention is for the small parity test")
    steps = extension[:limit]
    schedule = large_schedule.fingerprint(extension)
    args.job.parent.mkdir(parents=True, exist_ok=True)
    verify(not args.job.exists(), "job specification already exists")
    model = export_model(args.root, args.model_output, args.model, base["joint"]["report"], dataset.digest, prepared, norm)
    _, bundle = export_teacher(args.bundle_output, dataset, prepared, schedule, steps)
    write_json(
        args.job,
        dict(format=FORMAT, bundle=bundle, model=model, steps=steps, capture_gradients=args.capture_gradients),
    )
    print(
        "exported", args.job, len(steps), bundle, model,
        dict(wall_s=perf_counter() - t, cpu_s=process_time() - c, peak_mib=peak_mib(proc)),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bundle-output", "model-output", "job"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--model", required=True, choices=("m48", "m96", "wide", "lstm"))
    parser.add_argument("--all", action="store_true", help="export all 702 continuation examples, reusing shared station drivers")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--capture-gradients", action="store_true")
    run(parser.parse_args())

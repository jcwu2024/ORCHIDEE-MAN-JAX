"""Verify that rooted rematerialization and gradient truncation change only the intended derivatives."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package, long_labels, rooted_fit, rooted_span, shared_fit
from .compact_run import compile_checked, execute
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts


def compare(a, b, *, same):
    for key in ("loss", "parts", "stats"):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-11, atol=1e-10)
    x, y = a["gradient"], b["gradient"]
    if same:
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-10)
    else:
        verify(not np.array_equal(x, y), "no derivative change after four blocks")
    return dict(
        count=len(x),
        max_abs=float(np.max(np.abs(x - y))),
        relative=float(np.linalg.norm(x - y) / np.linalg.norm(x)),
        cosine=float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))),
        loss_delta=float(a["loss"] - b["loss"]),
        max_stats_delta=float(np.max(abs(a["stats"] - b["stats"]))),
        max_parts_delta=float(np.max(abs(a["parts"] - b["parts"]))),
    )


def run(args):
    proc, r, original, begin = shared_fit.setup(args)
    import jax

    verify(
        args.mode == "span24" and args.emphasis == 1.0 and args.years == 6 and args.prefix is None,
        "two complete windows",
    )
    p, norm, receipt = rooted_span.start(args.fit, original.roster, r["network"])
    data = rooted_span.Dataset(args, original)
    site = long_labels.SITES[0]
    sources = rooted_span.SOURCES + ("rooted_span_check",)
    r.update(start=receipt, training=data.admission, source=scripts(sources), site=site, arm="base", runs={})
    args.output.mkdir(exist_ok=False, parents=True)
    values = {}
    for label in ("direct6", "span6", "span24", "cut24"):
        short = label.endswith("6")
        sample = original.coupled(site, "base") if short else data.get(site, "base")
        operands = jax.block_until_ready(jax.device_put((p, norm, *sample)))
        fn = (
            partial(rooted_fit.coupled, emphasis=1.0)
            if label == "direct6"
            else partial(rooted_span.objective, emphasis=1.0, cut=label == "cut24")
        )
        exe, build = compile_checked(jax.value_and_grad(fn, has_aux=True), *operands)
        ((loss, (parts, stats)), g), timing = execute(exe, *operands)
        flat = np.concatenate([np.asarray(v).ravel() for v in jax.tree.leaves(g)])
        current = dict(loss=np.asarray(loss), parts=np.asarray(parts), stats=np.asarray(stats), gradient=flat)
        verify(
            all(np.isfinite(a).all() for a in current.values()) and np.linalg.norm(flat) > 0, "valid network gradient"
        )
        digest = compact_package.save_npz(args.output / (label + ".npz"), current)
        values[label] = compact_package.read_npz(args.output / (label + ".npz"), digest)
        row = dict(
            days=len(sample[3].end_clock),
            loss=float(loss),
            gradient_norm=float(np.linalg.norm(flat)),
            build=build,
            timing=timing,
            sha=digest,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        )
        r["runs"][label] = row
        print(label, float(loss), row["gradient_norm"], timing, row["peak_mib"], flush=True)
        del exe, g, operands, sample
    r["control"] = compare(values["direct6"], values["span6"], same=True)
    r["truncation"] = compare(values["span24"], values["cut24"], same=False)
    verify(data.recheck() == original.roster and scripts(sources) == r["source"], "changed provenance")
    r.update(
        complete=True,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        cpu_s=process_time() - begin[1],
        wall_s=perf_counter() - begin[0],
    )
    write(args.output / "run.json", r)
    print(r["control"], r["truncation"], flush=True)


if __name__ == "__main__":
    parser = shared_fit.inputs(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(mode="span24")
    for key in ("physical", "labels"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())

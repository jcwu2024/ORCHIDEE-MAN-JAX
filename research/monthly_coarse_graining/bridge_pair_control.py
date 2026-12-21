"""B10 real 6/24-year controls against original serial objectives and NumPy periods."""

import numpy as np

from . import bridge_pair_fit as fit
from . import training_probe
from .compact_run import compile_checked, execute, measured
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import scripts

obj = fit.obj
ATOL = 1e-8


def gap(x, y):
    import jax

    a, t = jax.tree.flatten(x)
    b, u = jax.tree.flatten(y)
    verify(t == u and a, "comparison schema")
    worst = 0.0
    for i, j in zip(a, b, strict=True):
        i, j = np.asarray(i), np.asarray(j)
        verify(i.shape == j.shape and i.dtype == j.dtype, "comparison array")
        if i.dtype.kind in "biu":
            np.testing.assert_array_equal(i, j)
        else:
            d = float(np.max(np.abs(i - j), initial=0))
            verify(d <= ATOL, "continuous mismatch: " + str(d))
            worst = max(worst, d)
    return worst


def numpy_terms(obs, labels):
    """Independent values plus analytic d(sum 5 D)/d(base daily observations)."""
    scores = obj.score.score(dict(zip(obj.ARMS, labels, strict=True)), dict(zip(obj.ARMS, obs, strict=True)))
    scales = np.array(list(scores["scale"].values()))
    raw = np.array([list(row.values()) for row in scores["trajectory"].values()])
    effect = np.array([list(row.values()) for row in scores["response"].values()])
    errors = np.vstack((raw[0], effect))
    terms = (np.sqrt(np.square(errors) + obj.SMOOTH**2) - obj.SMOOTH).mean(axis=1)
    adj = np.zeros_like(obs[0])
    for i in range(1, obj.N):
        diff = obj.score.periods((obs[i] - labels[i]) - (obs[0] - labels[0]))
        for j, values in enumerate(diff):
            divisor = (
                len(scales) * len(values) * scales[j] ** 2 * np.sqrt(np.mean((values / scales[j]) ** 2) + obj.SMOOTH**2)
            )
            cot = -(obj.N / (obj.N - 1)) * values / divisor
            if j in obj.score.STOCK:
                adj[364::365, j] += cot
            else:
                lengths = np.tile(obj.LENGTHS, len(obs[0]) // 365)
                adj[:, j] += np.repeat(cot / lengths, lengths)
    return dict(term=terms, scales=scales, A=scores["A"], B=raw[0].mean(), D=scores["D"], adj=adj)


def compare(src, p, norm, state, update, n, s):
    import jax

    forward = src.kernels[n][0]
    old = training_probe.kernel(gradient=True, legacy=False, block=0, vector=False)
    exemplar = src.get(s, "base")
    serial, build = compile_checked(old, p, norm, *exemplar)
    del exemplar

    def run(mode):
        return src.station(p, norm, s, mode)

    (row, g, extra), warm = measured(run, "grouped")
    verify(row["cotangent_norm"] == 0, "unintended reference derivative")
    diff = []
    old_grads = []
    for i, arm in enumerate(obj.ARMS):
        item = src.get(s, arm)
        ((loss, (parts, stats)), grad), c = execute(serial, p, norm, *item)
        (obs, _), f = execute(forward, p, norm, *item[:-1])
        old_grads.append(grad)
        r = row["examples"][i]
        np.testing.assert_array_equal(np.asarray(stats)[[4, 5, 6, 8]], np.asarray(r["stats"])[[4, 5, 6, 8]])
        np.testing.assert_array_equal(np.sign(obs[:, 0]), np.sign(extra["obs"][i][:, 0]))
        diff.append(
            dict(
                arm=arm,
                daily=gap(obs, extra["obs"][i]),
                loss=gap(loss, r["loss"]),
                parts=gap(parts, np.asarray(r["parts"])),
                stats=gap(stats, np.asarray(r["stats"])),
                gradient=gap(grad, extra["grads"][i]),
                cpu_s=c["cpu_s"] + f["cpu_s"],
            )
        )
        del item
    ref = jax.tree.map(lambda *v: sum(v) / len(v), *old_grads)
    gradient = gap(g, ref)
    new, new_state, gn, dn = jax.block_until_ready(update(p, state, g))
    old_step = jax.block_until_ready(update(p, state, ref))
    adam = gap((new, new_state, gn, dn), old_step)
    (joint, g_joint, both), paired = measured(run, "joint")
    reference = numpy_terms(both["obs"], both["labels"])
    errors = {k: gap(joint[k], reference[k]) for k in ("A", "B", "D")}
    errors.update(
        scales=gap(np.asarray(joint["scales"]), reference["scales"]),
        smooth=gap(np.array([r["term"] for r in joint["examples"]]), reference["term"]),
        adjoint=gap(both["adj"], reference["adj"]),
        same_forecast=gap(both["obs"], extra["obs"]),
    )
    goal = reference["term"][0] + reference["term"][1:].mean() + row["loss"]
    errors["loss"] = gap(joint["loss"], goal)
    verify(joint["cotangent_norm"] > 0 and np.isfinite(joint["cotangent_norm"]), "missing base cotangent")
    _, _, jn, _ = jax.block_until_ready(update(p, state, g_joint))
    fit.finite((jn, g_joint))
    return dict(
        site=s,
        years=int(n),
        build=build,
        grouped=warm,
        joint=paired,
        arms=diff,
        gradient=gradient,
        adam=adam,
        paired_errors=errors,
        original_norm=float(gn),
        joint_norm=float(jn),
        cotangent_norm=joint["cotangent_norm"],
        base_repeat=joint["base_repeat"],
        **src.info(),
    )


def checked(folder, seed, start, sites, sources, runtime):
    raw = fit.replay.read(folder / "run.json")
    stamp = fit.replay.file_sha(folder / "run.json")
    verify(
        fit.replay.read(folder / "complete.json") == dict(run=stamp)
        and not (folder / "failure.json").exists()
        and raw["seed"] == seed
        and raw["starting"] == start
        and raw["source"] == sources
        and raw["runtime"] == runtime
        and raw["physics"] == fit.replay.PHYSICS
        and raw["protocol"] == obj.PLAN_SHA
        and set(raw["checks"]) == set(sites) == {"6", "24"}
        and set(raw["builds"]) == set(sites),
        "unmatched B10 controls",
    )
    for n, r in raw["checks"].items():
        verify(
            r["site"] == sites[n]
            and r["years"] == int(n)
            and [t["arm"] for t in r["arms"]] == list(obj.ARMS)
            and r["cotangent_norm"] > 0
            and set(r["paired_errors"]) == {"A", "B", "D", "scales", "smooth", "adjoint", "same_forecast", "loss"},
            "missing B10 comparisons",
        )
        diffs = [r["adam"], r["gradient"], r["base_repeat"], *r["paired_errors"].values()]
        diffs.extend(t[k] for t in r["arms"] for k in ("daily", "stats", "parts", "loss", "gradient"))
        verify(all(0 <= v <= ATOL for v in diffs), "B10 tolerance")
    return stamp


def run(args):
    src = fit.Source(args)
    args.output.mkdir(parents=True, exist_ok=False)
    sites = fit.representatives(src.tasks, src.years)
    try:
        p, norm, state, update = src.initial()
        src.prepare(p, norm)
        report = dict(src.record, protocol=obj.PLAN_SHA, seed=args.seed, checks={})
        for n, s in sites.items():
            row = compare(src, p, norm, state, update, n, s)
            report["checks"][n] = row
            print(
                "verified",
                s,
                n,
                row["adam"],
                row["gradient"],
                row["paired_errors"],
                row["joint"],
                src.info(),
                flush=True,
            )
            report.update(**src.info())
            write(args.output / "run.json", report)
        digest = fit.replay.file_sha(args.output / "run.json")
        write(args.output / "complete.json", dict(run=digest))
        print(
            "complete",
            checked(args.output, args.seed, report["starting"], sites, scripts(fit.SOURCES), src.runtime),
            flush=True,
        )
    except Exception as exc:
        write(args.output / "failure.json", dict(reason=repr(exc), source=scripts(fit.SOURCES), **src.info()))
        raise


if __name__ == "__main__":
    run(fit.options(control=True))

"""Post-hoc localization of the single failed direction at each of three sites.

This probe never changes the two registered steps, their acceptance status or
a production trajectory. Only derivatives and summaries of local variation
are produced. No step is selected as a replacement acceptance test.
"""

import numpy as np

from . import multisoil_common as common
from . import multisoil_grad as grad
from . import multisoil_grad_static as static
from . import multisoil_input as inputs
from .delivery_capture import verify

SOURCES = (*static.SOURCES, "multisoil_sweep")
SELECTION = {
    "021.0-111.0": ("gradient-static-01", "gradient-static", 0),
    "101.0-091.0": ("gradient-01", "gradient", 1),
    "221.0-089.0": ("gradient-01", "gradient", 1),
}
STEPS = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8)


def difference(jvp, base, minus, plus, h):
    center = (plus - minus) / (2 * h)
    left = (base - minus) / h
    right = (plus - base) / h
    score = abs(jvp - center)
    scaled = score / (1e-6 + 1e-4 * np.maximum(abs(jvp), abs(center)))
    errors = np.flatnonzero(scaled.max(1) > 1)
    peak = int(score[:, 0].argmax())
    jump = int(np.abs(plus[:, 0] - 2 * base[:, 0] + minus[:, 0]).argmax())
    return center, dict(
        first_daily_miss=int(errors[0] + 1) if len(errors) else None,
        daily_misses=len(errors),
        peak_gpp_day=peak + 1,
        gpp_at_peak=dict(
            jvp=float(jvp[peak, 0]),
            fd=float(center[peak, 0]),
            left=float(left[peak, 0]),
            right=float(right[peak, 0]),
            minus=float(minus[peak, 0]),
            base=float(base[peak, 0]),
            plus=float(plus[peak, 0]),
        ),
        second_diff_peak_day=jump + 1,
        second_diff_peak=float(abs(plus[jump, 0] - 2 * base[jump, 0] + minus[jump, 0])),
        max_daily_abs=score.max(0).tolist(),
    )


def work(args, report):
    import jax

    verify(args.site in SELECTION, "fixed failed-site probe")
    stage, kind, i = SELECTION[args.site]
    parent = args.output.parent
    ref, pin = common.verified(parent / stage, args.site, kind)
    verify(not ref["passed"] and ref["prefix_days"] == [7, 28, 365, 367], "registered failure")
    start, days, _, digest = inputs.load(parent / "input-01", args.site, last=1965, digest=ref["input_report"])
    if kind == "gradient-static":
        start = static.production_start(start)
    stops = ref["prefix_days"]
    part = grad.interval(days, 0, 0, stops[-1])
    first = jax.tree.map(lambda x: x[0], part)
    tail = grad.interval(part, 48, 1, stops[-1] - 1)
    payload = jax.device_put((start, first, tail))
    aim = np.eye(4)[i]
    report.update(
        input_report=digest,
        source_gradient=pin,
        source_stage=stage,
        axis=i,
        parameter=grad.PARAMS[i],
        prefix_days=stops,
        outputs=grad.OBS,
        probes=[],
        calls=[],
    )

    def invoke(fn, v):
        out, timing = grad.execute(grad.checked(fn), v, *payload)
        report["calls"].append(timing)
        obs, (flags, clock) = out[0], out[-1]
        verify(int(clock) == 367 * 48 and np.isfinite(obs).all(), "time range")
        return tuple(map(np.asarray, (obs, flags, *out[1:-1])))

    base, flags = invoke(grad.forward, np.ones(4))
    _, mask, tangent = invoke(grad.tangent, aim)
    np.testing.assert_array_equal(flags, mask)
    jvp = grad.checkpoints(tangent, stops)
    np.testing.assert_array_equal(grad.checkpoints(base, stops), ref["base"])
    np.testing.assert_array_equal(jvp, ref["jvp"][i])
    report["jvp"] = jvp.tolist()
    for h in STEPS:
        minus, plus = [invoke(grad.forward, 1 + s * h * aim) for s in (-1, 1)]
        center, summary = difference(tangent, base, minus[0], plus[0], h)
        fd = grad.checkpoints(center, stops)
        original = next((r for r in ref["probes"] if r["step"] == h), None)
        if original:
            np.testing.assert_array_equal(fd, original["difference"][i])
        gap = grad.compare(jvp, fd, atol=1e-6, rtol=1e-4)
        report["probes"].append(
            dict(
                h=h,
                replicated=original is not None,
                fd=fd.tolist(),
                registered_prefix_gap=gap,
                events_day2=[grad.events(flags, x[1]) for x in (minus, plus)],
                **summary,
            )
        )
        print(
            args.site,
            grad.PARAMS[i],
            h,
            gap["misses"],
            summary["peak_gpp_day"],
            summary["second_diff_peak"],
            flush=True,
        )


if __name__ == "__main__":
    common.job(common.parser(__doc__).parse_args(), "sweep", SOURCES, work)

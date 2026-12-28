"""Six nominal training sites. Diagnose conditional versus autonomous water and heat at frozen J."""

from functools import partial
from time import perf_counter, process_time

import numpy as np

from . import forge_checkpoint as ck
from . import forge_pool as spec
from . import forge_runtime as runtime
from . import forge_validate, teacher50_store
from .delivery_capture import verify

SITES = ("315.0-077.0", "341.0-079.0", "323.0-087.0", "305.0-097.0", "329.0-085.0", "285.0-089.0")
FIELDS = ("humrel", "qsurf", "shumdiag", "stempdiag")


def selected(data):
    order = sum(spec.groups("P")[1], [])
    ids = tuple(next(s for s in order if data["rows"][s]["soil"] == k) for k in (1, 2, 3, 4, 5, 7))
    verify(ids == SITES, "changed diagnostic sample")
    return ids


def errors(y, target):
    out = {}
    for k in FIELDS:
        a, b = np.asarray(getattr(y, k)), np.asarray(getattr(target, k))
        verify(a.shape == b.shape and a.shape[0] % 365 == 0, "factor of 48 or clock error")
        n = a.shape[0] // 365
        out[k] = abs(a - b).reshape(n, -1).mean(1).tolist()
        if k in ("humrel", "shumdiag"):
            t = 1e-8 if k == "humrel" else 0
            out[k + "_switch"] = ((a > t) != (b > t)).reshape(n, -1).sum(1).tolist()
    return out


def year_conditioned(p, norm, state, x, reset_roots, injan, soil):
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import forge_method, large_boundary, large_model

    weather, qair, plant = x
    code = forge_method.encode(p, norm, weather)

    def step(old, inp):
        memory, roots, h = old
        canopy, enc, air, reset = inp
        entering = jnp.where(reset, reset_roots, roots)
        new, y = large_boundary.decode(p, norm, memory, entering, h, canopy, enc, air, njsc=soil)
        checkify.check(large_model._valid_prediction(new, entering, y), "conditional predicted boundary")
        return (new, y.roots, y.end.humrel[-1]), y.end

    return jax.lax.scan(step, state, (plant, code, qair, injan))


def conditioned(ex, p, norm, fn):
    import jax
    from jax.experimental import checkify

    from . import large_boundary, multisoil_net

    s, roots, reset, h, flags, soil = multisoil_net.item(ex, "conditional")
    flags = np.array(flags, copy=True)
    flags[0] = False
    state = (large_boundary.initial_memory(p, s.initial), roots, h)
    annual = {}
    for i in range(50):
        t = slice(365 * i, 365 * (i + 1))
        inputs = tuple(np.asarray(a)[t] for a in (s.weather, s.qair, s.plant))
        err, (state, fields) = fn(p, norm, state, inputs, reset, flags[t], soil)
        try:
            err.throw()
        except checkify.JaxRuntimeError as exc:
            return dict(reason=str(exc), year=1961 + i)
        target = jax.tree.map(lambda v: v[t], s.target)
        for k, v in errors(fields, target).items():
            annual.setdefault(k, []).extend(v)
    return dict(annual=annual)


def auto(runner, ex):
    from . import large_eval, large_eval_core, large_eval_report

    call, obs, fields = runner.forecast(ex.case, signed=True)
    r = dict(call=call)
    if not large_eval.admissible(call, obs, fields, True, 18250):
        return r, None
    large_eval_report.observations(obs, call)
    r.update(annual=errors(fields, ex.sample.target), carbon=large_eval_core.annual(obs).tolist())
    return r, (obs, fields)


def change(reference, other):
    x, y = reference[0], other[0]
    delta = (y - x)[364::365, 2:4]
    five = np.vstack((np.zeros((1, 2)), delta))
    switches = errors(other[1], reference[1])
    return dict(
        mean_abs=abs(delta).mean(0).tolist(),
        max_abs=abs(delta).max(0).tolist(),
        end=delta[-1].tolist(),
        net5=abs(five[5:] - five[:-5]).mean(0).tolist(),
        late_net=(delta[-1] - delta[34]).tolist(),
        supply_switches=sum(switches["humrel_switch"]),
        layer_switches=sum(switches["shumdiag_switch"]),
        daily_sign_flips=int(np.count_nonzero(np.sign(x[:, 0]) != np.sign(y[:, 0]))),
    )


def run(a):
    start = perf_counter(), process_time()
    from . import forge_eval as ev

    proc, dev, data, info = runtime.start(a, *ev.SOURCES, "forge_validate", "forge_process", "forge_precision")
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    from . import forge_controls, forge_forecast, forge_precision, joint_fit, large_eval_core
    from .training_timing import memory

    verify(info["dataset"] == a.dataset, "diagnostic origin")
    note = forge_validate.note()
    parent = a.root / spec.OUT / "process" / f"{a.attempt:02}"
    parent.mkdir(parents=True)
    values, pins, runners = {}, {}, {}
    norm = spec.norm(data)
    for arm in spec.ARMS:
        p, pins[arm] = ck.endpoint(a.root, arm, "J", a.dataset)
        values[arm] = p
        runners[arm] = (large_eval_core.Runner if arm == "m96" else forge_forecast.Runner)(p, norm)
    for key, dtype in (("mirror64", jnp.float64), ("network32", jnp.float32)):
        roll = partial(forge_precision.rollout, dtype=dtype)
        forecast = partial(forge_forecast.continuous, roll=roll)
        runners[key] = forge_forecast.Runner(values["m96"], norm, forecast=forecast)
    links = {}
    fn = jax.jit(checkify.checkify(year_conditioned))
    with jax.default_matmul_precision("highest"):
        for s in selected(data):
            joint_fit.capacity(a.root, 4 * 2**30)
            d = parent / s
            d.mkdir()
            ex = spec.read(a.root, s, data, full=True)
            r = dict(site=s, batch=data["rows"][s]["batch"], weights=pins, conditional={}, autonomous={})
            for key in spec.ARMS:
                r["conditional"][key] = conditioned(ex, values[key], norm, fn)
            raw = {}
            for key in runners:
                report, v = auto(runners[key], ex)
                r["autonomous"][key] = report
                if key != "intraday":
                    raw[key] = v
                del v
            if raw["m96"] is not None and raw["mirror64"] is not None:
                r["max_double_difference"] = forge_controls.close(raw["m96"], raw["mirror64"])
                if raw["network32"] is not None:
                    r["precision_effect"] = change(raw["m96"], raw["network32"])
            elif (raw["m96"] is None) != (raw["mirror64"] is None):
                raise ValueError("double mirror acceptance changed")
            links[s] = teacher50_store.seal(d, r)
            print(
                s,
                links[s],
                [v["call"]["status"] for v in r["autonomous"].values()],
                r.get("precision_effect"),
                flush=True,
            )
            del ex, raw
    runtime.finish(info)
    receipt = dict(
        runtime=info, sites=links, note=note, memory=memory(proc, dev), weights=pins, **teacher50_store.elapsed(start)
    )
    print("sealed", teacher50_store.seal(parent, receipt), flush=True)


if __name__ == "__main__":
    parser = runtime.parser(__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--attempt", type=int, default=1)
    run(parser.parse_args())

"""Independent physical JVPs on days 2–29 or 2–365 with a fixed, unperturbed day-one boundary."""

import json
import pickle

import numpy as np

from .compact_run import OBS, PARAMS, execute, interval
from .delivery_capture import sha, verify
from .multisoil_common import SITES, job, paper, parser
from .multisoil_grad import SOURCES, checked, compare

REFERENCE = (
    *SOURCES,
    "multisoil_grad_native",
    "multisoil_grad_static",
    "multisoil_physical",
    "hybrid_block",
    "retained_joint_gradient",
    "retained_joint",
    "bridge_cold_native",
    "delivery_capture",
)


def derivatives(model, data, labels):
    import jax
    import jax.numpy as jnp

    def call(v, inputs):
        return jax.jvp(lambda q: model(q, inputs), (jnp.ones_like(v),), (v,))

    run = checked(call)
    primal = None
    values, timing = [], {}
    for name, direction in zip(PARAMS, np.eye(4), strict=True):
        (base, diff), timing[name] = execute(run, direction, data)
        if primal is not None:
            np.testing.assert_array_equal(primal, base)
        else:
            primal = np.asarray(base)
        values.append(np.asarray(diff))
        print(labels, name, timing[name], flush=True)
    return primal, np.stack(values), timing


def compact(q, data):
    from .compact_model import integrate

    site, state, params, days = data
    return integrate(site, state, q * params, days)[1].obs


def comparison(base, x, control_obs, grads, dx, count):
    """Identical pointwise criteria for the 28-day prefix and any full-year extension."""
    verify(count in (28, 364) and x.shape[0] >= count, "comparison span")
    verify(x.shape == control_obs.shape == base.shape == (len(x), 6), "daily observables")
    verify(grads.shape == dx.shape == (4, len(x), 6), "JVP shape")
    return dict(
        native_control=compare(x[:count], control_obs[:count], atol=1e-8, rtol=0.0),
        daily=compare(base[:count], x[:count], atol=1e-8, rtol=0.0),
        directions=compare(grads[:, :count], dx[:, :count], atol=1e-9, rtol=1e-8),
    )


def native_context(root, year, proof, deck):
    """Reopen the exact native deck read-only. Its path is part of the source clock identity."""
    from jax_orchidee.driver import orchestration as d
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

    from .native_return import effective

    config = root / "configs/orchidee_man_250919.yaml"
    path = year / "used_run.def"
    verify(path.read_bytes() == deck and proof["deck"] == sha(deck), "native day-one deck")
    context = d.prepare_paper_1961_driver_context(
        config,
        year=1961,
        used_run_def_path=path,
        reference_run_dir=resolve_paper_landpoint_reference(root, proof["site"]).output_dir,
    )
    context = d._paper_native_initialization_context(context, year=1961)
    values = effective(context, proof["parameter_readback"], proof["arjv"])
    return (
        config,
        context,
        dict(
            effective=values,
            path=str(path),
            deck_sha256=sha(deck),
            run_id=d._source_clock_setup(context).binding.run_id,
        ),
    )


def static_salinity(series, count):
    """Compare every half hour to one cell, including within-day changes."""
    salt = np.asarray(series)
    verify(salt.shape == (count, 48, 1) and np.isfinite(salt).all(), "salinity axes")
    np.testing.assert_array_equal(salt, np.broadcast_to(salt[0, 0], salt.shape))
    return salt[0, 0]


def work(args, record):
    import jax

    from jax_orchidee.driver import orchestration as d

    from . import compact_prepare as cp
    from .bridge_cold_model import physical_first
    from .hybrid_block import OBSERVABLES, admit, evaluator
    from .hybrid_run import FIELDS
    from .multisoil_grad_static import production_start
    from .multisoil_input import load
    from .multisoil_physical import check_texture

    verify(args.site in SITES and OBS == OBSERVABLES == FIELDS[:6], "pilot site and observation order")
    path = args.output.parent
    proof, deck = paper(args.root, args.site)
    native = path / "native-01"
    verify(json.loads((native / "paper.json").read_bytes()) == proof, "native deck mismatch")
    year = native / "1961"
    annual = (year / "year.json").read_bytes()
    verify(sha(annual) == json.loads((year / "link.json").read_bytes())["annual"], "year link")
    control = json.loads(annual)
    verify(control["site"] == args.site and control["deck_sha256"] == proof["deck"], "native site and deck")
    packet = (year / "day1.pkl").read_bytes()
    receipt = (year / "first.json").read_bytes()
    info = json.loads(receipt)
    verify(info["first_sha"] == sha(packet) and info["initial_clock"] == 0 and info["year"] == 1961, "native packet")
    verify(info["first_sha"] == control["first_sha"], "year integrity")
    state = pickle.loads(packet)
    verify(int(state.source_clock_runtime.last_applied_istp) == 48, "native start")
    config, context, checks = native_context(args.root, year, proof, deck)
    verify(checks["effective"] == control["before"] == control["after"], "effective parameters")
    verify(state.source_clock_runtime.binding == d._source_clock_setup(context).binding, "native day-one binding")
    record.update(paper=proof, checks=checks)
    count = args.days
    data, options = admit(config, context, state, 1961, count)
    start, days, _, digest = load(path / "input-01", args.site, last=1965)
    np.testing.assert_array_equal(start["params"], proof["parameter_readback"])
    np.testing.assert_array_equal(start["site"].heat.njsc, SITES[args.site])
    check_texture(start["site"], SITES[args.site])
    if SITES[args.site] == 2:
        start = production_start(start)
    record["water_thresholds"] = "legacy2" if SITES[args.site] == 2 else "indexed"
    portion = interval(days, 48, 1, count)
    for field in portion.air._fields:
        actual = np.asarray(getattr(data.forcing, field)).reshape(count, 48)
        np.testing.assert_array_equal(actual, getattr(portion.air, field), err_msg=field)
    np.testing.assert_array_equal(
        np.asarray(data.forcing.source_clock.istp), np.arange(49, 49 + count * 48).reshape(count, 48)
    )
    tide = np.asarray(data.forcing.tide_height)
    np.testing.assert_array_equal(tide, np.broadcast_to(start["site"].tide, tide.shape))
    salt = static_salinity(data.forcing.salinity, count)
    control_salt = cp.df.assemble_pft14_control_salinity_first_step(
        salinity=salt, control_salinity_min=context.control_salinity_min
    ).payload["control_salinity"]
    np.testing.assert_array_equal(start["site"].salt, np.asarray(control_salt).reshape(()))
    record.update(
        input_report=digest,
        first_json=sha(receipt),
        first_sha=sha(packet),
        fixed_initial_clock=48,
        final_clock=48 * (count + 1),
        parameters=PARAMS,
        outputs=OBS,
        days=count,
    )
    first = jax.tree.map(lambda x: x[0], days)
    site, initial, params, seed = (start[k] for k in ("site", "column", "params", "seed"))
    (column, row, _), record["day1"] = execute(checked(physical_first), site, initial, params, seed, first)
    np.testing.assert_allclose(row.obs, [info["first"][k] for k in OBS], rtol=0, atol=1e-8)
    verify(int(column.clock) == 48, "compact start")
    base, grads, record["compact"] = derivatives(compact, (site, column, params, portion), "compact")
    jax.clear_caches()
    predict = evaluator(config, options)

    def physical(q, inputs):
        return predict(None, q, None, inputs)[1]

    x, dx, record["native"] = derivatives(physical, data, "native")
    verify(sha((year / "days.npy").read_bytes()) == control["daily"], "native outputs")
    control_obs = np.load(year / "days.npy", allow_pickle=False)[1 : count + 1, :6]
    record.update(
        year_report=sha(annual),
        prefix28=comparison(base, x, control_obs, grads, dx, 28),
        **comparison(base, x, control_obs, grads, dx, count),
        compact_daily=base.tolist(),
        native_daily=x.tolist(),
        compact_jvp=grads.tolist(),
        native_jvp=dx.tolist(),
    )
    verify((year / "used_run.def").read_bytes() == deck, "native deck changed")
    print(record["daily"], record["directions"], flush=True)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--days", type=int, choices=(28, 364), default=28)
    job(p.parse_args(), "gradient-native", REFERENCE, work)

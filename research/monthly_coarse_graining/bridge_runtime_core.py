"""Paired full-column B28 computation. No weather features or daily state are supplied by a teacher."""

from pathlib import Path

import numpy as np

from . import compact_package as package
from . import compact_run, daily_inverse, daily_run
from . import window_long as long
from .checked_fit import preserve_checks
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_water import scripts

PLAN = Path(__file__).with_name("BRIDGE_RUNTIME_PROTOCOL.md")
PLAN_SHA = "a769f544097d6e843e67b6cecbdab634e53dddccaea7a4ca899a7f47c87cc34d"
SITE = "021.0-111.0"
BASE = long.BASE / "bridge_644ca7bf/runtime48"
LABELS = ("physics", "joint20-43", "joint20-71")
KINDS = ("forward", "jvp", "vjp", "delta")
STEPS = (1e-6, 1e-2)
YEARS = 48
NOBS = YEARS * 26
CPU = 10
ATOL = 1e-8


def direction_table():
    for axis in range(4):
        for step in STEPS:
            for sign in (-1, 1):
                q = np.ones(4, np.float64)
                q[axis] += sign * step
                yield axis, step, sign, q


def observation(daily):
    """Independent NumPy readback of monthly mean fluxes and year-end stocks."""
    a = np.asarray(daily)
    verify(a.ndim == 2 and a.shape[1:] == (6,) and len(a) > 0 and len(a) % 365 == 0, "full daily years")
    x = a.reshape((-1, 365, 6))
    boundaries = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    flux = np.stack([x[..., 0], x[..., 4] + x[..., 5]], axis=-1)
    means = np.stack([flux[:, i:j].mean(1) for i, j in zip(boundaries[:-1], boundaries[1:], strict=True)], axis=1)
    z = np.concatenate([means[..., 0], means[..., 1], x[:, -1, 2:4]], axis=1).ravel()
    verify(np.isfinite(z).all(), "finite annual observation")
    return z


def projection(physical):
    values = observation(physical)
    verify(values.shape == (NOBS,), "48-year output")
    sigma = daily_inverse.normalize(values)
    verify(np.isfinite(sigma).all() and np.all(sigma > 0), "fixed scales")
    return sigma, np.linspace(0.5, 1.5, NOBS) / (NOBS * sigma)


def functions(step, initialize):
    """Build the same timing boundaries for the two models, and test those boundaries with small columns."""
    import jax
    import jax.numpy as jnp

    def trajectory(q, values, daily):
        site, column, params, days, weights, norm = values
        if q.shape != (4,) or params.shape != (4,):
            raise ValueError("four parameter multipliers")
        physical = q * params
        initial = initialize(weights, column)
        blocks = jax.tree.map(lambda a: a.reshape((-1, 365, *a.shape[1:])), days)

        def part(state, block):
            end, d, active = step(site, state, physical, block, weights, norm, daily)
            return end, (d, active) if daily else daily_inverse.observe(d.obs)

        end, reports = jax.lax.scan(jax.checkpoint(part), initial, blocks)
        if daily:
            d, active = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), reports)
            return end, d, active
        return reports.reshape(-1)

    def forward(q, *values):
        return trajectory(q, values, True)

    def z(q, *values):
        return trajectory(q, values, False)

    checked = preserve_checks(z)

    def matrix(q, *values):
        def direction(v):
            return jax.jvp(lambda a: checked(a, *values), (q,), (v,))

        primal, tangent = jax.lax.map(direction, jnp.eye(4, dtype=q.dtype))
        return primal, tangent.T

    def reverse(q, cotangent, *values):
        return jax.value_and_grad(lambda a: jnp.vdot(cotangent, checked(a, *values)))(q)

    return dict(forward=forward, delta=forward, jvp=matrix, vjp=reverse)


def models(label):
    verify(label in LABELS, "B28 model")
    if label == "physics":
        from . import compact_model

        def physical(site, state, params, days, weights, norm, trace):
            if weights is not None or norm is not None:
                raise ValueError("physical column cannot accept neural input")
            end, output = compact_model.integrate(site, state, params, days, trace=trace, remat=True)
            if trace:
                daily, details = output
                return end, daily, details[1].assimilate.sum(axis=-1)
            return end, output, None

        return functions(physical, lambda _, column: column)
    from . import rooted_model

    def hybrid(site, state, params, days, weights, norm, trace):
        code = rooted_model.encode(weights, norm, days)
        end, daily = rooted_model.scan(site, state, params, code, weights, norm, remat=True)
        return end, daily, daily.active if trace else None

    return functions(hybrid, rooted_model.begin)


def physical_data(root, ident):
    root = Path(root)
    years, status = long.long_shared.fixed_physics(root / long.OLD_LONG, SITE)
    verify(years == YEARS, "B28 primary 48-year training case")
    case, target, proof = long.old_input(root, SITE, status, ident)
    long.verify_case(case, target)
    control = proof["verification"]["control"]
    directory = root / long.OLD_LONG / "control" / SITE
    old = read_json(directory / "run.json", control["receipt"])
    verify(
        old["source"] == scripts((*package.SOURCES, "compact_run"))
        and old["contract"]["mode"] == "control"
        and old["physics"] == long.long_panel.PHYSICS
        and old["origin"] == case.origin
        and old["days"] == long.DAYS
        and old["offset"] == 0
        and list(old["multipliers"]) == [1.0] * 4,
        "B28 frozen compact control and source",
    )
    final = package.read_npz(directory / "final.npz", control["final"])
    return case, target, final, proof


def hybrid_data(root, label, ident, case, proof, physical):
    from . import bridge_trial_assess as trial
    from . import rooted_boundary

    verify(label in LABELS[1:], "B25 final model")
    seed = int(label.split("-")[-1])
    inputs = trial.registered(root, "joint20", seed, ident)
    fit, meta, _, ck, model = inputs
    verify(
        model["nlong"] == 20
        and ck["step"] == 232
        and meta["parameters"] == 34512
        and meta["contract"]["years"][SITE] == 24
        and meta["contract"]["objective"] == "joint",
        "B28 matched 20-site joint run",
    )
    p, norm, loaded = rooted_boundary.load_fit(fit)
    verify(loaded == ck, "B28 authenticated weights")
    folder = trial.forecast_path(root, "joint20", seed, "long")
    record, stamp, _ = trial.read_forecast(root, "joint20", seed, "long", ident, inputs, trial.source_ids(), raw=False)
    entry = record["sites"][SITE]
    verify(entry["role"] == "main" and entry["physical"] == proof, "B28 same restart and drivers")
    np.testing.assert_array_equal(entry["parameters"], case.params)
    directory = folder / SITE
    ref = package.read_npz(directory / "reference.npz", entry["reference"])
    for k in ("clock", "obs", "carbon.valid"):
        np.testing.assert_array_equal(ref[k], physical[k])
    old = entry["backends"]["strict"]
    lineage = dict(
        fit=model,
        forecast=stamp,
        seal=sha(folder / "complete.json"),
        reference=entry["reference"],
        attempt=old["attempt_receipt"],
        status=old["status"],
    )
    directory /= "strict"
    raw = read_json(directory / "attempt.json", old["attempt_receipt"])
    verify(all(old[k] == v for k, v in raw.items()), "B28 strict replay provenance")
    if raw["status"] != "ok":
        verify(raw["status"] == "failed" and raw["reason"], "B28 unsupported strict status")
        return None, None, None, None, dict(lineage, reason=raw["reason"])
    daily = package.read_npz(directory / "base.npz", old["daily"])
    final = package.read_npz(directory / "base-end.npz", old["final"])
    return p, norm, daily, final, dict(lineage, daily=old["daily"], final=old["final"])


def compare_fields(actual, expected):
    verify(set(actual) == set(expected) and bool(actual), "B28 matching field names")
    peak = 0.0
    for k, a in actual.items():
        a, b = np.asarray(a), np.asarray(expected[k])
        verify(
            a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(),
            ("B28 field shape, dtype or finiteness", k),
        )
        if a.dtype.kind == "f":
            err = float(np.abs(a - b).max(initial=0.0))
            verify(err <= ATOL, ("B28 continuous difference", k, err))
            peak = max(peak, err)
        else:
            np.testing.assert_array_equal(a, b, err_msg=k)
    return peak


def audit_daily(label, case, out, reference=None):
    state, daily, active = out
    fields = package.flatten(daily)
    terminal = package.flatten(dict(column=state))
    physical = label == "physics"
    stat = (
        compact_run.audit(fields, case.state, state, 0, 1963)
        if physical
        else daily_run.audit(fields, case.state, state)
    )
    verify(stat["last_clock"] == long.END_CLOCK, "B28 final clock")
    np.testing.assert_array_equal(fields["clock"], case.days.end_clock)
    n = long.DAYS
    obs = fields["obs"]
    active = np.asarray(active)
    water = fields["ledger.water_available" if physical else "supplied"]
    verify(
        obs.shape == (n, 6)
        and active.shape == water.shape == (n,)
        and active.dtype.kind in "iu"
        and water.dtype.kind in "iu"
        and np.all((active >= 0) & (active <= 48))
        and np.all((water >= 0) & (water <= 48)),
        "B28 daily gate counts",
    )
    if not physical:
        np.testing.assert_array_equal(active, fields["active"])
    checks = dict(closure=stat["closure"], last_clock=stat["last_clock"])
    if reference is not None:
        original, end = reference
        np.testing.assert_array_equal(obs[:, 0] == 0, original["obs"][:, 0] == 0)
        checks.update(
            daily_abs=compare_fields(fields, original),
            final_abs=compare_fields(terminal, end),
            daily_keys=len(fields),
            final_keys=len(terminal),
            same_zero_mask=True,
        )
    arrays = dict(z=observation(obs), zero=(obs[:, 0] == 0), active=active, supplied=water)
    return arrays, checks


def verify_duality(jac, cotangent, reverse):
    for value, shape in ((jac, (NOBS, 4)), (cotangent, (NOBS,)), (reverse, (4,))):
        verify(value.shape == shape and np.isfinite(value).all(), "B28 finite derivative")
    forward = cotangent @ jac
    absolute = np.abs(forward - reverse)
    limit = ATOL * (1 + np.maximum(np.abs(forward), np.abs(reverse)))
    return dict(
        projected=forward.tolist(),
        reverse=reverse.tolist(),
        absolute=absolute.tolist(),
        limit=limit.tolist(),
        passed=bool(np.isfinite(absolute).all() and np.all(absolute <= limit)),
    )

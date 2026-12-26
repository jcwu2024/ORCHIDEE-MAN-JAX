"""Post-hoc 323 diagnostic. Log entry LAI without altering a single forward operation.

DIFFUCO diffuco_trans_co2, diffuco.f90:2214-2234, 2524 and 2821-2827.
Count potential LAI layers only, before the independent half-hour activity mask.
The compact teacher provides daily LAI. Full JAX is the reference for stocks and fluxes.
"""

import numpy as np

from . import compact_run, joint_results, large_model
from . import joint_common as jc
from . import joint_eval as ev
from . import joint_plan as plan
from . import multisoil_cache as cache
from . import teacher50_store as store
from .delivery_capture import sha, verify

SOURCES = tuple(dict.fromkeys((*joint_results.SOURCES, "joint_canopy", "daily_canopy", "daily_reduced")))


def trajectory(case, p, norm):
    import jax
    import jax.numpy as jnp

    site, params = case.site, case.params
    day = jax.tree.map(lambda x: x[0], case.days)
    start, first, _ = large_model.hybrid_first(site, case.column, params, case.seed, day, p, norm)
    rest = large_model.encode(p, norm, jax.tree.map(lambda x: x[1:], case.days))

    def step(old, air):
        # daily_reduced.annual changes the season flag and inundation, never LAI.
        updated, daily = large_model.advance(site, old, params, air, p, norm, signed=True)
        return updated, (old.plant.lai, daily.obs)

    last, (lai, obs) = jax.lax.scan(step, start, rest)
    return jnp.concatenate((case.column.plant.lai[None], lai)), jnp.vstack((first.obs, obs)), last.clock


def years(model, lai, levels, annual):
    verify(lai.shape == (jc.DAYS,) and np.isfinite(lai).all() and np.all(lai >= 0), "daily entry LAI")
    verify(len(levels) == 20 and levels[0] == 0 and np.all(np.diff(levels) > 0), "source levels")
    available = np.where(lai > 0, np.searchsorted(levels, lai, side="right"), 0)
    for i, year in enumerate(store.YEARS):
        interval = slice(i * 365, (i + 1) * 365)
        v, n = lai[interval], available[interval]
        yield dict(
            model=model,
            year=year,
            min_lai=v.min(),
            max_lai=v.max(),
            mean_lai=v.mean(),
            mean_layers=n.mean(),
            max_layers=int(n.max()),
            reach3=int((n >= 3).sum()),
            reach4=int((n >= 4).sum()),
            **dict(zip(ev.COLUMNS, annual[i], strict=True)),
        )


def run(args, report):
    import jax

    site = plan.HARD
    r, token = jc.use(args.root, site)
    verify(not r["train"] and r["supervision"] and site not in ev.exposure(), "internal check only")
    ex = jc.example(args.root, site, r)
    folder = args.root / jc.common.roster.BASE / r["provider"] / "sites" / site / r["stages"]["cache"]
    s, _ = store.sealed(folder, r["pins"]["cache"])
    parts = []
    for end in ("1995", "2010"):
        data = cache.read_fields(folder / f"base-{end}.npz", s["arms"]["base"]["files"][end], s["format"])
        parts.append(data["lai"])
        del data
    levels = np.asarray(ex.case.site.exchange.parameters["lai_light"].laitab)[:-1]
    physical = np.concatenate(parts)
    gap = np.max(abs(ev.core.annual(ex.obs) - ev.reference(args.root, r)), axis=0)
    report.update(site=site, use=token, levels=levels.tolist(), max_annual_gap=gap.tolist(), models={})
    rows = list(years("compact_lai_full_jax_flux", physical, levels, ev.reference(args.root, r)))
    series = dict(compact=physical)
    exe = None
    for model in args.models:
        evaluation = args.root / jc.OUT / "eval" / f"prior-{model}-01"
        forecast, pin = jc.receipt(evaluation, "forecast")
        item = forecast["sites"][site]
        verify(not item["joint_fit"] and item["use"] == token, "323 must remain unseen")
        signed = item["modes"]["signed"]
        info = report["models"][model] = dict(release=pin, ok=bool(signed["digest"]))
        if not info["ok"]:
            continue
        saved = store.pkg.read_npz(evaluation / site / "signed.npz", signed["digest"])
        runner, identity, fitted = ev.model(args.root, model)
        verify(identity == forecast["model"] and site not in fitted, "same endpoint")
        values = jax.device_put((ex.case, *runner._weights))
        if exe is None:
            exe, report["build"] = compact_run.compile_checked(trajectory, *values)
        (lai, obs, clock), info["compute"] = compact_run.execute(exe, *values)
        verify(int(clock) == 876000, "trajectory length")
        delta = abs(np.asarray(obs) - saved["obs"])
        info.update(max_abs=delta.max(0).tolist(), different=int((delta != 0).sum()))
        np.testing.assert_allclose(obs, saved["obs"], atol=1e-8, rtol=0)
        series[model] = np.asarray(lai)
        rows.extend(years(model, series[model], levels, saved["annual"]))
    report["series"] = store.saved(args.output / "dawn.npz", series)
    path = args.output / "JOINT_CANOPY.tsv"
    data = joint_results.tsv(rows)
    with path.open("xb") as file:
        file.write(data)
    verify(path.read_bytes() == data, "table readback")
    report["annual"] = sha(data)


if __name__ == "__main__":
    parser = jc.parser(__doc__)
    parser.add_argument("--models", choices=ev.MODELS, nargs="+", default=ev.MODELS)
    args = parser.parse_args()
    verify(len(args.models) == len(set(args.models)), "duplicate endpoint")
    jc.job(args, "canopy", args.root / jc.OUT / f"canopy-{args.attempt:02}", SOURCES, run)

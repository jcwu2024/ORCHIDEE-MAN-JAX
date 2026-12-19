"""Independent source-kernel, ordinary-path and physical-tail candidate checks."""

import argparse
import gc
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from .compact_audit import read_json
from .compact_run import audit, compile_checked, measured, read_case
from .compact_sites import free_virtual_kib
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime
from .panel_domain import compare_trees, tree_fields

LIMIT_MIB = 2048

VM_MIN_KIB = 8 * 1024**2

ATOL = 1e-8

ARMS = ("base", "vc90", "vc110")


def native_day(state, forcing, params, geometry, resource):
    """Compose existing full-model JAX carbon kernels on the exact local inputs.



    The second PFT slot is the occupied PFT14; the first is the inert bare slot.

    Constant mortality makes the other gap evaluation inputs inactive.

    """

    import jax.numpy as jnp

    from jax_orchidee.stomate import carbon_kernels as src

    from . import compact_carbon as c
    from .carbon_pilot import fractions

    def pft(x):

        return jnp.stack((jnp.zeros_like(x), x))[None, ...]

    dtype = state.carbon.dtype

    q = c.fold(forcing, params[1], geometry.root_weights)

    gpp, air, root = q[0], q[5], q[6]

    parts = c.maintenance_parts(state.carbon[:12], air, root)

    stock = pft(state.carbon[:12])[..., None]

    active = jnp.array([[False, True]])

    tree = jnp.array([False, True])

    natural = tree

    laidev = jnp.array([False, False])

    sla = jnp.array([0.0153, 0.0153])

    zero2 = jnp.zeros((1, 2), dtype=dtype)

    zero4 = jnp.zeros_like(stock)

    npp = src.npp_closed_update(
        stock,
        pft(gpp),
        pft(fractions(state.carbon[0], state.carbon[12], resource, params[2])),
        pft(parts),
        active,
        jnp.array([0.0, 0.28]),
        dt_days=1.0,
        tax_max=0.8,
        min_stomate=c.FLOOR,
    )

    book = src.npp_leaf_age_sla_age_update(
        npp.biomass,
        npp.biomass_before_alloc,
        npp.bm_alloc,
        pft(state.carbon[13:17]),
        pft(state.carbon[17:]),
        pft(state.carbon[12]),
        active,
        tree,
        pft(jnp.asarray(0.0153)),
        pft(jnp.asarray(0.0153)),
        sla,
        sla,
        dt_days=1.0,
        min_stomate=c.FLOOR,
    )

    gap = src.gap_mortality_step(
        npp_longterm=zero2,
        turnover_longterm=zero4,
        lm_lastyearmax=zero2,
        pft_present=active,
        biomass=npp.biomass,
        ind=pft(jnp.asarray(1.0)),
        bm_to_litter=zero4,
        t2m_min_daily=jnp.array([jnp.min(forcing.air)]),
        tmin_spring_time=zero2,
        sla_calc=book.sla_calc,
        natural=natural,
        is_tree=tree,
        pasture=jnp.array([False, False]),
        availability_fact=jnp.array([0.0, 0.0]),
        residence_time=jnp.array([1.0, params[3]]),
        tmin_crit=jnp.array([src.DEFAULT_UNDEF, src.DEFAULT_UNDEF]),
        leaf_tab=jnp.array([4, 1]),
        pheno_type=jnp.array([1, 1]),
        dt_days=1.0,
        lpj_gap_const_mort=True,
        ok_dgvm=False,
        min_stomate=c.FLOOR,
    )

    leafagecrit = jnp.array([730.0, 730.0])

    after_fall, turnover, frac, _ = src.turnover_leaf_age_fall(
        gap.biomass,
        zero4,
        book.leaf_age,
        book.leaf_frac,
        jnp.atleast_1d(state.t2m_month),
        is_tree=tree,
        natural=natural,
        ok_laidev=laidev,
        leafagecrit=leafagecrit,
        dt_days=1.0,
    )

    after, turnover, age = src.turnover_tree_fruit_and_sapwood(
        after_fall,
        turnover,
        book.age,
        is_tree=tree,
        tau_fruit=jnp.array([90.0, 90.0]),
        tau_sap=jnp.array([730.0, 730.0]),
        ok_dgvm=False,
        dt_days=1.0,
    )

    vmax = src.vmax_step(
        leaf_age=book.leaf_age,
        leaf_frac=frac,
        vcmax25=jnp.array([0.0, params[0]]),
        n_limfert=jnp.ones((1, 2)),
        leaf_timecst=leafagecrit / 4.0,
        leafagecrit=leafagecrit,
        pheno_type=jnp.array([1, 1]),
        leaf_tab=jnp.array([4, 1]),
        ok_laidev=laidev,
        dt_days=1.0,
        ok_dgvm=False,
        ok_nlim=False,
        min_stomate=c.FLOOR,
    )

    result = jnp.concatenate((after[0, 1, :, 0], age[0, 1:2], vmax.leaf_age[0, 1], vmax.leaf_frac[0, 1]))

    values = dict(
        carbon=result,
        lai=result[0] * 0.0153,
        vcmax=vmax.vcmax[0, 1],
        gpp=gpp,
        npp=npp.npp[0, 1],
        maintenance=npp.resp_maint[0, 1],
        growth=npp.resp_growth[0, 1],
        death=gap.bm_to_litter[0, 1, :, 0].sum(),
        turnover=turnover[0, 1, :, 0].sum(),
    )

    details = dict(
        npp_stock=npp.biomass[0, 1, :, 0],
        pre_turnover_frac=book.leaf_frac[0, 1],
        post_gap_stock=gap.biomass[0, 1, :, 0],
        post_fall_stock=after_fall[0, 1, :, 0],
        post_fall_frac=frac[0, 1],
        death_by_part=gap.bm_to_litter[0, 1, :, 0],
        turnover_by_part=turnover[0, 1, :, 0],
    )

    return values, details


def values(new, d):

    return dict(
        carbon=new.carbon,
        lai=new.lai,
        vcmax=new.vcmax,
        gpp=d.gpp,
        npp=d.npp,
        maintenance=d.resp_maint,
        growth=d.resp_growth,
        death=d.death,
        turnover=d.turnover,
    )


def candidate_vector(q, state, forcing, params, geometry, resource):

    from .leaf_tail import carbon_step

    new, d = carbon_step(state, forcing, q * params, geometry)

    return vector(values(new, d))


def original_vector(q, state, forcing, params, geometry, resource):

    from .compact_carbon import carbon_step

    return vector(values(*carbon_step(state, forcing, q * params, geometry)))


def native_vector(q, state, forcing, params, geometry, resource):

    return vector(native_day(state, forcing, q * params, geometry, resource)[0])


def vector(record):

    import jax.numpy as jnp

    return jnp.concatenate(
        (
            record["carbon"],
            *[
                jnp.atleast_1d(record[k])
                for k in ("lai", "vcmax", "gpp", "npp", "maintenance", "growth", "death", "turnover")
            ],
        )
    )


@lru_cache(maxsize=3)
def ad_executables(fn):

    import jax

    return jax.jit(jax.jacfwd(fn, argnums=0)), jax.jit(jax.grad(lambda q, *inputs: fn(q, *inputs).sum()))


def derivative(fn, *inputs):

    import jax
    import jax.numpy as jnp

    q = jnp.ones(4, dtype=jnp.float64)

    t, c = perf_counter(), process_time()

    forward, reverse = ad_executables(fn)

    jvp = np.asarray(jax.block_until_ready(forward(q, *inputs)))

    rev = np.asarray(jax.block_until_ready(reverse(q, *inputs)))

    np.testing.assert_allclose(jvp.sum(axis=0), rev, rtol=1e-8, atol=1e-9)

    verify(np.isfinite(jvp).all() and np.isfinite(rev).all(), "nonfinite local AD")

    return (
        jvp,
        rev,
        dict(
            cpu_s=process_time() - c,
            wall_s=perf_counter() - t,
            reverse_dot_gap=float(np.abs(jvp.sum(axis=0) - rev).max()),
        ),
    )


def local(site, state, forcing, params, *, normal=False):

    import jax
    import jax.numpy as jnp

    from . import compact_carbon as c
    from . import leaf_tail as tail

    new, diag = jax.device_get(jax.jit(tail.carbon_step)(state, forcing, params, site.geometry))

    verify(diag.valid, "candidate local transition rejected")

    ref, staged = jax.device_get(jax.jit(native_day)(state, forcing, params, site.geometry, diag.resource))

    got = values(new, diag)

    comparison = compare_trees(got, ref, "native source local day")

    # Native and candidate use alternate reduction order in positive leaf

    # turnover; absolute stock agreement alone is insufficient for tiny leaves.

    np.testing.assert_allclose(got["carbon"][0], ref["carbon"][0], atol=0.0, rtol=1e-12)

    np.testing.assert_allclose(got["carbon"][17:], ref["carbon"][17:], atol=1e-13, rtol=1e-12)

    verify(np.isfinite(got["carbon"]).all() and abs(float(diag.balance)) < ATOL, "local closure")

    inputs = jax.device_put((state, forcing, params, site.geometry, jnp.asarray(diag.resource)))

    jc, rc, tc = derivative(candidate_vector, *inputs)

    jn, rn, tn = derivative(native_vector, *inputs)

    np.testing.assert_allclose(jc, jn, rtol=1e-7, atol=1e-9)

    np.testing.assert_allclose(rc, rn, rtol=1e-7, atol=1e-9)

    result = dict(
        entry_leaf=float(state.carbon[0]),
        exit_leaf=float(new.carbon[0]),
        gpp=float(diag.gpp),
        closure=float(diag.balance),
        source_comparison=comparison,
        source_exit_leaf=float(ref["carbon"][0]),
        native_stages={k: np.asarray(v).tolist() for k, v in staged.items()},
        candidate_jvp=jc.tolist(),
        native_jvp=jn.tolist(),
        candidate_vjp=rc.tolist(),
        native_vjp=rn.tolist(),
        jvp_max_abs=float(np.abs(jc - jn).max()),
        vjp_max_abs=float(np.abs(rc - rn).max()),
        candidate_ad=tc,
        source_ad=tn,
    )

    if normal:
        old, old_diag = jax.device_get(jax.jit(c.carbon_step)(state, forcing, params, site.geometry))

        verify(old_diag.valid, "regular state was not originally admitted")

        result["original_comparison"] = compare_trees(values(new, diag), values(old, old_diag), "ordinary local day")

        jo, ro, to = derivative(original_vector, *inputs)

        np.testing.assert_allclose(jc, jo, rtol=1e-9, atol=1e-10)

        np.testing.assert_allclose(rc, ro, rtol=1e-9, atol=1e-10)

        result.update(
            original_jvp_max_abs=float(np.abs(jc - jo).max()),
            original_vjp_max_abs=float(np.abs(rc - ro).max()),
            original_ad=to,
        )

    return result


def readout(site, initial, params, days, advance):

    import jax

    from .compact_carbon import CompactCarbonForcing

    def step(old, day):

        new, (daily, detail) = advance(site, old, params, day, trace=True)

        _, x, _, w, thermal, _, _, _ = detail

        forcing = CompactCarbonForcing(
            x.gpp, day.air.temp_air, w.growth, thermal.next_state.stempdiag[:, 0], w.shumdiag
        )

        entry = old.plant._replace(firstcall_season=old.plant.firstcall_season | day.new_year)

        return new, (daily, entry, new.plant, forcing)

    return jax.lax.scan(step, initial, days)


def candidate_readout(site, initial, params, days):

    from .leaf_tail import advance

    return readout(site, initial, params, days, advance)


def ordinary_readout(site, initial, params, days):

    from .compact_model import advance

    def physical(site, state, params, day, *, trace):

        return advance(site, state, params, day, trace=trace)

    return readout(site, initial, params, days, physical)


def numeric_report(a, b):
    """Return the complete fixed-gate audit, even when a field fails."""

    x, y = tree_fields(a), tree_fields(b)

    verify(set(x) == set(y), "comparison field shape")

    fields = {}

    for k in x:
        v, w = x[k], y[k]

        verify(v.shape == w.shape and v.dtype == w.dtype, f"comparison layout {k}")

        verify(np.isfinite(v).all() and np.isfinite(w).all(), f"nonfinite admitted field {k}")

        if v.dtype.kind in "biu":
            mask = v != w

            mx = 0.0

        else:
            delta = np.abs(v - w)

            mx = float(delta.max(initial=0))

            mask = delta > ATOL

        changes = np.argwhere(mask)

        fields[k] = dict(
            max_abs=mx,
            exact=bool(np.array_equal(v, w)),
            violations=int(mask.sum()),
            first_index=changes[0].tolist() if len(changes) else None,
        )

    return dict(
        passed=all(v["violations"] == 0 for v in fields.values()),
        exact=all(v["exact"] for v in fields.values()),
        max_abs=max(v["max_abs"] for v in fields.values()),
        fields=fields,
        failing_fields=[k for k, v in fields.items() if v["violations"]],
    )


def tail_series(site, entry, exits, forcing, daily, params, first, stop):
    """Condition every admitted tail day on its own candidate entry/forcing."""

    import jax

    if first == stop:
        return None

    e = jax.tree.map(lambda x: x[first:stop], entry)

    f = jax.tree.map(lambda x: x[first:stop], forcing)

    n = jax.tree.map(lambda x: x[first:stop], exits)

    d = jax.tree.map(lambda x: x[first:stop], daily)

    def scalar(state, air, resource):

        return native_day(state, air, params, site.geometry, resource)[0]

    (reference, timing) = measured(
        lambda: jax.device_get(jax.block_until_ready(jax.jit(jax.vmap(scalar))(e, f, d.carbon.resource)))
    )

    candidate = values(n, d.carbon)

    report = numeric_report(candidate, reference)

    leaf = candidate["carbon"][:, 0]

    ref_leaf = reference["carbon"][:, 0]

    verify(np.all(leaf > 0.0) and np.all(ref_leaf > 0.0), "positive tail source leaf")

    relative = float((np.abs(leaf - ref_leaf) / ref_leaf).max())

    frac = candidate["carbon"][:, 17:]

    frac_ref = reference["carbon"][:, 17:]

    report.update(
        days=stop - first,
        first_day=first + 1,
        last_day=stop,
        leaf_relative_max=relative,
        leaf_relative_pass=bool(relative <= 1e-12),
        fraction_pass=bool(np.allclose(frac, frac_ref, rtol=1e-12, atol=1e-13)),
        timing=timing,
    )

    report["passed"] &= report["leaf_relative_pass"] and report["fraction_pass"]

    return report


def checked_call(exe, *inputs):

    import jax

    (err, result), timing = measured(lambda: jax.block_until_ready(exe(*inputs)))

    message = err.get()

    if message:
        try:
            err.throw()

        except Exception as exc:
            thrown = f"{type(exc).__name__}: {exc}"

        else:
            raise ValueError("checkify failed to throw")

    else:
        err.throw()

        thrown = None

    return jax.device_get(result), message, thrown, timing


def bounded_prefix(daily, error):

    valid = np.asarray(daily.carbon.valid)

    bad = np.flatnonzero(~valid)

    if error:
        if "unsupported daily plant transition" not in error or not len(bad):
            return 0

        return int(bad[0])

    verify(valid.all(), "unchecked invalid carbon")

    return len(valid)


def peak(proc):

    v = proc.memory_info().peak_wset / 2**20

    verify(v < LIMIT_MIB, "2 GiB peak cap")

    return v


def run(args):

    verify(free_virtual_kib() > VM_MIN_KIB, "free virtual memory >8 GiB required")

    start_t, start_c = perf_counter(), process_time()

    proc, ident = runtime(args)

    import jax

    from . import daily_labels
    from .compact_model import integrate as ordinary
    from .compact_run import interval

    sel = read_json(args.panel / "selection.json")

    verify(args.site in sel["groups"]["train"], "training sites only")

    args.case = args.panel / "cases" / args.site

    args.learned = False

    r = identity(args)

    raw, _ = read_case(args, ident, r)

    site, state, params, days, _, _ = raw

    part = interval(days, int(state.clock), 0, args.days)

    r.update(
        diagnostic_only=True,
        training_usable=False,
        source=scripts(package.SOURCES + ("compact_run", "leaf_tail", "leaf_tail_check", "panel_domain")),
        days=len(part.end_clock),
        arms={},
    )

    args.output.mkdir(parents=True, exist_ok=False)

    base = jax.device_put((site, state, params, part))

    exe_o, r["original_build"] = compile_checked(ordinary, *base)

    exe_z, r["ordinary_readout_build"] = compile_checked(ordinary_readout, *base)

    exe_c, r["candidate_build"] = compile_checked(candidate_readout, *base)

    print("built", args.site, peak(proc), flush=True)

    for arm in args.arms:
        p = np.asarray(params) * np.asarray(daily_labels.ARMS[arm])

        actual = jax.device_put((site, state, p, part))

        (old_end, old), oe, ot, t0 = checked_call(exe_o, *actual)

        (ref_end, (ref, ref_entry, ref_exits, ref_forcing)), re, rt, tz = checked_call(exe_z, *actual)

        (new_end, (new, entry, exits, forcing)), ce, ct, t1 = checked_call(exe_c, *actual)

        n0, nz, n1 = bounded_prefix(old, oe), bounded_prefix(ref, re), bounded_prefix(new, ce)

        tail_days = np.flatnonzero(np.asarray(exits.carbon[:n1, 0]) <= 1e-8)

        first_tail = int(tail_days[0]) if len(tail_days) else n1

        comparable = min(n0, n1, first_tail)

        comparable_readout = min(nz, n1, first_tail)

        public_readout = min(n0, nz)

        def prefix(a, n):

            return jax.tree.map(lambda x: x[:n], a)

        proof = numeric_report(prefix(old, comparable), prefix(new, comparable))

        same_readout = numeric_report(prefix(ref, comparable_readout), prefix(new, comparable_readout))

        same_readout["carbon_states"] = numeric_report(
            prefix(ref_exits, comparable_readout), prefix(exits, comparable_readout)
        )

        control = numeric_report(prefix(old, public_readout), prefix(ref, public_readout))

        if not oe and not ce and first_tail == len(part.end_clock):
            proof["final"] = numeric_report(old_end, new_end)

        if not re and not ce and first_tail == len(part.end_clock):
            same_readout["final"] = numeric_report(ref_end, new_end)

        row = dict(
            parameters=p.tolist(),
            original_error=oe,
            original_exception=ot,
            original_valid_days=n0,
            candidate_error=ce,
            candidate_exception=ct,
            candidate_valid_days=n1,
            ordinary_readout_error=re,
            ordinary_readout_exception=rt,
            ordinary_readout_valid_days=nz,
            ordinary_readout_timing=tz,
            same_readout_prefix=comparable_readout,
            same_readout_control=same_readout,
            original_readout_control=control,
            original_timing=t0,
            candidate_timing=t1,
            prefix=comparable,
            prefix_control=proof,
            first_tail_day=None if first_tail == n1 else first_tail + 1,
            local={},
        )

        if not ce:
            row["closure"] = audit(package.flatten(new), state, new_end, 0, r["origin"]["bundle"]["start"]["year"])[
                "closure"
            ]

        # One originally admitted day and (if present) actual first/next

        # successful tail days. No outputs after a checked error are used.

        choices = {0}

        if first_tail < n1:
            choices.update((first_tail, min(first_tail + 1, n1 - 1)))

        r["arms"][arm] = row

        write(args.output / "run.json", r)

        for i in sorted(choices):
            if i >= n1:
                continue

            e = jax.tree.map(lambda x: x[i], entry)

            f = jax.tree.map(lambda x: x[i], forcing)

            try:
                row["local"][str(i + 1)] = local(site, e, f, p, normal=i < first_tail)

                # The local leaf comparison uses a relative scale as well.

                np.testing.assert_allclose(
                    row["local"][str(i + 1)]["exit_leaf"], exits.carbon[i, 0], atol=0.0, rtol=1e-12
                )

            except (ValueError, AssertionError) as exc:
                row["local"][str(i + 1)] = dict(failure=f"{type(exc).__name__}: {exc}")

            peak(proc)

        row["tail_source_daily"] = tail_series(site, entry, exits, forcing, new, p, first_tail, n1)

        # Preserve a compact, explicitly diagnostic-only daily carbon comparison.

        if n1:
            fields = dict(
                candidate_clock=np.asarray(new.clock[:n1]),
                candidate_obs=np.asarray(new.obs[:n1]),
                candidate_carbon=np.asarray(exits.carbon[:n1]),
                original_clock=np.asarray(ref.clock[:nz]),
                original_obs=np.asarray(ref.obs[:nz]),
                original_carbon=np.asarray(ref_exits.carbon[:nz]),
            )

            row["diagnostic_trajectory_sha256"] = package.save_npz(args.output / (arm + "-diagnostic.npz"), fields)

        row["last_leaf"] = float(exits.carbon[n1 - 1, 0]) if n1 else None

        row["peak_mib"] = peak(proc)

        r["arms"][arm] = row

        write(args.output / "run.json", r)

        print(
            args.site,
            arm,
            "ordinary",
            n0,
            oe,
            "candidate",
            n1,
            ce,
            "tail",
            row["first_tail_day"],
            "peak",
            row["peak_mib"],
            flush=True,
        )

        del old_end, old, ref_end, ref, ref_entry, ref_exits, ref_forcing, new_end, new, entry, exits, forcing

        gc.collect()

    r.update(cpu_s=process_time() - start_c, wall_s=perf_counter() - start_t, peak_mib=peak(proc), complete=True)

    write(args.output / "run.json", r)


def run_combined(args):
    """Original checked prefix, then a separately checked candidate continuation.

    A source-tail switch is possible only after reproducing the ordinary
    checkify failure and every conjunct of the precise positive-leaf boundary.
    """
    verify(free_virtual_kib() > VM_MIN_KIB, "free virtual memory >8 GiB required")
    verify(len(args.arms) == 1, "one combined verification arm per process")
    started, began = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import daily_labels
    from .compact_model import integrate as ordinary
    from .compact_run import execute, interval
    from .panel_domain import causal_day, checked_error, first_invalid

    sel = read_json(args.panel / "selection.json")
    verify(args.site in sel["groups"]["train"], "training sites only")
    args.case = args.panel / "cases" / args.site
    args.learned = False
    r = identity(args)
    raw, _ = read_case(args, ident, r)
    site, state, params, days, _, _ = raw
    arm = args.arms[0]
    p = np.asarray(params) * np.asarray(daily_labels.ARMS[arm])
    part = interval(days, int(state.clock), 0, args.days)
    r.update(
        diagnostic_only=True,
        training_usable=False,
        mode="checked original prefix and candidate tail",
        source=scripts(package.SOURCES + ("compact_run", "leaf_tail", "leaf_tail_check", "panel_domain")),
        days=len(part.end_clock),
        arm=arm,
        physical_params=p.tolist(),
        builds={},
        timings={},
    )
    args.output.mkdir(parents=True, exist_ok=False)

    def persist():
        r.update(peak_mib=peak(proc), cpu_s=process_time() - began, wall_s=perf_counter() - started)
        write(args.output / "run.json", r)

    inputs = jax.device_put((site, state, p, part))
    exe, r["builds"]["original"] = compile_checked(ordinary, *inputs)
    (_, full), oe, ot, timing = checked_call(exe, *inputs)
    r.update(original_error=oe, original_exception=ot)
    r["timings"]["original"] = timing
    verify(oe and "unsupported daily plant transition" in oe, "original plant-domain error required")
    location = first_invalid(full.carbon.valid, full.clock, int(state.clock))
    index = location["index"]
    location["year"] = r["origin"]["bundle"]["start"]["year"] + location["year_offset"]
    r["first_invalid"] = location
    bad = jax.tree.map(lambda x: np.asarray(x[index]).copy(), full)
    previous = jax.tree.map(lambda x: np.asarray(x[:index]).copy(), full)
    del exe, full
    gc.collect()
    persist()
    print("combined original rejected", args.site, arm, location, flush=True)

    verify(index > 0, "combined check requires a previously admitted prefix")
    original_segment = interval(part, int(state.clock), 0, index)
    prefix_inputs = jax.device_put((site, state, p, original_segment))
    exe, r["builds"]["checked_prefix"] = compile_checked(ordinary, *prefix_inputs)
    (end, prefix), timing = execute(exe, *prefix_inputs)
    end, prefix = jax.device_get((end, prefix))
    r["timings"]["checked_prefix"] = timing
    r["prefix_control"] = numeric_report(previous, prefix)
    verify(r["prefix_control"]["exact"], "original full and checked-prefix ordinary values differ")
    r["prefix_closure"] = audit(package.flatten(prefix), state, end, 0, r["origin"]["bundle"]["start"]["year"])[
        "closure"
    ]
    verify(int(end.clock) == location["clock"] - 48, "checked prefix continuation clock")
    del exe, previous
    gc.collect()
    persist()

    failday = jax.tree.map(lambda x: x[index], part)
    check_args = jax.device_put((site, end, p, failday))
    exe, r["builds"]["original_day"] = compile_checked(causal_day, *check_args)
    message, thrown, (original_end, info), timing = checked_error(exe, *check_args)
    r.update(isolated_error=message, isolated_exception=thrown)
    r["timings"]["original_day"] = timing
    r["isolated_control"] = numeric_report(bad, info["daily"])
    verify(
        r["isolated_control"]["exact"] and "unsupported daily plant transition" in message,
        "original isolated day differs",
    )
    predicates = {k: bool(v) for k, v in tree_fields(info["predicates"]).items()}
    failed = sorted(k for k, v in predicates.items() if not v)
    r.update(
        original_predicates=predicates,
        original_failed_predicates=failed,
        original_entry_leaf=float(info["entry"].carbon[0]),
        original_exit_leaf=float(original_end.plant.carbon[0]),
        original_gpp=float(info["daily"].carbon.gpp),
    )
    # All exact first-failure source evidence is kept before the switch.
    r["original_day_sha256"] = package.save_npz(
        args.output / "original-failing-day.npz",
        tree_fields(dict(entry_column=end, original_end=original_end, diagnostics=info, day=failday, params=p)),
    )
    persist()
    verify(failed == ["end_stock.leaf_positive", "end_stock.original"], "different original domain failure")
    verify(
        r["original_entry_leaf"] > 0.0 and 0.0 < r["original_exit_leaf"] <= 1e-8 and r["original_gpp"] == 0.0,
        "not the positive-leaf source boundary",
    )
    del exe
    gc.collect()

    tail = interval(part, int(end.clock), index, len(part.end_clock) - index)
    tail_inputs = jax.device_put((site, end, p, tail))
    exe, r["builds"]["candidate_tail"] = compile_checked(candidate_readout, *tail_inputs)
    (final, (after, entry, exits, forcing)), timing = execute(exe, *tail_inputs)
    final, after, entry, exits, forcing = jax.device_get((final, after, entry, exits, forcing))
    r["timings"]["candidate_tail"] = timing
    verify(after.carbon.valid.all(), "candidate tail failed its original checks")
    np.testing.assert_array_equal(after.clock, part.end_clock[index:])
    got = tree_fields(jax.tree.map(lambda x: x[0], after))
    want = tree_fields(info["daily"])
    original_valid = bool(want.pop("carbon.valid"))
    candidate_valid = bool(got.pop("carbon.valid"))
    verify(not original_valid and candidate_valid, "failed original and admitted candidate domain flags")
    r["switch_day"] = numeric_report(want, got)
    r["switch_day"].update(original_valid=original_valid, candidate_valid=candidate_valid)
    verify(r["switch_day"]["passed"], "candidate switch-day numeric changes exceed fixed gate")

    full = jax.tree.map(lambda a, b: np.concatenate((a, b), axis=0), prefix, after)
    r["closure"] = audit(package.flatten(full), state, final, 0, r["origin"]["bundle"]["start"]["year"])["closure"]
    r["candidate_tail_days"] = len(after.clock)
    r["last_leaf"] = float(exits.carbon[-1, 0])
    r["tail_source_daily"] = tail_series(site, entry, exits, forcing, after, p, 0, len(after.clock))
    verify(r["tail_source_daily"]["passed"], "native conditioned tail daily gate")
    r["local"] = {}
    for i in sorted({0, min(1, len(after.clock) - 1)}):
        e = jax.tree.map(lambda x: x[i], entry)
        f = jax.tree.map(lambda x: x[i], forcing)
        r["local"][str(index + i + 1)] = local(site, e, f, p, normal=False)
        np.testing.assert_allclose(
            r["local"][str(index + i + 1)]["exit_leaf"], exits.carbon[i, 0], atol=0.0, rtol=1e-12
        )
    r["diagnostic_trajectory_sha256"] = package.save_npz(
        args.output / "combined-diagnostic.npz",
        tree_fields(dict(daily=full, checked_prefix_end=end, final=final, tail_carbon=exits.carbon)),
    )
    r.update(complete=True)
    persist()
    print(
        "combined exact prefix and source tail verified",
        args.site,
        arm,
        index,
        len(after.clock),
        r["tail_source_daily"]["max_abs"],
        r["peak_mib"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    for name in ("root", "cache", "panel", "output"):
        parser.add_argument("--" + name, type=Path, required=True)

    parser.add_argument("--site", required=True)

    parser.add_argument("--days", type=int, default=2190)

    parser.add_argument("--arms", nargs="+", default=list(ARMS))

    parser.add_argument("--cpu", type=int, default=16)

    parser.add_argument("--combined", action="store_true")
    args = parser.parse_args()
    run_combined(args) if args.combined else run(args)

"""Reverse-safe PFT14 exchange with the original non-assimilating branch.

The source activity gate is evaluated before C3. Active rows execute the
unaltered compact exchange. An inactive row uses native interception, bare
soil and dew algebra with the original C3 initialization values. This
avoids evaluating undefined inactive resistances and the dry-dark electron
transport square root in the differentiated path.
"""

from pathlib import Path

import jax
import jax.numpy as jnp

from jax_orchidee.sechiba import diffuco as df

from .compact_exchange import ExchangeInputs, ExchangeResult, _grid, _pft
from .compact_exchange import exchange as original_exchange


def _activity(template, x):
    pft = {
        k: _grid(getattr(x, k))[:, None]
        for k in (
            "humrel",
            "veget",
            "veget_max",
            "lai",
            "qsintveg",
            "qsintmax",
        )
    }
    y = df.diffuco_trans_co2_activity(
        **pft,
        swdown=_grid(x.swdown),
        temp_growth=_grid(x.temp_growth),
        tphoto_min=_grid(template.parameters["tphoto_min"]),
        tphoto_max=_grid(template.parameters["tphoto_max"]),
        ok_laidev=jnp.array([False]),
    )
    return y.assimilate[0, 0]


def _inactive(template, x):
    """Apply the original after-main fields when C3 does not assimilate."""
    drag = _grid(x.q_cdrag)
    qs = df.diffuco_qsatt_explicit(temp_sol=_grid(x.temp_sol), pb=_grid(x.pb))
    pft = {
        k: _pft(getattr(x, k))
        for k in (
            "humrel",
            "veget",
            "veget_max",
            "lai",
            "qsintveg",
            "qsintmax",
        )
    }
    inter = df.diffuco_inter_explicit(
        qair=_grid(x.qair),
        qsatt=qs,
        rau=_grid(x.rau),
        u=_grid(x.u),
        v=_grid(x.v),
        q_cdrag=drag,
        q_cdrag_pft=jnp.broadcast_to(drag[:, None], (1, 2)),
        **{k: pft[k] for k in ("humrel", "veget", "qsintveg", "qsintmax")},
        rstruct=_pft(x.rstruct),
        ok_laidev=jnp.array([False, False]),
        dt_sechiba=template.dt,
        min_wind=template.min_wind,
    )
    zero = jnp.zeros((), dtype=drag.dtype)
    tr = jnp.zeros_like(inter.vbeta2)
    bare = df.diffuco_bare_cwrr_beta(_grid(x.evap_bare_lim), inter.vbeta2, tr, pft["veget_max"])
    c = df.diffuco_comb_explicit(
        **{k: pft[k] for k in ("humrel", "veget", "veget_max", "lai", "qsintmax")},
        qair=_grid(x.qair),
        temp_air=_grid(x.t2m),
        qsatt=qs,
        tot_bare_soil=_grid(x.tot_bare_soil),
        vbeta1=jnp.zeros_like(drag),
        vbeta2=inter.vbeta2,
        vbeta3=tr,
        vbeta4=bare.vbeta4,
        vbeta4_pft=bare.vbeta4_pft,
    )
    return ExchangeResult(
        valpha=c.valpha[0],
        vbeta=c.vbeta[0],
        vbeta_pft=c.vbeta_pft[0, 1],
        vbeta1=c.vbeta1[0],
        vbeta2=c.vbeta2[0, 1],
        vbeta3=c.vbeta3[0, 1],
        vbeta3pot=zero,
        vbeta4=c.vbeta4[0],
        vbeta4_pft=c.vbeta4_pft[0, 1],
        vbeta5=zero,
        humrel=c.humrel[0, 1],
        gpp=zero,
        gsmean=zero,
        rveget=jnp.asarray(df.UNDEF_SECHIBA, dtype=drag.dtype),
        rstruct=jnp.asarray(template.parameters["rstruct_const"], dtype=drag.dtype),
        cimean=jnp.asarray(x.ca, dtype=drag.dtype),
        gstot_m_per_s=zero,
        gstop_m_per_s=zero,
        cresist=zero,
        leaf_ci=jnp.full_like(template.parameters["lai_light"].laitab[:-1], x.ca),
        vbeta23=inter.vbeta23[0, 1],
        qsatt_surface=qs[0],
        assimilate=jnp.asarray(False),
    )


def _active_operands(template, x, active):
    """Keep dormant lanes of a batched cond numerically defined.

    vmap lowers a conditional with per-point predicates to selection between
    both expressions. These finite, well-lit PFT14 working values are used
    solely by the unselected C3 expression when the true row is inactive.
    The returned inactive state and its derivatives always use the true row.
    """
    p = template.parameters
    growth = (p["tphoto_min"] + p["tphoto_max"]) / 2
    safe = ExchangeInputs(
        swdown=500.0,
        qair=0.012,
        qsurf=0.014,
        t2m=298.0,
        temp_growth=growth,
        pb=1005.0,
        u=1.0,
        v=0.5,
        temp_sol=299.0,
        ca=375.0,
        vcmax=40.0,
        arjv=2.45,
        control_salinity=1.0,
        control_inudate=1.0,
        humrel=0.7,
        veget=0.75,
        veget_max=1.0,
        lai=1.5,
        qsintveg=0.03,
        qsintmax=0.2,
        rstruct=p["rstruct_const"],
        evap_bare_lim=0.1,
        q_cdrag=0.012,
        rau=1.17,
        tot_bare_soil=0.25,
    )
    return jax.tree.map(lambda value, dormant: jnp.where(active, value, dormant), x, safe)


def exchange(template, x):
    """Same scalar interface and forward fields as compact_exchange.exchange.

    This owner covers the natural, single active PFT14 configuration. Exact
    calm is supplied as the source's minimum wind to two consumers that
    immediately apply that same floor. This keeps their values at exact calm
    and gives zero local sensitivity to the wind components there.
    """
    calm = (x.u == 0.0) & (x.v == 0.0)
    x = x._replace(u=jnp.where(calm, template.min_wind, x.u))
    active = _activity(template, x)
    protected = _active_operands(template, x, active)
    return jax.lax.cond(
        active,
        lambda operands: original_exchange(template, operands[0]),
        lambda operands: _inactive(template, operands[1]),
        (protected, x),
    )


def _numeric(result):
    """Flatten all continuous observations; the activity flag is discrete."""
    return jnp.concatenate([jnp.ravel(value) for value in result[:-1]])


def _boundary_rows(path):
    import numpy as np

    from .delivery_capture import verify
    from .live_summary import hash_file, read_json

    info = read_json(path / "run.json")
    verify(info["verified"] == 2 and hash_file(path / "boundary.npz") == info["boundary"], "boundary receipt")
    mapping = {k: k for k in ExchangeInputs._fields}
    mapping.update(t2m="temp_air", humrel="humrel_in", rstruct="rstruct_in")
    with np.load(path / "boundary.npz", allow_pickle=False) as z:
        rows = np.stack([z["exchange__" + mapping[k]].ravel() for k in ExchangeInputs._fields], axis=1)
        clock = z["istp"].ravel()
        active = z["exchange__assimilate"].ravel()
    verify(rows.shape == (96, len(ExchangeInputs._fields)) and np.isfinite(rows).all(), "boundary rows")
    np.testing.assert_array_equal(clock, np.arange(info["initial_clock"] + 1, info["initial_clock"] + 97))
    return rows, clock, active, info


def _dry_rows(base):
    """Sample first, middle and last actual zero-supply/dark rows, with no replay."""
    import numpy as np

    from .delivery_capture import verify
    from .live_summary import hash_file, read_json

    folder = base / "annual_horizon_20261219" / "109-boundary"
    info = read_json(folder / "run.json")
    verify(hash_file(folder / "stages.npz") == info["frames"], "annual stage digest")
    names = {k: k for k in ExchangeInputs._fields if k not in ("u", "v", "tot_bare_soil")}
    names.update(
        temp_sol="surface_temp",
        qsintveg="store_in",
        qsintmax="capacity",
        rstruct="resistance",
        evap_bare_lim="limit",
        q_cdrag="drag",
        rau="rho",
    )
    with np.load(folder / "stages.npz", allow_pickle=False) as z:
        f = {k: z[name].ravel() for k, name in names.items()}
        f.update(
            u=z["wspeed"].ravel(),
            v=np.zeros_like(z["wspeed"].ravel()),
            tot_bare_soil=1.0 - z["veget"].ravel(),
            istp=z["istp"].ravel(),
        )
    groups = {
        "dry_dark": (f["humrel"] == 0) & (f["swdown"] == 0),
        "dry_light": (f["humrel"] == 0) & (f["swdown"] > 1e-8),
        "dark_supply": (f["humrel"] > 1e-8) & (f["swdown"] == 0),
    }
    indices = {}
    for name, mask in groups.items():
        ids = np.flatnonzero(mask)
        verify(ids.size > 0, name)
        indices[name] = dict(full_count=int(ids.size), selected=ids[[0, ids.size // 2, -1]].tolist())
    selection = np.array([i for row in indices.values() for i in row["selected"]])
    rows = np.stack([f[k][selection] for k in ExchangeInputs._fields], axis=1)
    return rows, f["istp"][selection], indices, info["frames"]


def validate(root, output, cpu, proc):
    """Read verified artifacts only; compare exchange outputs and reverse-mode."""
    import json
    import subprocess
    import sys

    import numpy as np

    from .compact_exchange import template_from_run_def
    from .delivery_capture import verify
    from .live_summary import hash_file

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled and proc.cpu_affinity() == [cpu], "CPU x64")
    base = root / "outputs/research/monthly_coarse_graining"

    def function(t, row):
        return _numeric(exchange(t, ExchangeInputs(*row)))

    original = jax.jit(original_exchange)
    safe = jax.jit(exchange)
    jac = jax.jit(jax.jacrev(function, argnums=1))

    def batch_loss(t, matrix):
        return jax.vmap(function, in_axes=(None, 0))(t, matrix).sum()

    batch_grad = jax.jit(jax.grad(batch_loss, argnums=1))
    batch_safe = jax.jit(jax.vmap(exchange, in_axes=(None, 0)))
    batch_original = jax.jit(jax.vmap(original_exchange, in_axes=(None, 0)))

    def compare(t, rows, *, batched):
        gradient, exact = [], True
        for row in rows:
            x = ExchangeInputs(*jnp.asarray(row))
            a, b = original(t, x), safe(t, x)
            jax.tree.map(np.testing.assert_array_equal, a, b)
            g = np.asarray(jac(t, jnp.asarray(row)))
            verify(np.isfinite(g).all(), "non-finite safe reverse")
            gradient.append(g.sum(axis=0))
        ret = dict(
            rows=len(rows),
            scalar_forward_exact=exact,
            scalar_nonfinite=0,
            numeric_outputs=int(jac(t, jnp.asarray(rows[0])).shape[0]),
            inputs=ExchangeInputs._fields,
        )
        if batched:
            # Both captures are 96 rows; compile one small, mixed batch shape.
            errors = {}
            max_grad_gap = 0.0
            for i in range(0, len(rows), 8):
                m = jnp.asarray(rows[i : i + 8])
                xs = ExchangeInputs(*m.T)
                a, b = batch_original(t, xs), batch_safe(t, xs)
                for key in ExchangeResult._fields:
                    va, vb = np.asarray(getattr(a, key)), np.asarray(getattr(b, key))
                    if key == "assimilate":
                        np.testing.assert_array_equal(va, vb)
                    else:
                        np.testing.assert_allclose(va, vb, atol=1e-12, rtol=1e-13)
                        errors[key] = max(errors.get(key, 0.0), float(np.max(np.abs(va - vb))))
                g = np.asarray(batch_grad(t, m))
                verify(np.isfinite(g).all(), "non-finite safe batched reverse")
                scalar = np.asarray(gradient[i : i + len(m)])
                np.testing.assert_allclose(g, scalar, atol=2e-9, rtol=1e-10)
                max_grad_gap = max(max_grad_gap, float(np.max(np.abs(g - scalar))))
            ret.update(vmap_forward_max_abs=errors, vmap_nonfinite=0, vmap_scalar_gradient_max_abs=max_grad_gap)
        verify(proc.memory_info().peak_wset < 2 * 2**30, "2 GiB validation boundary")
        return ret

    results = {}
    for site in ("109", "359"):
        path = base / "compact_20261219" / "frames-v2" / site
        rows, clock, active, info = _boundary_rows(path)
        bundle = base / "roll_20261219" / "bundles" / f"{site}-control"
        deck = bundle / "used_run.def"
        verify(hash_file(deck) == info["deck_sha256"], "deck")
        t = template_from_run_def(deck)
        results[site] = dict(
            **compare(t, rows, batched=True),
            boundary=info["boundary"],
            deck=info["deck_sha256"],
            istp=[int(clock[0]), int(clock[-1])],
            active=int(active.sum()),
            inactive=int((~active).sum()),
        )
        if site == "109":
            dry, dry_clock, groups, digest = _dry_rows(base)
            results["109_dry_sample"] = dict(
                **compare(t, dry, batched=False), stage=digest, istp=dry_clock.tolist(), groups=groups
            )
            sunny = rows[np.flatnonzero(active)[0]]
            variants = [
                {"swdown": 0.0, "humrel": 0.0},
                {"swdown": 0.0, "vcmax": 0.0},
                {"vcmax": 0.0},
                {"lai": 0.0, "veget": 0.0, "qsintmax": 0.0, "qsintveg": 0.0},
                {"u": 0.0, "v": 0.0},
                {"qair": 0.03, "temp_sol": 285.0},
            ]
            corners = np.array([ExchangeInputs(*sunny)._replace(**mods) for mods in variants])
            results["zero_corners"] = dict(**compare(t, corners, batched=False), changes=variants)
    report = dict(
        python=sys.executable,
        jax=jax.__version__,
        cpu=proc.cpu_affinity(),
        x64=jax.config.x64_enabled,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_sha256=hash_file(Path(__file__)),
        original_sha256=hash_file(Path(__file__).with_name("compact_exchange.py")),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        results=results,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report


if __name__ == "__main__":
    import argparse

    from .paired_cost import pin

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=22)
    args = parser.parse_args()
    validate(args.root, args.output, args.cpu, pin(args.cpu))

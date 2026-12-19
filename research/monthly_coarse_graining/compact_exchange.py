"""Source-backed single-landpoint, single-PFT14 DIFFUCO exchange.

Inputs are current half-hour atmospheric fields and entry physical/plant state.
The source C3, interception limiter, bare-soil cap, and dew combination are
called in their native order. The inactive bare PFT slot is retained so the
original indexing/combination rules apply. Snow and floodplain evaporation
are excluded by the compact column's unfrozen, no-floodplain domain.
"""

from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp

from jax_orchidee.driver.init import parse_run_def, parse_run_def_float
from jax_orchidee.sechiba import diffuco as df
from jax_orchidee.sechiba.enerbil import sechiba_air_density_from_pb_temp_air


class ExchangeTemplate(NamedTuple):
    parameters: dict
    dt: float
    min_wind: float


class ExchangeInputs(NamedTuple):
    swdown: object
    qair: object
    qsurf: object
    t2m: object
    temp_growth: object
    pb: object
    u: object
    v: object
    temp_sol: object
    ca: object
    vcmax: object
    arjv: object
    control_salinity: object
    control_inudate: object
    humrel: object
    veget: object
    veget_max: object
    lai: object
    qsintveg: object
    qsintmax: object
    rstruct: object
    evap_bare_lim: object
    q_cdrag: object
    rau: object
    tot_bare_soil: object


class ExchangeResult(NamedTuple):
    valpha: object
    vbeta: object
    vbeta_pft: object
    vbeta1: object
    vbeta2: object
    vbeta3: object
    vbeta3pot: object
    vbeta4: object
    vbeta4_pft: object
    vbeta5: object
    humrel: object
    gpp: object
    gsmean: object
    rveget: object
    rstruct: object
    cimean: object
    gstot_m_per_s: object
    gstop_m_per_s: object
    cresist: object
    leaf_ci: object
    vbeta23: object
    qsatt_surface: object
    assimilate: object


class AeroInputs(NamedTuple):
    u: object
    v: object
    zlev: object
    zlevuv: object
    z0m: object
    z0h: object
    roughheight: object
    temp_sol: object
    t2m: object
    pb: object
    qsurf: object
    qair: object
    wind_z0: object = None  # Driver height-conversion roughness, normally z0m.


class AeroResult(NamedTuple):
    u: object
    v: object
    speed: object
    q_cdrag: object
    q_cdrag_pft: object
    raero: object
    rau: object


def template_from_run_def(path_or_mapping):
    """Build the 20-level C3 optical table and effective parameters from run.def."""
    from collections.abc import Mapping

    values = dict(path_or_mapping) if isinstance(path_or_mapping, Mapping) else parse_run_def(path_or_mapping)
    parameters = df.pft14_trans_co2_parameter_inputs_from_run_def(values)
    dt = parse_run_def_float(values, "DT_SECHIBA")
    min_wind = parse_run_def_float(values, "MIN_WIND")
    if parameters["ok_laidev"] or dt != 1800 or min_wind <= 0:
        raise ValueError("compact exchange requires natural PFT14, 1800 s step, positive minimum wind")
    # ARJV is dynamic so a parameter perturbation can enter the same kernel.
    parameters.pop("arjv")
    return ExchangeTemplate(parameters, dt, min_wind)


def _grid(value):
    return jnp.asarray(value, dtype=jnp.float64).reshape(1)


def _pft(value):
    """Pad the inactive bare PFT slot. Active PFT14 is compact column 1."""
    x = _grid(value)
    return jnp.stack((jnp.zeros_like(x), x), axis=1)


def exchange(template, x):
    """Native DIFFUCO conditionally on scalar PFT14 and live aero/meteorology.

    DIFFUCO source provenance: diffuco.f90, diffuco_main 644–710,
    diffuco_inter 1426–1553, diffuco_trans_co2 2266–2969, diffuco_bare
    1670–1685 and diffuco_comb 3070–3267. GPP is the native area-weighted
    g C/m² per half hour. The beta fields are grid or PFT14 scalar values,
    and leaf_ci retains the source canopy's 20 entries.
    """
    u, v, drag = (_grid(value) for value in (x.u, x.v, x.q_cdrag))
    qs = df.diffuco_qsatt_explicit(temp_sol=_grid(x.temp_sol), pb=_grid(x.pb))
    args = dict(
        template.parameters,
        **{
            k: _grid(getattr(x, k))
            for k in (
                "swdown",
                "qsurf",
                "t2m",
                "pb",
                "temp_growth",
                "ca",
                "vcmax",
                "control_salinity",
                "control_inudate",
            )
        },
        arjv=x.arjv,
        wind=jnp.sqrt(u * u + v * v),
    )
    chain = df.diffuco_pft14_c3_chain_with_inter_explicit(
        pft_index=1,
        trans_co2_inputs=args,
        qair=_grid(x.qair),
        qsatt=qs,
        temp_air=_grid(x.t2m),
        rau=_grid(x.rau),
        u=u,
        v=v,
        q_cdrag=drag,
        q_cdrag_pft=jnp.broadcast_to(drag[:, None], (1, 2)),
        humrel=_pft(x.humrel),
        veget=_pft(x.veget),
        veget_max=_pft(x.veget_max),
        lai=_pft(x.lai),
        qsintveg=_pft(x.qsintveg),
        qsintmax=_pft(x.qsintmax),
        rstruct=_pft(x.rstruct),
        ok_laidev=jnp.array([False, False]),
        tot_bare_soil=_grid(x.tot_bare_soil),
        evap_bare_lim=_grid(x.evap_bare_lim),
        vbeta1=jnp.zeros_like(drag),
        vbeta3_background=jnp.zeros((1, 2), dtype=drag.dtype),
        dt_sechiba=template.dt,
        min_wind=template.min_wind,
    )
    trans, c = chain.trans_co2, chain.closure.comb
    g = trans.output
    return ExchangeResult(
        valpha=c.valpha[0],
        vbeta=c.vbeta[0],
        vbeta_pft=c.vbeta_pft[0, 1],
        vbeta1=c.vbeta1[0],
        vbeta2=c.vbeta2[0, 1],
        vbeta3=c.vbeta3[0, 1],
        vbeta3pot=chain.closure.vbeta3pot[0, 1],
        vbeta4=c.vbeta4[0],
        vbeta4_pft=c.vbeta4_pft[0, 1],
        vbeta5=jnp.zeros_like(c.vbeta[0]),
        humrel=c.humrel[0, 1],
        gpp=g.gpp[0, 0],
        gsmean=g.gsmean[0, 0],
        rveget=g.rveget[0, 0],
        rstruct=g.rstruct[0, 0],
        cimean=g.cimean[0, 0],
        gstot_m_per_s=g.gstot_m_per_s[0, 0],
        gstop_m_per_s=g.gstop_m_per_s[0, 0],
        cresist=g.cresist[0, 0],
        leaf_ci=trans.canopy.leaf_ci[0],
        vbeta23=chain.inter.vbeta23[0, 1],
        qsatt_surface=qs[0],
        assimilate=trans.activity.assimilate[0, 0],
    )


def aerodynamics(template, x):
    """Apply DIM2 wind lowering, native Louis drag, and original air density.

    Source: dim2_driver.f90 1011–1020,1144–1180; diffuco.f90
    diffuco_main 629–641 and diffuco_aero 940–1144; sechiba.f90,
    sechiba_var_init 3069–3092. The caller supplies both roughness lengths,
    displacement height, and atmospheric observation heights.
    """
    # The source applies the log correction separately to both raw components.
    z0 = x.z0m if x.wind_z0 is None else x.wind_z0
    ratio_num, ratio_den = jnp.log(x.zlev / z0), jnp.log(x.zlevuv / z0)
    u, v = (_grid(w * ratio_num / ratio_den) for w in (x.u, x.v))
    d = df.diffuco_aero_explicit(
        u=u,
        v=v,
        zlev=_grid(x.zlev),
        z0h=_grid(x.z0h),
        z0m=_grid(x.z0m),
        roughheight=_grid(x.roughheight),
        roughheight_pft=_pft(x.roughheight),
        temp_sol=_grid(x.temp_sol),
        temp_sol_pft=_pft(x.temp_sol),
        temp_air=_grid(x.t2m),
        qsurf=_grid(x.qsurf),
        qair=_grid(x.qair),
        snow=jnp.zeros_like(u),
        ok_laidev=jnp.array([False, False]),
        min_wind=template.min_wind,
    )
    rau = sechiba_air_density_from_pb_temp_air(_grid(x.pb), _grid(x.t2m))[0]
    return AeroResult(
        u[0],
        v[0],
        jnp.maximum(template.min_wind, d.speed[0]),
        d.q_cdrag[0],
        d.q_cdrag_pft[0, 1],
        d.raero[0],
        rau,
    )


def _errors(got, expected):
    import numpy as np

    a, b = np.asarray(got), np.asarray(expected)
    error = a - b
    scale = np.linalg.norm(b)
    return dict(
        max_abs=float(np.max(abs(error))),
        mae=float(np.mean(abs(error))),
        relative_l2=float(np.linalg.norm(error) / scale) if scale else None,
    )


def _tangent(template, x):
    import jax

    def fields(vc):
        y = exchange(template, x._replace(vcmax=vc))
        return jnp.stack((y.gpp, y.rstruct, y.vbeta3))

    return jax.jvp(fields, (x.vcmax,), (jnp.ones_like(x.vcmax),))


def stage_validation(template, path, call, tangent):
    """Verify original exchange conditional on recorded half-hour inlet state."""
    import numpy as np

    from .delivery_capture import verify

    keys = (
        "swdown",
        "qair",
        "qsurf",
        "t2m",
        "temp_growth",
        "pb",
        "wspeed",
        "surface_temp",
        "ca",
        "vcmax",
        "arjv",
        "control_salinity",
        "control_inudate",
        "humrel",
        "veget",
        "veget_max",
        "lai",
        "store_in",
        "capacity",
        "resistance",
        "limit",
        "drag",
        "rho",
        "qsat_new",
        "gpp",
        "wet",
        "bare",
        "transpir",
        "istp",
    )
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].ravel() for k in keys}
        verify(len(z.files) == 116, "stage fields")
        verify(np.all(z["frozen"] == 0) and np.all(z["precip_snow"] == 0), "snow-free stage")
    n = len(data["istp"])
    np.testing.assert_array_equal(data["istp"], np.arange(data["istp"][0], data["istp"][0] + n))
    np.testing.assert_array_equal(data["veget_max"], 1.0)
    verify(all(np.isfinite(v).all() for v in data.values()), "finite source stages")

    def inlet(i):
        f = {k: np.float64(v[i]) for k, v in data.items()}
        return ExchangeInputs(
            f["swdown"],
            f["qair"],
            f["qsurf"],
            f["t2m"],
            f["temp_growth"],
            f["pb"],
            f["wspeed"],
            np.float64(0),
            f["surface_temp"],
            f["ca"],
            f["vcmax"],
            f["arjv"],
            f["control_salinity"],
            f["control_inudate"],
            f["humrel"],
            f["veget"],
            f["veget_max"],
            f["lai"],
            f["store_in"],
            f["capacity"],
            f["resistance"],
            f["limit"],
            f["drag"],
            f["rho"],
            1.0 - f["veget"],
        )

    # For every site include its first two days, an even seasonal sample,
    # positive and zero soil supply, all observed high-GPP and wet extrema.
    indices = np.unique(
        np.r_[
            0 : min(96, n - 1),
            np.linspace(0, n - 2, min(128, n - 1), dtype=int),
            [data[k][:-1].argmax() for k in ("gpp", "wet", "bare", "transpir", "lai", "store_in")],
            [data[k][:-1].argmin() for k in ("gpp", "humrel", "wet", "bare", "transpir")],
        ]
    )
    report = {}
    outputs = [call(template, inlet(int(i))) for i in indices]
    read = {k: np.asarray([getattr(y, k) for y in outputs]) for k in ExchangeResult._fields}
    verify(all(np.isfinite(v).all() for v in read.values()), "finite exchange")
    report["gpp"] = _errors(read["gpp"], data["gpp"][indices])
    report["rstruct_next"] = _errors(read["rstruct"], data["resistance"][indices + 1])
    np.testing.assert_allclose(read["gpp"], data["gpp"][indices], rtol=0, atol=1e-10)
    np.testing.assert_allclose(read["rstruct"], data["resistance"][indices + 1], rtol=1e-10, atol=1e-8)

    # enerbil_evapveg, lines 1768–1781 and 1807–1833, with known energy solution.
    difference = data["qsat_new"][indices] - data["qair"][indices]
    exchange_rate = template.dt * data["rho"][indices] * data["wspeed"][indices] * data["drag"][indices] * difference
    bare = (1 - read["vbeta1"]) * (1 - read["vbeta5"]) * read["vbeta4"] * exchange_rate
    wet_rate = (1 - read["vbeta1"]) * exchange_rate
    for k, values in (("bare", bare), ("wet", wet_rate * read["vbeta2"]), ("transpir", wet_rate * read["vbeta3"])):
        report[k] = _errors(values, data[k][indices])
        np.testing.assert_allclose(values, data[k][indices], rtol=0, atol=1e-10)

    density = np.asarray(sechiba_air_density_from_pb_temp_air(data["pb"], data["t2m"]))
    report["rho"] = _errors(density, data["rho"])
    np.testing.assert_allclose(density, data["rho"], rtol=0, atol=1e-12)

    # Largest observed GPP selects a well-lit active point, away from the
    # exact dormancy gate; compare AD of GPP, resistance and transpiration
    # beta at fixed physical inputs with two ordinary central differences.
    i = int(data["gpp"].argmax())
    x = inlet(i)
    value, grad = (np.asarray(v) for v in tangent(template, x))
    verify(np.isfinite(grad).all() and float(x.vcmax) > 0, "finite vcmax tangent")
    fd = {}
    for rel in (1e-3, 1e-4):
        delta = rel * float(x.vcmax)
        y0, y1 = (call(template, x._replace(vcmax=x.vcmax + sign * delta)) for sign in (-1, 1))
        approx = np.array([(getattr(y1, k) - getattr(y0, k)) / (2 * delta) for k in ("gpp", "rstruct", "vbeta3")])
        fd[str(rel)] = dict(value=approx.tolist(), error=(approx - grad).tolist(), **_errors(approx, grad))
    report["samples"] = dict(
        steps=int(len(indices)),
        total_steps=n,
        istp=data["istp"][indices].tolist(),
        active_gpp=int((data["gpp"][indices] > 0).sum()),
        zero_gpp=int((data["gpp"][indices] == 0).sum()),
        wet_dew=int((data["wet"][indices] < 0).sum()),
        water_gate_closed=int((data["humrel"][indices] <= 1e-8).sum()),
    )
    report["vcmax_jvp"] = dict(
        istp=int(data["istp"][i]),
        effective_vcmax=float(x.vcmax),
        fields=["gpp", "rstruct", "vbeta3"],
        output=value.tolist(),
        derivative=grad.tolist(),
        finite_difference=fd,
    )
    return report


def boundary_validation(template, path, call, aero_call):
    """Compare each direct DIFFUCO output and native drag to verified readbacks."""
    import numpy as np

    from .delivery_capture import verify

    mapping = {k: k for k in ExchangeInputs._fields}
    mapping.update(t2m="temp_air", humrel="humrel_in", rstruct="rstruct_in")
    with np.load(path, allow_pickle=False) as z:
        steps = z["istp"].size
        clock = z["istp"].ravel()
        np.testing.assert_array_equal(clock, np.arange(clock[0], clock[0] + steps))
        e = {k[len("exchange__") :]: z[k] for k in z.files if k.startswith("exchange__")}
        e = {k: f.reshape((steps, *f.shape[2:])) for k, f in e.items()}
        forcing = {k: z["forcing__" + k].ravel() for k in ("u", "v", "zlev", "zlevuv")}
        wspeed = z["wspeed"].ravel()
    verify(all(np.isfinite(v).all() for v in e.values()), "finite exchange boundary")
    verify(all(np.all(e[k] == 0) for k in ("snow", "flood_frac", "totfrac_nobio", "vbeta5")), "active column domain")
    np.testing.assert_array_equal(e["veget_max"], 1.0)
    np.testing.assert_array_equal(e["zlev"], forcing["zlev"])
    result, aero, coupled = [], [], []
    for i in range(steps):
        x = ExchangeInputs(*(np.float64(e[mapping[k]][i]) for k in ExchangeInputs._fields))
        ai = AeroInputs(
            *(np.float64(forcing[k][i]) for k in ("u", "v", "zlev", "zlevuv")),
            *(
                np.float64(e[k][i])
                for k in ("z0m", "z0h", "roughheight", "temp_sol", "temp_air", "pb", "qsurf", "qair", "wind_z0")
            ),
        )
        a = aero_call(template, ai)
        aero.append(a)
        result.append(call(template, x))
        coupled.append(call(template, x._replace(u=a.u, v=a.v, q_cdrag=a.q_cdrag, rau=a.rau)))
    checks = {}
    for label, records in (("conditional", result), ("recomputed_aero", coupled)):
        fields = {}
        for name in ExchangeResult._fields:
            observed = np.asarray([getattr(v, name) for v in records])
            expected = e[name]
            if name == "assimilate":
                np.testing.assert_array_equal(observed, expected)
                fields[name] = dict(mismatches=0)
            else:
                fields[name] = _errors(observed, expected)
                np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-9, err_msg=f"{label} {name}")
        checks[label] = fields
    checks["aerodynamics"] = {}
    for name in AeroResult._fields:
        observed = np.asarray([getattr(a, name) for a in aero])
        expected = wspeed if name == "speed" else e[name]
        checks["aerodynamics"][name] = _errors(observed, expected)
        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=1e-11, err_msg=name)
    checks["steps"] = steps
    checks["istp"] = [int(clock[0]), int(clock[-1])]
    return checks


def run(args, proc):
    import json
    import subprocess
    import sys

    import jax
    import numpy as np

    import jax_orchidee

    from .delivery_capture import verify
    from .live_summary import hash_file, read_json

    verify(proc.cpu_affinity() == [args.cpu] and jax.config.x64_enabled and jax.default_backend() == "cpu", "CPU x64")
    base = args.root / "outputs/research/monthly_coarse_graining"
    paths = {"109": "annual_horizon_20261219/109-boundary", "359": "stages_20261218/359-boundary"}
    physics = subprocess.check_output(["git", "rev-parse", "HEAD:jax_orchidee"], text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    call, tangent = jax.jit(exchange), jax.jit(_tangent)
    aero_call = jax.jit(aerodynamics) if args.boundary_only else None
    result = {}
    for site in args.sites:
        relative = paths[site]
        directory = base / relative
        stage = read_json(directory / "run.json")
        bundle = base / f"roll_20261219/bundles/{site}-control"
        manifest = read_json(bundle / "manifest.json")
        deck = bundle / "used_run.def"
        stage_path = directory / "stages.npz"
        verify(manifest["mode"] == "control" and manifest["site_code"] == site, "control bundle")
        verify(hash_file(deck) == manifest["deck"] == stage["deck_sha256"], "effective deck digest")
        verify(
            hash_file(bundle / "start.pkl") == manifest["start"]["checkpoint_sha256"] == stage["checkpoint_sha256"],
            "restart digest",
        )
        verify(hash_file(args.root / "configs/orchidee_man_250919.yaml") == manifest["config"], "config digest")
        verify(
            manifest["physics"] == stage["physics"] == physics
            and manifest["package"] == stage["runtime"]["source_sha256"],
            "physical source",
        )
        verify(
            manifest["start"]["forcing_sha256"] == stage["forcing_sha256"]
            and manifest["start"]["initial_clock"] == stage["initial_clock"],
            "source forcing/clock",
        )
        verify(hash_file(stage_path) == stage["frames"], "stage digest")
        template = template_from_run_def(deck)
        if args.boundary_only:
            boundary_dir = args.boundary_dir or (base / "compact_20261219" / "frames-v2")
            boundary = boundary_dir / site
            bm = read_json(boundary / "run.json")
            boundary_path = boundary / "boundary.npz"
            verify(
                hash_file(boundary_path) == bm["boundary"] and hash_file(boundary / "days.jsonl") == bm["daily"],
                "boundary digests",
            )
            original = base / "stages_20261218" / f"{site}-boundary"
            if bm["control"] == hash_file(directory / "run.json"):
                original = directory
            om = read_json(original / "run.json")
            verify(
                hash_file(original / "run.json") == bm["control"]
                and hash_file(original / "stages.npz") == om["frames"]
                and hash_file(original / "days.jsonl") == om["daily"],
                "original capture lineage",
            )
            verify(
                (boundary / "days.jsonl").read_bytes().splitlines()
                == (original / "days.jsonl").read_bytes().splitlines()[: bm["verified"]],
                "zero-change daily ledger",
            )
            verify(
                bm["verified"] == 2
                and bm["deck_sha256"] == manifest["deck"]
                and bm["checkpoint_sha256"] == stage["checkpoint_sha256"]
                and bm["forcing_sha256"] == stage["forcing_sha256"]
                and bm["initial_clock"] == stage["initial_clock"]
                and bm["physics"] == physics,
                "verified boundary lineage",
            )
            checks = boundary_validation(template, boundary_path, call, aero_call)
            verify(checks["steps"] == bm["verified"] * 48, "verified boundary duration")
            checks["capture_manifest"] = hash_file(boundary / "run.json")
            checks["capture_sha256"] = bm["boundary"]
        else:
            checks = stage_validation(template, stage_path, call, tangent)
        result[site] = dict(
            bundle=hash_file(bundle / "manifest.json"),
            deck=manifest["deck"],
            restart=manifest["start"]["checkpoint_sha256"],
            stage_manifest=hash_file(directory / "run.json"),
            stage=stage["frames"],
            checks=checks,
        )
        verify(proc.memory_info().peak_wset < 1.4 * 2**30, "1.4 GiB boundary")
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(
        command=sys.argv,
        head=head,
        physics=physics,
        script_sha256=hash_file(Path(__file__)),
        python=sys.executable,
        module=jax_orchidee.__file__,
        jax=jax.__version__,
        numpy=np.__version__,
        cpu=proc.cpu_affinity(),
        x64=jax.config.x64_enabled,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        sites=result,
    )
    (args.output / ("boundary.json" if args.boundary_only else "stage.json")).write_text(
        json.dumps(receipt, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    from .paired_cost import pin

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=22)
    parser.add_argument("--sites", nargs="+", choices=("109", "359"), default=("109", "359"))
    parser.add_argument("--boundary-only", action="store_true")
    parser.add_argument("--boundary-dir", type=Path)
    args = parser.parse_args()
    run(args, pin(args.cpu))

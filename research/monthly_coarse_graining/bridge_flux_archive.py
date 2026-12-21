"""B14a: independently reconstruct effective half-hour nodal fluxes from the training archives."""

import argparse
import csv
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, process_time
from typing import NamedTuple

import psutil

ENV = dict(
    PJRT_NPROC="1",
    JAX_PLATFORMS="cpu",
    JAX_ENABLE_X64="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli = options()
    os.environ.update(ENV)
    psutil.Process().cpu_affinity([cli.cpu])


# ruff: noqa: E402
import numpy as np

from . import bridge_conductance_cache as conductance
from . import bridge_nodes_archive as nodes
from . import bridge_soil_archive as soil
from . import bridge_water_balance as water
from . import daily_labels, root_replay
from .compact_audit import read_json, sha
from .delivery_capture import verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

BASE = soil.BASE.parent / "flux"
PLAN = Path(__file__).with_name("BRIDGE_FLUX_PROTOCOL.md")
PROTOCOL = "e266cab46f8499d76c3f6d73d5ad8168320afcb76c1042319e61ccf6eb43255c"
SOURCES = tuple(
    dict.fromkeys((*nodes.SOURCES, *conductance.SOURCES, *water.SOURCES, "flux_replay", "bridge_flux_archive"))
)
ARMS = soil.ARMS
DAYS = soil.DAYS
CLOCK = soil.CLOCK
WINDOWS = dict(early=slice(None, soil.TRAIN_DAYS), late=slice(soil.TRAIN_DAYS, None))
B8_KEYS = ("initial_mc", "initial_h", "reset", "roots", "h", "growth", "profile", "mc")
GATE = 1e-8
ATOL = 1e-8
PCENT = 0.8
MCR = 0.057
CONTINUOUS = (
    "roots",
    "us",
    "h",
    "old_h",
    "growth",
    "q_inverse",
    "mc_inverse",
    "uptake",
    "daily_n",
    "initial_us_h",
    "year_first_h",
    "day_enter_us",
    "year_enter_us",
    "day_first_u",
    "year_first_u",
)
SWITCHES = (
    "root_support",
    "us_support",
    "h_gate",
    "uptake_gate",
    "growth_support",
    "first_us_support",
    "dry_u_nonzero",
    "daily_n_over",
    "day_enter_support",
    "day_first_gate",
)


class Flux(NamedTuple):
    u: np.ndarray  # signed root uptake [days,48,11], mm per source interval
    q: np.ndarray  # effective layer net change excluding root uptake, same shape
    n: np.ndarray  # effective column net input [days,48]
    f: np.ndarray  # effective faces [days,48,10], no lower-face term
    roots: np.ndarray  # [days,11] replayed day-end root weights
    us: np.ndarray  # [days,48,11] replayed step-end available uptake components
    h: np.ndarray  # [days,48] step-end root water availability
    growth: np.ndarray  # [days,48] step-end growth water
    old_h: np.ndarray  # [days,48] actual reconstructed step-entry sum of us
    gate: np.ndarray  # [days,48] the strict root-uptake gate


def entering(initial, after):
    """Shift a [day,48,...] source series, carrying the real restart and crossing every day seam."""
    result = np.empty_like(after)
    result[0, 0] = initial
    result[:, 1:] = after[:, :-1]
    result[1:, 0] = after[:-1, -1]
    return result


def root_steps(profile, restart_roots, annual_roots, daily_roots, annual):
    """Independent NumPy half-hour root scan, vectorized over known *physical* daily boundaries.

    The original day-end root state is the next day's entering root state, except at
    an annual reset. Every replayed daily boundary is independently checked by Reader.
    A new model would supply its own preceding-day root state instead.
    """
    n = len(profile)
    roots = np.where(annual[:, None], annual_roots, np.vstack((restart_roots, daily_roots[:-1])))
    us = np.empty_like(profile)
    h, growth = np.empty((n, 48)), np.empty((n, 48))
    for step in range(48):
        moisture = profile[:, step]
        stress = np.clip(moisture / PCENT, 0.0, 1.0)
        stress[:, 0] = 0.0
        candidate = np.where(roots != 0.0, stress, 0.0)
        total = candidate.sum(axis=-1, keepdims=True)
        positive = total > 0.0
        roots = np.where(positive, candidate / np.where(positive, total, 1.0), roots)
        us[:, step] = roots * stress
        h[:, step] = us[:, step].sum(axis=-1)
        growth[:, step] = (roots * moisture).sum(axis=-1)
    return roots, us, h, growth


def faces_to_q(n, f):
    """Fixed coordinate transform; top face N, bottom face zero."""
    faces = np.concatenate((n[..., None], f, np.zeros_like(n[..., None])), axis=-1)
    return faces[..., :-1] - faces[..., 1:]


def reconstruct(
    thickness, initial_mc, initial_us, restart_roots, annual_roots, mc, profile, daily_roots, annual, transpir
):
    """Pure NumPy reconstruction for exactly one site/arm on any nonempty sequence of complete days.

    The wet diagnostic and mc are step-end observations. The signed transpiration
    belongs to the current exchange. The source's annual reset only changes root
    weights, *not* the previous step's us used for the first uptake of the year.
    """
    days = len(mc)
    verify(days > 0, "nonempty physical interval")
    for name, value, shape in (
        ("thickness", thickness, (11,)),
        ("initial_mc", initial_mc, (11,)),
        ("initial_us", initial_us, (11,)),
        ("restart_roots", restart_roots, (11,)),
        ("annual_roots", annual_roots, (11,)),
        ("mc", mc, (days, 48, 11)),
        ("profile", profile, (days, 48, 11)),
        ("daily_roots", daily_roots, (days, 11)),
        ("transpir", transpir, (days, 48)),
    ):
        soil.numeric(name, value, shape)
    verify(annual.shape == (days,) and annual.dtype == np.bool_, "source annual mask")
    verify((thickness > 0).all() and (initial_mc > 0).all() and (mc > 0).all(), "nodal storage domain")
    soil.bounded("profile", profile, 1.0)
    soil.bounded("initial us", initial_us, 1.0, tolerance=1e-10)
    verify(initial_us[0] == 0.0 and initial_us.sum() <= 1.0 + 1e-10, "restart uptake support")
    for name, value in (("restart roots", restart_roots), ("annual roots", annual_roots), ("daily roots", daily_roots)):
        soil.root_check(name, value)
    roots, us, h, growth = root_steps(profile, restart_roots, annual_roots, daily_roots, annual)
    old = entering(initial_us, us)
    old_h = old.sum(axis=-1)
    gate = old_h > GATE
    u = np.where(gate[..., None], transpir[..., None] * (old / np.where(gate, old_h, 1.0)[..., None]), 0.0)
    v = mc * thickness
    q = v - entering(initial_mc * thickness, v) + u
    n = q.sum(axis=-1)
    f = n[..., None] - np.cumsum(q[..., :-1], axis=-1)
    return Flux(u, q, n, f, roots, us, h, growth, old_h, gate)


def max_abs(a, b):
    x, y = np.asarray(a), np.asarray(b)
    verify(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "comparison schema or finite")
    return float(np.abs(x - y).max(initial=0.0))


def mismatches(a, b):
    verify(a.shape == b.shape and a.dtype == b.dtype == np.bool_, "gate schema")
    return int(np.count_nonzero(a != b))


def compare(flux, thickness, initial_mc, initial_us, mc, source, b12, rain, annual):
    """Check source h/g/roots/us, inverse coordinates and independent daily water balance."""
    end_h = np.concatenate((source["humrel"][:, 1:], source["next_humrel"][:, None]), axis=1)
    inverse = faces_to_q(flux.n, flux.f)
    v = mc * thickness
    mapped_mc = (entering(initial_mc * thickness, v) + inverse - flux.u) / thickness
    u_total = flux.u.sum(axis=-1)
    uptake_demand = np.where(flux.gate, source["transpir"], 0.0)
    daily_us = np.vstack((initial_us, source["us"][:-1]))
    replay_us = np.vstack((initial_us, flux.us[:-1, -1]))
    daily_h = daily_us.sum(axis=-1)
    daily_gate = daily_h > GATE
    daily_u = np.where(
        daily_gate[:, None],
        source["transpir"][:, 0, None] * (daily_us / np.where(daily_gate, daily_h, 1.0)[:, None]),
        0.0,
    )
    f = water.fields_of(b12)
    independent = rain - f["wet"] - (f["store_end"] - f["store_start"]) - f["bare"] - f["runoff"] - f["drainage"]
    daily = flux.n.sum(axis=1)
    residual = daily - independent
    controls = dict(
        roots=max_abs(flux.roots, source["roots"]),
        us=max_abs(flux.us[:, -1], source["us"]),
        h=max_abs(flux.h, end_h),
        old_h=max_abs(flux.old_h, source["humrel"]),
        growth=max_abs(flux.growth, source["growth"]),
        q_inverse=max_abs(inverse, flux.q),
        mc_inverse=max_abs(mapped_mc, mc),
        uptake=max_abs(u_total, uptake_demand),
        daily_n=max_abs(daily, independent),
        initial_us_h=abs(float(initial_us.sum()) - float(source["humrel"][0, 0])),
        year_first_h=max_abs(flux.old_h[annual, 0], source["humrel"][annual, 0]),
        day_enter_us=max_abs(replay_us, daily_us),
        year_enter_us=max_abs(replay_us[annual], daily_us[annual]),
        day_first_u=max_abs(flux.u[:, 0], daily_u),
        year_first_u=max_abs(flux.u[annual, 0], daily_u[annual]),
        root_support=mismatches(flux.roots > 0.0, source["roots"] > 0.0),
        us_support=mismatches(flux.us[:, -1] > 0.0, source["us"] > 0.0),
        day_enter_support=mismatches(replay_us > 0.0, daily_us > 0.0),
        day_first_gate=mismatches(flux.gate[:, 0], daily_gate),
        h_gate=mismatches(flux.h > GATE, end_h > GATE),
        uptake_gate=mismatches(flux.gate, source["humrel"] > GATE),
        growth_support=mismatches(flux.growth > 0.0, source["growth"] > 0.0),
        first_us_support=mismatches(flux.u[..., 0] != 0.0, np.zeros_like(flux.u[..., 0], dtype=bool)),
        dry_u_nonzero=int(np.count_nonzero(flux.u[~flux.gate])),
        daily_n_over=int((np.abs(residual) > ATOL).sum()),
        daily_n_sum=float(residual.sum()),
        daily_n_worst_clock=int(source["clock"][int(np.argmax(np.abs(residual)))]),
    )
    controls["passed"] = all(controls[k] <= ATOL for k in CONTINUOUS) and all(controls[k] == 0 for k in SWITCHES)
    return controls, residual


def moments(values):
    """Sufficient statistics over actual step rows and separate columns, without dropping exact zero."""
    raw = np.asarray(values)
    v = raw.reshape(-1, raw.shape[-1]) if raw.ndim == 3 else raw.reshape(-1, 1)
    verify(v.size and np.isfinite(v).all(), "window values")
    return [
        dict(
            n=len(v),
            signed_sum=float(x.sum()),
            abs_sum=float(np.abs(x).sum()),
            square_sum=float((x * x).sum()),
            minimum=float(x.min()),
            maximum=float(x.max()),
            nonzero=int((x != 0).sum()),
            above_atol=int((np.abs(x) > ATOL).sum()),
            negative=int((x < 0).sum()),
            positive=int((x > 0).sum()),
        )
        for x in v.T
    ]


def metrics(flux):
    return dict(Q=flux.q, U=flux.u, N=flux.n, U_total=flux.u.sum(axis=-1), F=flux.f)


def window_rows(site, arm, values, *, group, baseline=None):
    verify(group in ("raw", "delta") and (baseline is not None) == (group == "delta"), "window scope")
    rows = []
    for window, span in WINDOWS.items():
        for key, raw in values.items():
            x = raw[span] if baseline is None else raw[span] - baseline[key][span]
            for j, row in enumerate(moments(x)):
                rows.append(
                    dict(
                        site=site,
                        arm=arm,
                        group=group,
                        window=window,
                        metric=key,
                        layer=j + 1 if raw.ndim == 3 else 0,
                        **row,
                    )
                )
    return rows


def aggregate(rows):
    """Merge sitewise sufficient statistics with a common denominator, preserving extrema."""
    out = {}
    keys = ("arm", "group", "window", "metric", "layer")
    additive = ("n", "signed_sum", "abs_sum", "square_sum", "nonzero", "above_atol", "negative", "positive")
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key not in out:
            out[key] = {k: row[k] for k in (*keys, *additive, "minimum", "maximum")}
        else:
            dst = out[key]
            for k in additive:
                dst[k] += row[k]
            dst["minimum"] = min(dst["minimum"], row["minimum"])
            dst["maximum"] = max(dst["maximum"], row["maximum"])
    return list(out.values())


def derived(row):
    n = row["n"]
    return dict(
        **row,
        signed_mean=row["signed_sum"] / n,
        abs_mean=row["abs_sum"] / n,
        rms=float(np.sqrt(row["square_sum"] / n)),
        effective_fraction=row["above_atol"] / n,
    )


def event_rows(site, arm, flux, mc, source, annual, daily_residual):
    annual_step = np.zeros_like(flux.gate)
    annual_step[:, 0] = annual
    events = dict(
        low_residual=(mc < MCR).all(axis=-1),
        negative_transpir=source["transpir"] < 0.0,
        year_first=annual_step,
        no_supply=~flux.gate,
    )
    old_error = np.abs(flux.old_h - source["humrel"])
    u = flux.u.sum(axis=-1)
    rows = []
    for window, span in WINDOWS.items():
        for name, flag in events.items():
            mask = flag[span]
            t = source["transpir"][span][mask]
            values = u[span][mask]
            days = mask.any(axis=-1)
            rows.append(
                dict(
                    site=site,
                    arm=arm,
                    window=window,
                    event=name,
                    steps=mask.size,
                    n=int(mask.sum()),
                    days=int(days.sum()),
                    transpir_sum=float(t.sum()),
                    transpir_min=float(t.min()) if t.size else None,
                    transpir_max=float(t.max()) if t.size else None,
                    u_sum=float(values.sum()),
                    u_nonzero=int(np.count_nonzero(values)),
                    u_minus_t_max_abs=float(np.abs(values - t).max(initial=0.0)),
                    n_sum=float(flux.n[span][mask].sum()),
                    old_h_max_abs=float(old_error[span][mask].max(initial=0.0)),
                    daily_n_max_abs=float(np.abs(daily_residual[span][days]).max(initial=0.0)),
                    gate_mismatch=int(np.count_nonzero((flux.gate[span] != (source["humrel"][span] > GATE)) & mask)),
                )
            )
    return rows


def source_records(root, pilot):
    paths = dict(
        soil=root / soil.BASE / "archive", conductance=root / conductance.BASE / "cache", water=root / water.BASE
    )
    b8, b8_sha = soil.sealed(paths["soil"])
    b11, b11_sha = conductance.sealed(paths["conductance"])
    b12, b12_sha = water.sealed(paths["water"])
    b13, b13_sha, captures = nodes.sealed(root, pilot)
    verify(
        b8_sha == b11["archive"] == b12["b8"]["run"] == b13["archive"] and b12_sha == b13["water"],
        "shared physical archive",
    )
    for r in (b11, b12, b13):
        verify(
            r["sites"] == b8["sites"] and r["arms"] == b8["arms"] and r["runtime"] == b8["runtime"],
            "source cohort/identity",
        )
    return paths, b8, b11, b12, b13, captures, dict(soil=b8_sha, conductance=b11_sha, water=b12_sha, nodes=b13_sha)


def open_array(path, proof, shape, *, authenticate=False):
    verify(
        path.name == proof["file"]
        and proof["shape"] == list(shape)
        and proof["dtype"] == "float64"
        and path.stat().st_size == proof["bytes"],
        (path.name, "array receipt"),
    )
    if authenticate:
        verify(sha(path) == proof["sha"], (path.name, "array fingerprint"))
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    verify(value.shape == shape and value.dtype == np.float64 and not value.flags.writeable, path.name)
    return value


class Reader:
    """Authenticate the archives once; read one or several complete arms of an admitted site.

    Only returned NumPy arrays are materialized. No predictions or teacher time stepping.
    """

    def __init__(self, root, *, pilot=False, ident=None):
        self.root, self.pilot = Path(root), pilot
        self.paths, self.b8, self.b11, self.b12, self.b13, self.captures, self.digests = source_records(
            self.root, pilot
        )
        current = self.b8["runtime"] if ident is None else ident
        verify(current == self.b8["runtime"], "runtime identity")
        self.data = soil.trace.inputs(self.root, current)
        self.data.cache_size = 1
        verify(
            sorted(self.data.rows) == self.b8["sites"] and self.data.evidence == self.b8["selection"],
            "source selection",
        )
        verify(float(root_replay.PCENT) == PCENT, "source USDA2 past threshold")
        self.shared = {
            "transpir": (
                self.paths["conductance"] / conductance.filename("shared", "transpir"),
                self.b11["files"]["shared"]["transpir"],
                conductance.TARGET_SCHEMA["transpir"],
            ),
            **{
                key: (self.paths["water"] / (key + ".npy"), self.b12["files"][key], water.SCHEMA[key])
                for key in ("rain", "daily")
            },
        }
        self.authenticate()

    def authenticate(self):
        for key in B8_KEYS:
            a = water.b8_array(self.paths["soil"], self.b8, key, authenticate=True)
            soil.close_mapping(a)
        for args in self.shared.values():
            a = open_array(*args, authenticate=True)
            soil.close_mapping(a)

    def verify_unchanged(self):
        verify(source_records(self.root, self.pilot)[-1] == self.digests, "source receipts unchanged")
        self.authenticate()

    def entries(self):
        return nodes.roster(self.b8, self.pilot)

    def read(self, site, arm, *, strict=True):
        """Return (Flux, receipt, diagnostic event rows) for one original site/arm."""
        verify(
            site in self.b8["sites"] and arm in ARMS and (not self.pilot or (site, arm) == (nodes.cap.PILOT, "base")),
            "requested training arm",
        )
        i, j = self.b8["sites"].index(site), ARMS.index(arm)
        shard = "pilot" if self.pilot else str(i % 3)
        ticket = self.captures[shard]["receipts"][site + "/" + arm]
        nodes.check_entry(ticket, self.b8["receipts"][site]["arms"][arm])
        case, params, source, reference = nodes.cap.inputs(self.data, site, arm, self.b8)
        daily_labels.validate(source, case.days.end_clock, case.state)
        b11, b12 = self.b11["receipts"][site], self.b12["receipts"][site]
        for r in (b11, b12):
            verify(
                r["case"] == reference["case"]
                and r["report"] == reference["report"]
                and r["reference"][arm] == reference["reference"][arm],
                "arm identity",
            )
            np.testing.assert_array_equal(r["arms"][arm]["params"], params)
        clock = np.asarray(case.days.end_clock)
        np.testing.assert_array_equal(clock, CLOCK + 48 * np.arange(1, DAYS + 1))
        annual = np.asarray(case.days.new_year)
        np.testing.assert_array_equal(annual, np.arange(DAYS) % 365 == 0)
        start = case.state.fast.soil.soil
        initial_mc, initial_us, restart_roots = (np.asarray(getattr(start, k)) for k in ("mc", "us", "roots"))
        reset = np.asarray(case.site.initial_roots)
        initial_h = float(case.state.fast.humrel)
        dz = np.asarray(case.site.water.dz)
        thickness = (dz + np.r_[dz[1:], 0.0]) / 2.0
        np.testing.assert_array_equal(dz, b12["dz"])
        np.testing.assert_array_equal(thickness, b12["thickness"])
        with ExitStack() as closer:

            def keep(a):
                closer.callback(soil.close_mapping, a)
                return a

            b8 = {k: keep(water.b8_array(self.paths["soil"], self.b8, k)) for k in B8_KEYS}
            shared = {k: keep(open_array(*args)) for k, args in self.shared.items()}
            location = self.root / nodes.BASE / ("pilot" if self.pilot else "capture/" + shard)
            mc = keep(nodes.cap.load(location / ticket["nodes"]["file"], ticket["nodes"], mmap=True))
            stats = nodes.cap.node_checks(mc, mc[:, -1])
            verify(all(ticket[k] == v for k, v in stats.items()), "B13 source node evidence")
            for k, v in (("initial_mc", initial_mc), ("initial_h", initial_h), ("reset", reset)):
                np.testing.assert_array_equal(b8[k][i], v)
            h_end = np.concatenate((source["humrel"][:, 1:], source["next_humrel"][:, None]), axis=1)
            for k, v in (
                ("roots", source["roots"]),
                ("h", h_end),
                ("growth", source["growth"]),
                ("profile", source["shumdiag"]),
                ("mc", source["moisture"]),
            ):
                np.testing.assert_array_equal(b8[k][i, j], v, err_msg=k)
            terminal = max_abs(mc[:, -1], source["moisture"])
            transpir = shared["transpir"][i, j]
            np.testing.assert_array_equal(transpir, source["transpir"])
            rain = shared["rain"][i]
            b12_values = shared["daily"][i, j]
            f = water.fields_of(b12_values)
            for k, v in (
                ("runoff", source["ledger.runoff"]),
                ("drainage", source["ledger.drainage"]),
                ("store_end", source["store"]),
            ):
                np.testing.assert_array_equal(f[k], v, err_msg=k)
            np.testing.assert_array_equal(
                f["store_start"], np.r_[float(case.state.fast.soil.store), source["store"][:-1]]
            )
            soil_end = source["moisture"] @ thickness
            b12_max = max(
                max_abs(rain, np.asarray(case.days.air.precip_rain).sum(axis=1)),
                *(max_abs(f[k], source[k].sum(axis=1)) for k in ("wet", "bare", "transpir")),
                max_abs(f["soil_end"], soil_end),
                max_abs(f["soil_start"], np.r_[np.dot(initial_mc, thickness), soil_end[:-1]]),
            )
            ground = rain - f["wet"] - (f["store_end"] - f["store_start"])
            outflow = ground - f["bare"] - f["transpir"] - (f["soil_end"] - f["soil_start"])
            np.testing.assert_array_equal(f["effective_ground"], ground)
            np.testing.assert_array_equal(f["effective_outflow"], outflow)
            np.testing.assert_array_equal(f["residual"], f["runoff"] + f["drainage"] - outflow)
            verify(float(np.abs(f["residual"]).max()) <= ATOL, "B12 independent daily closure")
            flux = reconstruct(
                thickness,
                initial_mc,
                initial_us,
                restart_roots,
                reset,
                mc,
                b8["profile"][i, j],
                b8["roots"][i, j],
                annual,
                transpir,
            )
            checks, residual = compare(flux, thickness, initial_mc, initial_us, mc, source, b12_values, rain, annual)
            checks["terminal_mc"] = terminal
            checks["b12_readback"] = b12_max
            checks["passed"] = checks["passed"] and max(terminal, b12_max) <= ATOL
            events = event_rows(site, arm, flux, mc, source, annual, residual)
        receipt = dict(
            site=site,
            arm=arm,
            case=reference["case"],
            report=reference["report"],
            label=reference["reference"][arm],
            nodes=ticket["nodes"]["sha"],
            params=np.asarray(params).tolist(),
            **checks,
        )
        if strict:
            verify(receipt["passed"], receipt)
        return flux, receipt, events


def save_table(folder, name, rows):
    path = folder / f"BRIDGE_FLUX_{name}.tsv"
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dict(file=path.name, bytes=path.stat().st_size, sha=sha(path), rows=len(rows))


def sealed(root, pilot=False):
    root = Path(root)
    folder = root / BASE / ("check" if pilot else "archive")
    marker = read_json(folder / "complete.json")
    r = read_json(folder / "run.json", marker["run"])
    _, b8, _, _, _, _, digests = source_records(root, pilot)
    n = 1 if pilot else soil.N_SITES * len(ARMS)
    verify(
        marker == dict(run=marker["run"], arms=n)
        and r["source"] == scripts(SOURCES)
        and r["protocol"] == PROTOCOL == sha(PLAN)
        and r["runtime"] == b8["runtime"]
        and r["sources"] == digests
        and r["pilot"] == pilot
        and r["sites"] == b8["sites"]
        and r["arms"] == list(ARMS)
        and r["entries"] == n
        and r["summary"]["half_hours"] == n * DAYS * 48
        and max(r["summary"]["maximum"].values()) <= ATOL
        and not any(r["summary"]["switches"].values())
        and r["files"]["ENTRIES"]["rows"] == n
        and r["files"]["EVENTS"]["rows"] == n * len(WINDOWS) * 4
        and r["physics"] == soil.trace.replay.PHYSICS
        and r["environment"] == ENV
        and not (folder / "failure.json").exists()
        and set(r["files"]) == {"ENTRIES", "EVENTS", "WINDOWS", "SITE_WINDOWS"},
        "B14a seal",
    )
    for name, proof in r["files"].items():
        path = folder / f"BRIDGE_FLUX_{name}.tsv"
        verify(
            proof["file"] == path.name and proof["bytes"] == path.stat().st_size and sha(path) == proof["sha"],
            "B14a table fingerprint",
        )
    return r, marker["run"]


def run(args):
    start, cpu = perf_counter(), process_time()
    proc, ident = runtime(args)
    ids = identity(args)
    soil.trace.batch_parents.check_runtime(args, ids)
    verify(
        args.output.resolve() == (args.root / BASE / ("check" if args.pilot else "archive")).resolve()
        and sha(PLAN) == PROTOCOL
        and proc.cpu_affinity() == [args.cpu]
        and all(os.getenv(k) == v for k, v in ENV.items()),
        "B14a local scope",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(**ids, runtime=ident, environment=ENV, source=scripts(SOURCES), protocol=PROTOCOL, pilot=args.pilot)
    entries, events, site_windows = [], [], []
    current, base = None, None

    def measure():
        mem = proc.memory_info()
        report.update(
            cpu_s=process_time() - cpu,
            wall_s=perf_counter() - start,
            peak_mib=mem.peak_wset / 2**20,
            private_mib=mem.peak_pagefile / 2**20,
        )

    try:
        reader = Reader(args.root, pilot=args.pilot, ident=ident)
        report.update(
            sources=reader.digests,
            sites=reader.b8["sites"],
            arms=list(ARMS),
            shared_files={key: value[1] for key, value in reader.shared.items()},
            b8_files={key: reader.b8["files"][key] for key in B8_KEYS},
        )
        for _, j, site, arm, _ in reader.entries():
            current = site + "/" + arm
            t, c = perf_counter(), process_time()
            if j == 0:
                base = None
            flux, receipt, diagnostics = reader.read(site, arm, strict=False)
            entries.append(dict(**receipt, cpu_s=process_time() - c, wall_s=perf_counter() - t))
            events.extend(diagnostics)
            verify(receipt["passed"], (current, "B14a physical controls", receipt))
            values = metrics(flux)
            site_windows.extend(window_rows(site, arm, values, group="raw"))
            if j == 0:
                base = values
            else:
                verify(base is not None, "missing matched base")
                site_windows.extend(window_rows(site, arm, values, group="delta", baseline=base))
            del flux, values
            if len(entries) % 10 == 0 or args.pilot:
                measure()
                print(len(entries), current, round(report["cpu_s"], 2), round(report["private_mib"]), flush=True)
        current = None
        windows = aggregate(site_windows)
        nsites = 1 if args.pilot else soil.N_SITES
        groups = 1 if args.pilot else len(ARMS) * 2 - 1
        expected_fields = 11 + 11 + 1 + 1 + 10
        verify(
            len(entries) == nsites * (1 if args.pilot else len(ARMS))
            and len(events) == len(entries) * len(WINDOWS) * 4
            and len(windows) == groups * len(WINDOWS) * expected_fields
            and len(site_windows) == nsites * len(windows),
            "window coverage",
        )
        for row in windows:
            count = soil.TRAIN_DAYS if row["window"] == "early" else DAYS - soil.TRAIN_DAYS
            verify(
                row["n"] == nsites * count * 48 and row["nonzero"] == row["positive"] + row["negative"],
                "window denominator",
            )
        report["files"] = {
            name: save_table(args.output, name, rows)
            for name, rows in (
                ("ENTRIES", entries),
                ("EVENTS", events),
                ("WINDOWS", [derived(row) for row in windows]),
                ("SITE_WINDOWS", [derived(row) for row in site_windows]),
            )
        }
        reader.verify_unchanged()
        verify(
            report["source"] == scripts(SOURCES) and sha(PLAN) == PROTOCOL and proc.cpu_affinity() == [args.cpu],
            "B14a source/CPU changes",
        )
        report["entries"] = len(entries)
        report["summary"] = dict(
            half_hours=len(entries) * DAYS * 48,
            maximum={k: max(x[k] for x in entries) for k in (*CONTINUOUS, "terminal_mc", "b12_readback")},
            switches={k: sum(x[k] for x in entries) for k in SWITCHES},
        )
        measure()
        write(args.output / "run.json", report)
        write(args.output / "complete.json", dict(run=sha(args.output / "run.json"), arms=len(entries)))
        print("complete", sealed(args.root, args.pilot)[1], report["summary"], report["cpu_s"], flush=True)
    except Exception as exc:
        measure()
        write(
            args.output / "failure.json",
            dict(current=current, reason=repr(exc), entries=entries, events=events, **report),
        )
        raise


if __name__ == "__main__":
    run(cli)

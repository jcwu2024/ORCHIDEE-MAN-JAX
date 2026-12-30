"""Audited local equations only. The source and JAX kernels share the recorded inlet, never a next state."""

import argparse
import hashlib
import os
import platform
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.compact_physics.renewal import records
from research.compact_physics.source_water import evidence as ev
from research.compact_physics.source_water import worker
from research.monthly_coarse_graining.delivery_capture import verify

EXEC = "21f8b010c6aaecdc2f91222a789e3af35c25bf24"
THIN = {
    "073": "40b513ab760d079d898c0983c8ae57e8d767180c2cecdc00caa414ae631f67ec",
    "081": "cf88f650250227491d39f31437cd0eb78ad890a0f00b3f787425a3ed756bd3ad",
}
SOURCE = dict(
    soil="6395b0166f73d8169d3fc8701cbd2a2d19a2d92df573c33cac2dc6d21be1c264",
    thin="8e055fc1cef5dd8627d76b7c24668dbed7bf3d00bf1977a3f273475ee05bdb07",
)
PROFILES = ("bin", "liquid", "e", "f", "g", "rhs", "tri")
TAIL = ("a", "b", "k", "tmci", "tmcf", "init_drain", "check_tr", "correction", "corrected", "remaining", "implicit")
TABLES = ("a_lin", "b_lin", "d_lin", "k_lin")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def line(*arrays):
    return " ".join(repr(float(v)) for a in arrays for v in np.ravel(a, order="F")) + "\n"


def scalar(path, kind, text, n, width):
    def once():
        out = subprocess.check_output([str(path / kind)], input=text, text=True, timeout=90)
        return np.array([list(map(float, v.split())) for v in out.splitlines()])

    x = once()
    verify(x.shape == (n, width) and np.isfinite(x).all() and x.tobytes() == once().tobytes(), "source repeat")
    return x


def unpack(x):
    return {
        **{k: x[:, i * 11 : (i + 1) * 11] for i, k in enumerate(PROFILES)},
        **dict(zip(TAIL, x[:, 77:].T, strict=True)),
    }


def fortran(path, tables, x):
    n = len(x["mc"])
    verify(all(tables[k].shape == (50 + int(k == "k_lin"), 11, 1) for k in TABLES), "lookup table axes")
    verify(tables["root_k"].size == tables["dz"].size == 11, "profile axes")
    header = f"{n} {int(tables['njsc'].item())}\n"
    header += "".join(line(tables[k]) for k in ("dz", "root_k", *TABLES))
    body = "".join(
        line(x["mcr"][i], x["mcs"][i], x["top"][i]) + line(x["mc"][i], x["ice"][i], x["rootsink"][i]) for i in range(n)
    )
    return unpack(scalar(path, "soil", header + body, n, 88))


def native(tables, x):
    """One point at a time. Recompute the parent model's unfused kernels."""
    import jax.numpy as jnp

    from jax_orchidee.sechiba import hydrol as hy

    tab = SimpleNamespace(imin=1, imax=51, **{k: jnp.asarray(tables[k]) for k in TABLES})
    dz = tables["dz"].reshape(-1)
    dt = 1.0 / 48.0
    c = hy.hydrol_soil_coef_mineral_profile_from_tables(
        x["mc"], x["ice"], tables["root_k"].reshape(1, 11), tab, x["mcr"], x["mcs"], point_index=0
    )
    liquid = hy.hydrol_mc_to_mcl(x["mc"], x["ice"], x["mcr"])
    a = hy.hydrol_soil_setup_coefficients(c.a, c.d, dz, dt, 1.0)
    b = hy.hydrol_soil_rhs_main(a, liquid, c.b, dt, 1.0, flux_top=x["top"], rootsink=x["rootsink"])
    tri = hy.hydrol_soil_tridiag_solve(b.e, b.f, b.g1, b.rhs).mcl
    ti = hy.hydrol_total_moisture_content(liquid, dz)
    tf = hy.hydrol_total_moisture_content(tri, dz)
    d0 = hy.bottom_drainage(c.k[:, -1], 1.0, dt)

    def check(d):
        return hy.hydrol_liquid_redistribution_check(ti, tf, x["top"], d, x["rootsink"])

    err = check(d0)
    fix = hy.drainage_correction(d0, err)
    implied = (c.a[:, -1] * tri[:, -1] + c.b[:, -1]) * dt
    data = (
        c.bin_i,
        liquid,
        b.e,
        b.f,
        b.g1,
        b.rhs,
        tri,
        c.a[:, -1],
        c.b[:, -1],
        c.k[:, -1],
        ti,
        tf,
        d0,
        err,
        fix.dr_corrnum,
        fix.dr_after,
        check(fix.dr_after),
        implied,
    )
    return np.hstack([np.ravel(v) for v in data])[None, :]


def full(tables, x, picks):
    def run(i):
        row = {k: v[i : i + 1] for k, v in x.items()}
        values = native(tables, row)
        verify(np.isfinite(values).all() and values.tobytes() == native(tables, row).tobytes(), "JAX repeat")
        return values

    return unpack(np.concatenate([run(i) for i in picks]))


def dense(x):
    """Independent solver with the original unaltered matrix, separate from the source replay."""

    def solve(i):
        a = np.diag(x["f"][i]) + np.diag(x["e"][i, 1:], -1) + np.diag(x["g"][i, :-1], 1)
        return np.linalg.solve(a, x["rhs"][i])

    z = np.vstack([solve(i) for i in range(len(x["clock"]))])
    return z, (x["a"] * z[:, -1] + x["b"]) / 48


def compare(x, v):
    q = (x["a"] * x["tri"][:, -1] + x["b"]) / 48
    keys = (*PROFILES, "a", "b", "k", "init_drain", "check_tr", "correction", "corrected")
    gaps = {k: float(np.max(np.abs(v[k] - x[k]))) for k in keys}
    gap = v["remaining"] - x["soil_balance"]
    mismatch = (np.max(abs(v["tri"] - x["tri"]), axis=1) >= 1e-12) | np.any(v["bin"] != x["bin"], axis=1)
    mismatch |= (abs(gap) >= 1e-8) | (abs(v["implicit"] - q) >= 1e-8)
    return dict(
        rows=len(q),
        max_delta=gaps,
        different=x["clock"][mismatch].tolist(),
        peak_remaining_gap=float(np.max(abs(gap))),
        peak_implicit_gap=float(np.max(abs(v["implicit"] - q))),
        max_cancel_error=float(np.max(abs(v["remaining"] + v["implicit"]))),
        peak_check_difference=float(np.max(abs(v["check_tr"] + v["correction"] - v["remaining"]))),
        negative=int((v["implicit"] < 0).sum()),
        zero_corrected=int((v["corrected"] == 0).sum()),
        above=int((abs(v["remaining"]) >= 1e-8).sum()),
        signed=float(v["remaining"].sum()),
        absolute=float(abs(v["remaining"]).sum()),
        repeat_bits_changed=0,
    )


def subset(x, ix):
    return {k: v[ix] for k, v in x.items()}


def sample(x, i):
    return {k: v[i].tolist() for k, v in x.items()}


def replay_soil(path, tab, evt, idx):
    x = subset(evt, idx)
    f = fortran(path, tab, x)
    d, q = dense(x)
    picks = sorted({0, int(np.argmax(abs(x["soil_balance"]))), len(idx) - 1})
    j = full(tab, x, picks)
    details = []
    for row, i in enumerate(picks):
        values = sample(x, i)
        details.append(
            dict(
                compact=values, fortran=sample(f, i), full=sample(j, row), dense_q=float(q[i]), dense_tri=d[i].tolist()
            )
        )
    return dict(
        fortran=compare(x, f),
        full=compare(subset(x, picks), j),
        peak_dense_delta=float(abs(d - x["tri"]).max()),
        peak_dense_mass=float(abs(q + x["soil_balance"]).max()),
        deep_bins=np.unique(x["bin"][:, -1]).tolist(),
        frozen=int(np.any(x["ice"] > 0, axis=1).sum()),
        peak_runoff=float(abs(x["runoff"]).max()),
        samples=details,
    )


def snow(path, key, evt):
    raw = records.data(worker.campaign.BASE / ("loss-01-" + key[:3] + ".json"), THIN[key[:3]])
    verify(
        raw["clean"] and raw["code"] == ev.BASE and raw["site"] == key and raw["k"] == evt["clock"][0], "snow evidence"
    )
    z = raw["observed"]
    keys = ("snowdz", "snowliq", "snowrho", "snowtemp")
    text = line(*(z["in_" + k] for k in (*keys, "snowheat", "pgflux", "soilflxresid", "grndflux")))
    y = scalar(path, "thin", "1\n" + text, 1, 15)[0]
    ref = np.hstack([np.ravel(z["out_" + k]) for k in (*keys, "grndflux", "snowmelt")])
    return dict(
        k=raw["k"],
        depth=sum(z["in_snowdz"]),
        before=raw["gone"]["before"],
        melt=y[-2],
        remaining=y[-1],
        max_delta=float(abs(y[:-1] - ref).max()),
        residual_gap=y[-1] - evt["snow_balance"][0],
        event_gap=z["snow_balance"] - evt["snow_balance"][0],
        repeat_bits_changed=0,
        pin=THIN[key[:3]],
    )


def main(path, label):
    import jax

    import jax_orchidee

    verify(
        re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.getenv("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and jax.config.x64_enabled
        and jax.default_backend() == "cpu"
        and path.resolve() == path
        and path.parent == worker.HOME
        and re.fullmatch(r"(pilot-\d\d|nine-01)", label),
        "free CPU diagnostic",
    )
    verify(all(digest(path / (k + ".f90")) == v for k, v in SOURCE.items()), "source digest")
    cases = worker.inputs()
    result = dict(
        code=EXEC,
        label=label,
        source=SOURCE,
        version=jax.__version__,
        module=jax_orchidee.__file__,
        script=digest(Path(__file__)),
        scope="mineral post-infiltration and first thin-snow reset only",
        sites={},
    )
    base = worker.HOME / label
    for key in ev.PILOT[1:] if label.startswith("pilot") else ev.WATER:
        folder = base / cases[key]["role"] / key
        m, pin = records.read(folder, EXEC, key, label.split("-")[0], tables=False)
        verify(m["cases"] == worker.CASES and m["prior"] == cases[key] and m["status"] in ("probe", "complete"), key)
        x = records.load(folder, m, "events")
        tab = records.load(folder, m, "tables")
        verify(x["clock"][0] == cases[key]["k"] and tab["njsc"].item() == cases[key]["njsc"], "cohort")
        entry = dict(pin=pin, total=len(x["clock"]))
        if key in ev.GROUPS[0]:
            entry["thin"] = snow(path, key, x)
        ix = np.flatnonzero(abs(x["soil_balance"]) >= 1e-8)
        if len(ix):
            entry["soil"] = replay_soil(path, tab, x, ix)
        entry["snow_count"] = int((abs(x["snow_balance"]) >= 1e-8).sum())
        print(
            "replayed",
            key,
            len(ix),
            entry.get("soil", {}).get("fortran", {}).get("peak_remaining_gap"),
            entry.get("thin", {}).get("residual_gap"),
            flush=True,
        )
        result["sites"][key] = entry
    print("receipt", records.write(path / (label + ".json"), records.encode(result)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("label")
    args = cli.parse_args()
    main(args.path, args.label)

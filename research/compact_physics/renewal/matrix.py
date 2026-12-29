"""Replay the documented soil residuals starting *at* the assembled system.

Only hydrol_soil's real scalar expressions are copied at runtime. This is
not an independent construction of the coefficients or an annual Fortran run.
"""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

SOURCE = "39fa6d4bf4385c89a4370d75d314b07adf43fc1462b0c003d61d4c4dc3f20577"
POINTS = "f453790962ab52cc7eac03c3119ababdae151c1b0d82b473077cfb012463fbda"
GRID = "4030561ffe20e141ece2e86cda8f90fa76e0aedca8209eb5228655a38a255a91"
IDS = {"181.0-097.0": 228598, "183.0-097.0": 456121, "185.0-097.0": 211510}
FIELDS = ["tmci", "tmcf", "initial_drain", "check", "correction", "corrected", "remaining", "implicit"]


def require(ok, name):
    if not ok:
        raise ValueError(name)


def read(path, pin):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, str(path))
    return raw


def wrapper(raw):
    lines = raw.decode("latin-1").splitlines()

    def src(first, last):
        return "\n".join(lines[first - 1 : last])

    return f"""program replay
implicit none
integer, parameter :: kjpindex=1,nslm=11,jst=4,ins=jst
integer :: ji,jsl,n
real(8), parameter :: one_day=86400d0,dt_sechiba=1800d0,trois=3d0,huit=8d0,zero=0d0
real(8) :: tmat(1,11,3),rhs(1,11),mcl(1,11,4),dz(11),bet(1),gam(1,11)
real(8) :: flux_top(1),k(1,11),diag_tr(1),rootsink(1,11,4),tmci(1),tmcf(1)
real(8) :: dr_ns(1,4),mask_soiltile(1,4),free_drain_coef(1,4),check_tr_ns(1,4),dr_corrnum_ns(1,4)
real(8) :: a,b,d0
logical :: resolv(1)=.true.
read(*,*) dz
do n=1,{len(IDS)}
  read(*,*) tmat(1,:,1),tmat(1,:,2),tmat(1,:,3),rhs(1,:),mcl(1,:,jst),rootsink(1,:,jst)
  read(*,*) mask_soiltile(1,jst),free_drain_coef(1,jst),flux_top(1),k(1,11),a,b
{src(5924, 5929)}
{src(8169, 8196)}
{src(6010, 6033)}
  d0=dr_ns(1,jst)
{src(6041, 6048)}
  write(*,'(19(ES26.17E3,1X))') mcl(1,:,jst),tmci,tmcf,d0,check_tr_ns(1,jst),dr_corrnum_ns(1,jst),dr_ns(1,jst), &
    tmcf(1)-(tmci(1)-flux_top(1)-dr_ns(1,jst)-diag_tr(1)),(a*mcl(1,11,jst)+b)/48d0
enddo
end program replay
"""


def prepare(dest, project):
    src = project / "fortran_source/ORCHIDEE/src_sechiba/hydrol.f90"
    folder = project / "outputs/research/compact-physics"
    grid = json.loads(read(folder / "20261229-winter-carry/results/column-natural/run.json", GRID))["input"]["dz_mm"]
    sites = json.loads(read(folder / "20261228-teacher-readiness/soil_terms-01/run.json", POINTS))["sites"]
    require({s: row["clock"] for s, row in sites.items()} == IDS, "scope")
    rows = {}
    for s, data in sites.items():
        require(all(item["bits_different"] == 0 for item in data["control"].values()), "changed control")
        x = data["event"]
        require(
            x["mask"] == x["free"] == 1 and x["dt"] == 1 / 48 and x["liquid"] == x["mc"] and not any(x["ice"]), "tile"
        )
        require(
            abs(data["through_failure"][str(data["step"])]["after_solve"]) < 1e-12
            and x["drain"] == 0
            and x["runoff"] == 0,
            "other flux",
        )
        rows[s] = dict(
            event=x,
            previous=data["through_failure"][str(data["step"] - 1)],
            ledger=data["through_failure"][str(data["step"])]["ledger"],
        )
    program = wrapper(read(src, SOURCE))
    dest.mkdir()
    (dest / "scalar.f90").write_bytes(program.encode("ascii"))
    (dest / "data.json").write_bytes(json.dumps(dict(dz=grid, sites=rows), sort_keys=True, allow_nan=False).encode())


def inputs(dz, sites):
    def line(a):
        return " ".join(map(repr, a)) + "\n"

    text = line(dz)
    for s in IDS:
        x = sites[s]["event"]
        text += line([v for k in ("e", "f", "g", "rhs", "liquid", "sink") for v in x[k]])
        text += line([x[k] for k in ("mask", "free", "top", "k", "a", "b")])
    return text


def native(dz, x):
    from jax_orchidee.sechiba import hydrol as hy

    tri = hy.hydrol_soil_tridiag_solve(x["e"], x["f"], x["g"], x["rhs"]).mcl
    a = hy.hydrol_total_moisture_content(np.array([x["liquid"]]), dz)
    b = hy.hydrol_total_moisture_content(tri, dz)
    d = hy.bottom_drainage(x["k"], x["free"], x["dt"], mask_soiltile=x["mask"])

    def gap(drain):
        return hy.hydrol_liquid_redistribution_check(a, b, x["top"], drain, np.array([x["sink"]]))

    c = gap(d)
    y = hy.drainage_correction(d, c)
    q = (x["a"] * tri[0, -1] + x["b"]) * x["dt"]
    return np.hstack([np.ravel(t) for t in (tri, a, b, d, c, y.dr_corrnum, y.dr_after, gap(y.dr_after), q)])


def replay():
    import jax

    import jax_orchidee

    data = json.loads(Path("data.json").read_bytes())
    dz, sites = data["dz"], data["sites"]
    require(jax.config.x64_enabled and jax.default_backend() == "cpu", "precision")
    text = inputs(dz, sites)

    def scalar():
        out = subprocess.check_output(["./scalar"], input=text, text=True)
        return np.array([list(map(float, line.split())) for line in out.splitlines()])

    f = scalar()
    require(f.shape == (3, 19) and f.tobytes() == scalar().tobytes(), "scalar control")
    results = {}
    for s, fort in zip(IDS, f, strict=True):
        x = sites[s]["event"]
        full = native(np.array(dz), x)
        require(full.tobytes() == native(np.array(dz), x).tobytes(), "kernel control")
        a = np.diag(x["f"]) + np.diag(x["e"][1:], -1) + np.diag(x["g"][:-1], 1)
        direct = np.linalg.solve(a, x["rhs"])
        qi = (x["a"] * direct[-1] + x["b"]) / 48
        require(np.max(abs(direct - x["tri"])) < 1e-13, "dense control")
        engines = {}
        for name, v in [("fortran", fort), ("full_jax", full)]:
            row = dict(zip(FIELDS, v[11:].tolist(), strict=True))
            row["profile_peak"] = float(np.max(abs(v[:11] - x["tri"])))
            row["ledger_delta"] = row["remaining"] - sites[s]["ledger"]
            row["q_delta"] = float(row["implicit"] - qi)
            require(
                row["profile_peak"] < 1e-13 and max(abs(row[k] - x[k]) for k in FIELDS[:6]) < 1e-12,
                "different inputs or solve",
            )
            require(
                row["corrected"] == 0
                and row["remaining"] > 1e-8
                and row["implicit"] < -1e-8
                and abs(row["ledger_delta"]) < 1e-12
                and abs(row["q_delta"]) < 1e-16,
                "not the observed residual",
            )
            engines[name] = row
        results[s] = dict(
            k=IDS[s],
            bin=x["bin"],
            residual=x["mcr"],
            before=x["used"],
            after=x["tri"][-1],
            zero=-x["b"] / x["a"],
            dense_q=float(qi),
            ledger=sites[s]["ledger"],
            previous=sites[s]["previous"]["ledger"],
            deep_sink=x["sink"][-1],
            all_sink=math.fsum(x["sink"]),
            repeat_bitwise=True,
            **engines,
        )
    report = dict(
        source=SOURCE,
        points=POINTS,
        grid=GRID,
        version=jax.__version__,
        module=jax_orchidee.__file__,
        scope="recorded system only",
        sites=results,
    )
    with open("systems.json", "x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--project", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.project)
    else:
        replay()

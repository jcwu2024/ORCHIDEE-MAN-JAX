"""From matched thermal traces, check post-solve redistribution without advancing a state.

Extract the original Fortran at its pinned revision. Only apply it to the
observed warm, unsaturated, single mineral column. Include the distinct
actual and diagnostic solves. Do not infer another site's behavior.
"""

import argparse
import hashlib
import os
import platform
import re
import subprocess
from pathlib import Path

import numpy as np

from research.compact_physics.renewal import records
from research.monthly_coarse_graining.delivery_capture import verify

PINS = {
    "leaf221": "b69b9c41d90931dbd67f663bfeb3906c787eba6dc9cba31c006b153091c463eb",
    "snow329": "3c68fc73225f397acd13bf5a93daf0f574af24d3efd2e6c27d4fc3334d1983bb",
}
THERMAL = "0227e356e93d211429de2ecfa310e053f8886a1bd2c93d6287618ab5b56b7174"
MODES = ("actual", "native", "compact", "moisture")


def emit(root):
    from .excerpts import extract, matrix

    # Static bindings. ins=4, mineral (v9), no frozen fraction or oversaturation,
    # no prescribed saturation, no unoccupied contribution to this profile.
    src = extract(root, "hydrol.f90", matrix.SOURCE)
    return f"""program inspect_profile
implicit none
integer,parameter :: kjpindex=1,nslm=11,jst=4,ins=4
integer :: ji,jsl,j,n,njsc(1)
logical,parameter :: peat_hydro=.false.
logical :: is_under_mcr(1,4)
real(8),parameter :: zmaxh=2d0, zero=0d0, un=1d0,deux=2d0,trois=3d0,quatre=4d0,huit=8d0,mille=1000d0,min_sechiba=1d-8
real(8) :: mc(1,11,4),mcl(1,11,4),dz(11),mask_soiltile(1,4),soiltile(1,4),profil_froz_hydro_ns(1,11,4)
real(8) :: mcr(12),mcw(1),mcs(1),mcf(1),mcw_mineral(12),mcf_mineral(12),mcs_mineral(12),excess,excessji(1)
real(8) :: sm(1,11),smt(1,11),smw(1,11),smf(1,11),sms(1,11),smw_tmp(1,11),sms_tmp(1,11),smf_tmp(1,11)
real(8) :: soil_wet_ns(1,11,4),shumdiag(1,11),downward(11),upward(11),mcr_peat,mcw_peat,mcs_peat,mcf_peat
read(*,*) n,njsc
read(*,*) dz
read(*,*) mcr(njsc(1)),mcw,mcf,mcs
mcw_mineral(njsc(1))=mcw(1)
mcf_mineral(njsc(1))=mcf(1)
mcs_mineral(njsc(1))=mcs(1)
mask_soiltile=un
soiltile(:,jst)=un
profil_froz_hydro_ns=zero
do j=1,n
 read(*,*) mc(1,:,ins)
 if(maxval(mc(1,:,ins))>=mcs(1)) stop 2
{src(7666, 7703)}
 downward=mc(1,:,ins)
{src(7706, 7718)}
 upward=mc(1,:,ins)
{src(7722, 7755)}
{src(6318, 6330)}
{src(6474, 6537)}
{src(6558, 6563)}
{src(6718, 6722)}
 shumdiag=zero
{src(9258, 9270)}
 write(*,'(57(ES26.17E3,1X))') downward,upward,mc(1,:,ins),mcl(1,:,ins),shumdiag(1,:),excessji(1),merge(un,zero,is_under_mcr(1,ins))
enddo
end program inspect_profile
"""


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def real_line(values):
    return " ".join(repr(float(v)) for v in values) + "\n"


def fortran(binary, config, data):
    dz = np.asarray(config["dz_mm"])
    mat = config["materials"]
    n = data.shape[0]
    verify(
        data.dtype == np.float64
        and data.shape == (n, 11)
        and np.isfinite(data).all()
        and data.max() < mat["mcs_mineral"]
        and dz.shape == (11,)
        and dz[0] == 0
        and (dz[1:] > 0).all(),
        "profile requires zero oversaturation",
    )
    text = f"{n} {config['njsc']}\n" + real_line(dz)
    text += real_line(mat[k] for k in ("mcr", "mcw_mineral", "mcf_mineral", "mcs_mineral"))
    text += "".join(real_line(row) for row in data)

    def once():
        out = subprocess.check_output([str(binary)], input=text, text=True, timeout=60)
        return np.asarray([list(map(float, row.split())) for row in out.splitlines()])

    y = once()
    verify(y.shape == (n, 57) and np.isfinite(y).all() and y.tobytes() == once().tobytes(), "Fortran repeat")
    return {k: y[:, i * 11 : (i + 1) * 11] for i, k in enumerate(("down", "up", "mc", "liquid", "shumdiag"))} | dict(
        excess=y[:, 55], under=y[:, 56].astype(bool)
    )


def take(z, prefix):
    return {k.removeprefix(prefix): x for k, x in z.items() if k.startswith(prefix)}


def compare(binary, config, data):
    r = fortran(binary, config, data["tri"])
    check = {}
    for k in ("mc", "liquid", "shumdiag"):
        ref = data[k]
        delta = r[k] - ref
        check[k] = dict(peak=np.max(abs(delta)), over=np.count_nonzero(abs(delta) > 1e-8 + 1e-10 * abs(ref)))
    np.testing.assert_equal(data["under"].shape, r["under"].shape)
    check["under"] = int(np.count_nonzero(data["under"] != r["under"]))
    check["arrays"] = records.tree_signature(r)
    return r, check


def grid(config):
    """vertical_soil_init 268-281,348-360. Only ZNH is set to exactly 2 m.

    The final DNH still uses ZTMP. Authenticate every node distance, including
    its rounding, against the geometric progression in the two audited decks.
    """
    ztmp = [9.77517107e-4 * 2 * (2**i - 1) for i in range(11)]
    dz = np.asarray(config["dz_mm"])
    np.testing.assert_array_equal(config["znh_m"], [*ztmp[:-1], 2.0])
    np.testing.assert_array_equal(dz, np.diff(ztmp, prepend=0.0) * 1000)
    return 0.5 * (dz + np.r_[dz[1:], 0.0])


def section(binary, config, z, v):
    np.testing.assert_array_equal(z["clock"], v["clock"])
    # hydrol_soil_froz. Check actual incoming soil temperatures for both columns.
    low = min(z["full.fast.thermal.ptn"].min(), v["own.fast.thermal.ptn"].min())
    verify(config["flags"]["FR_DT"] == 2 and low >= 274.15, "post-solve input is not known ice free")
    results = {}
    checks = {}
    for mode in MODES:
        item = take(z, "actual.") if mode == "actual" else take(v, f"replay.{mode}.")
        results[mode], checks[mode] = compare(binary, config, item)
    f, s, r, h = (results[k] for k in MODES)
    # Widths for the trapezoidal total TMC. A uniform 2 m anomaly may
    # be redistributed onto the first node (dz[1]/2), not a full layer.
    width = grid(config)
    before = v["own.fast.soil.soil.mc"] - z["full.fast.soil.soil.mc"]
    tri = v["replay.compact.tri"] - z["actual.tri"]
    after = r["mc"] - f["mc"]
    signal = r["shumdiag"] - f["shumdiag"]
    water = (tri * width).sum(1)
    retained = (after * width).sum(1)
    table = []
    for i, k in enumerate(z["clock"]):
        table.append(
            dict(
                k=k,
                under_full=f["under"][i],
                under_compact=r["under"][i],
                pre_first=before[i, 0],
                pre_peak=abs(before[i]).max(),
                tri_first=tri[i, 0],
                tri_peak=abs(tri[i]).max(),
                down_first=r["down"][i, 0] - f["down"][i, 0],
                up_first=r["up"][i, 0] - f["up"][i, 0],
                after_first=after[i, 0],
                after_deeper_peak=abs(after[i, 1:]).max(),
                tri_total_mm=water[i],
                after_total_mm=retained[i],
                mc_weighted_to_top=water[i] / width[0],
                wet_first=signal[i, 0],
                wet_next=signal[i, 1],
                same_wet_first=s["shumdiag"][i, 0] - f["shumdiag"][i, 0],
                moisture_swap=h["shumdiag"][i, 0] - s["shumdiag"][i, 0],
                actual_wet_first=v["live.shumdiag"][i, 0] - z["actual.shumdiag"][i, 0],
            )
        )
    return dict(
        n=len(table),
        width_top_mm=width[0],
        depth_mm=width.sum(),
        gain=width.sum() / width[0],
        min_soil_temperature=low,
        checks=checks,
        rows=table,
    )


def inspect(binary):
    from research.compact_physics.source_water import worker

    folder = worker.HOME / "thermal-02"
    verify(
        re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.environ.get("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and binary.resolve() == binary
        and binary == worker.HOME / "profile-02/profile"
        and folder.resolve() == folder,
        "single free test CPU only",
    )
    record = dict(
        pins=PINS,
        release=False,
        source=sha_file(binary.with_suffix(".f90")),
        binary=sha_file(binary),
        script=sha_file(Path(__file__)),
        cases={},
    )
    for key, ticket in PINS.items():
        base = folder / key
        packet = records.data(base / "run.json", ticket)
        config = packet["input"]
        verify(
            packet["script"] == THERMAL
            and packet["job"] == "17804398"
            and packet["key"] == key
            and packet["finished"]
            and not packet["release"]
            and not config["intervention"]
            and config["njsc"] in (2, 3),
            "matched research case",
        )
        rows = record["cases"][key] = {}
        for year in (1961, 1962) if key == "leaf221" else (1961,):
            z, v = (records.load(base, packet, f"{name}-{year}") for name in ("full", "paired"))
            row = rows[str(year)] = section(binary, config, z, v)
            print(key, year, row["n"], row["min_soil_temperature"], row["gain"], row["checks"]["actual"])
    print("profile receipt", records.write(binary.with_suffix(".json"), records.encode(record)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("extract", "read"))
    cli.add_argument("path", type=Path)
    cli.add_argument("--root", type=Path)
    args = cli.parse_args()
    if args.mode == "extract":
        print(records.write(args.path.resolve(), emit(args.root.resolve(strict=True)).encode("ascii")))
    else:
        inspect(args.path)

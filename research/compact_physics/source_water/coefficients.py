"""Independently build the mineral lookup and root modifier before replaying soil events.

Use the pinned z1 used_run.def values, not coefficients from a Compact table.
The event inlet (after infiltration), surface flux and sink remain conditional.
This is not a full ORCHIDEE simulation or a test of the peat branch.
"""

import argparse
import importlib.util
import os
import platform
import re
from pathlib import Path

import numpy as np

from research.compact_physics.renewal import records
from research.compact_physics.source_water import evidence, worker
from research.monthly_coarse_graining.delivery_capture import sha, verify

SOIL = "4f04e8e672584e6ddb3f37cfd048fd2491ca3670c992bbe8ed027289597d641e"
REPLAY = "8fac5fd91a4a6670ba7f0033636521d7557cd46147148439b7acedd755ece2cd"
BINARY = "e75966c1e0f00c0643a16f81effbff643521502455a322860d81cf19a806dd94"
DEPTH = dict(
    n0="CWRR_NKS_N0",
    nk_rel="CWRR_NKS_POWER",
    a0="CWRR_AKS_A0",
    ak_rel="CWRR_AKS_POWER",
    f_ks="KFACT_DECAY_RATE",
    dp_comp="KFACT_STARTING_DEPTH",
    kfact_max="KFACT_MAX",
)
SOILS = dict(
    mcr="VWC_RESIDUAL", mcs_mineral="VWC_SAT", nvan="CWRR_N_VANGENUCHTEN", avan="CWRR_A_VANGENUCHTEN", ks="CWRR_KS"
)


def emit(root):
    from research.compact_physics.renewal import matrix
    from research.compact_physics.source_water import excerpts

    src = excerpts.extract(root, "hydrol.f90", matrix.SOURCE)
    path = root / "fortran_source/ORCHIDEE/src_parameters/constantes_soil_var.f90"
    raw = matrix.read(path, SOIL).decode("latin-1").splitlines()
    const = "\n".join(s.split("!", 1)[0].rstrip() for s in raw[269:273])
    return f"""program build
implicit none
integer,parameter :: nscm_usda=12,nscm=12,nslm=11,kjpindex=1,jv=14,jst=4,imin=1,imax=51,r_std=kind(1d0)
real(8),parameter :: un=1d0,deux=2d0,mille=1d3,undemi=0.5d0
{const}
integer :: ji,jsc,jp,jsl,jiref,njsc(1),id
real(8) :: n0,nk_rel,a0,ak_rel,f_ks,dp_comp,kfact_max
real(8) :: nvan_mod,avan_mod,m,frac,humcste(14),vegetmax_soil(1,14,4)
real(8) :: mcr(12),mcs(1),ks(12),avan(12),nvan(12),znh(11),zz(11)
real(8) :: kfact(11,12),afact(11,12),nfact(11,12),kfact_root(1,11,4)
real(8) :: mc_lin(51,1),k_lin(51,11,1),a_lin(50,11,1),b_lin(50,11,1),d_lin(50,11,1)
read(*,*) id
njsc(1)=id
read(*,*) n0,nk_rel,a0,ak_rel,f_ks,dp_comp,kfact_max
read(*,*) mcr(id),mcs(1),nvan(id),avan(id),ks(id)
read(*,*) humcste(14),znh
vegetmax_soil(1,jv,jst)=un
{src(4066, 4067)}
enddo
{src(4151, 4161)}
{src(4173, 4173)}
{src(4183, 4245)}
{src(1210, 1211)}
{src(1214, 1214)}
{src(1222, 1224)}
{src(1227, 1227)}
{src(1229, 1229)}
write(*,'(2222(ES26.17E3,1X))') kfact_root(1,:,4),a_lin,b_lin,d_lin,k_lin
end program build
"""


def prepare(root, target):
    from research.compact_physics.global_validation import inventory
    from research.compact_physics.source_water import profile_check, replay

    folder = root / inventory.ROOT / evidence.NEW
    cases = records.data(folder / "deploy/cases.json", worker.CASES)["cases"]
    source = emit(root)
    doc = dict(cases={}, code=replay.EXEC, soil=SOIL, program=sha(source.encode("ascii")), release=False)
    for key in evidence.WATER:
        case = cases[key]
        path = folder / "results/nine-01" / case["role"] / key
        record, pin = records.read(path, replay.EXEC, key, "nine", tables=False)
        z = record["input"]
        verify(record["prior"] == case and record["status"] == "complete" and record["job"] == "17804075", "station")
        profile_check.grid(z)
        data = inventory.pinned(root / case["actual"], case["used"]).decode("latin-1").splitlines()

        def value(name):
            (number,) = [
                s.partition("=")[2].split("#", 1)[0].strip()
                for s in data
                if s.partition("=")[0].strip().upper() == name
            ]
            return float(number)

        depth = [value(v) for v in DEPTH.values()]
        materials = [value(f"{v}__{case['njsc']:05d}") for v in SOILS.values()]
        h = value("HYDROL_HUMCSTE__00014")
        verify(
            h == 0.8
            and case["njsc"] == z["njsc"]
            and depth == [z["controls"]["depth"][k] for k in DEPTH]
            and materials == [z["materials"][k] for k in SOILS]
            and z["controls"]["soil_classification"] == "usda",
            "unmatched physical inputs",
        )
        doc["cases"][key] = dict(
            pin=pin, deck=case["used"], id=case["njsc"], depth=depth, soil=materials, humcste=h, znh=z["znh_m"]
        )
    print(records.write(target.with_suffix(".f90"), source.encode("ascii")))
    print(records.write(target.with_suffix(".json"), records.encode(doc)))


def fresh(w, replay, bin_dir, tab):
    text = str(w["id"]) + "\n" + replay.line(w["depth"]) + replay.line(w["soil"]) + replay.line(w["humcste"], w["znh"])
    arr = replay.scalar(bin_dir, "build", text, 1, 2222)[0]
    tables = dict(dz=tab["dz"], njsc=tab["njsc"])
    verify(tab["njsc"].item() == w["id"], "soil index")
    offset = 0
    for name in ("root_k", *replay.TABLES):
        n = tab[name].size
        tables[name] = arr[offset : offset + n].reshape(tab[name].shape, order="F")
        offset += n
    verify(offset == arr.size, "table width")
    return tables


def run(plan, digest):
    home = worker.HOME
    parent = home / "local-01"
    source = worker.quota.RT / "transfer" / worker.TAG / "local-01/replay.py"
    binary = Path.cwd()
    verify(
        re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.getenv("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and binary.parent == home
        and re.fullmatch("tables-[0-9]{2}", binary.name)
        and source.resolve() == source
        and sha(source.read_bytes()) == REPLAY
        and sha((parent / "soil").read_bytes()) == BINARY,
        "test host and local replay",
    )
    spec = importlib.util.spec_from_file_location("original", source)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    doc = records.data(plan, digest)
    cases = worker.inputs()
    verify(
        doc["code"] == replay.EXEC
        and not doc["release"]
        and set(doc["cases"]) == set(evidence.WATER)
        and sha((binary / "tables.f90").read_bytes()) == doc["program"]
        and doc["soil"] == SOIL,
        "program",
    )
    result = dict(
        release=False,
        plan=digest,
        script=sha(Path(__file__).read_bytes()),
        binary=sha((binary / "build").read_bytes()),
        soil=BINARY,
        replay=REPLAY,
        cases={},
    )
    for key, w in doc["cases"].items():
        path = home / "nine-01" / cases[key]["role"] / key
        m = records.data(path / "run.json", w["pin"])
        verify(m["prior"] == cases[key] and m["code"] == replay.EXEC and w["deck"] == cases[key]["used"], "binding")
        tab = records.load(path, m, "tables")
        new = fresh(w, replay, binary, tab)
        diffs = {k: float(abs(a - tab[k]).max()) for k, a in new.items()}
        row = result["cases"][key] = dict(pin=w["pin"], gaps=diffs, new=records.tree_signature(new), events=[])
        if key not in evidence.GROUPS[0]:
            x = records.load(path, m, "events")
            y = replay.fortran(parent, new, x)
            for i, k in enumerate(x["clock"]):
                row["events"].append(
                    dict(
                        k=k,
                        compact=x["soil_balance"][i],
                        fortran=y["remaining"][i],
                        gap=y["remaining"][i] - x["soil_balance"][i],
                        bin_changes=int(np.count_nonzero(y["bin"][i] != x["bin"][i])),
                        tri_abs=abs(y["tri"][i] - x["tri"][i]).max(),
                        bottom=x["bin"][i, -1],
                        implicit=y["implicit"][i],
                        drain=y["init_drain"][i],
                        after=y["corrected"][i],
                        check=y["check_tr"][i],
                    )
                )
        print(key, diffs, len(row["events"]), max((abs(e["gap"]) for e in row["events"]), default=None))
    print("table receipt", records.write(binary / "evidence.json", records.encode(result)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("extract", "read"))
    cli.add_argument("path", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--digest")
    args = cli.parse_args()
    if args.mode == "extract":
        prepare(args.root.resolve(strict=True), args.path.resolve())
    else:
        run(args.path, args.digest)

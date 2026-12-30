"""Literal local HYDROL checks from real, independently integrated dry columns.

Two distinct inlets. At 'layer', the observed total, liquid, incoming
roots and residual flag go straight into the Fortran diagnostics. At
'smooth', use a warm unsaturated tridiagonal output and the observed roots.
C has no original tri tap, so its own replay (never F's state) is labelled.
This is not a Fortran time integration and never writes a simulated state.
"""

import argparse
import io
import os
import platform
import re
import subprocess
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..renewal import matrix, records
from ..source_water import excerpts, profile_check
from . import inputs

LAYOUT = ("mc", "liquid", "shumdiag", "roots", "us", "mm")
TAIL = ("exit_humrel", "growth", "under")
TARGET = (*LAYOUT[:-1], *TAIL)


def emit(root):
    """Reuse the exact observed single-mineral setup of profile_check."""
    src = excerpts.extract(root, "hydrol.f90", matrix.SOURCE)
    setup = profile_check.emit(root).split("read(*,*) n,njsc")[0]
    verify(setup.startswith("program inspect_profile") and "implicit none" in setup, "mineral declarations")
    return (
        setup
        + f"""integer,parameter :: nvm=14
integer :: jv,mode,flag
real(8) :: nroot(1,nvm,11),nroot_tmp(11),humrelv(1,nvm,4),vegstressv(1,nvm,4),us(1,nvm,4,11),pcent(12),pcent_peat
read(*,*) n,njsc
read(*,*) dz
read(*,*) mcr(njsc(1)),mcw,mcf,mcs,pcent(njsc(1))
mcw_mineral(njsc(1))=mcw(1)
mcf_mineral(njsc(1))=mcf(1)
mcs_mineral(njsc(1))=mcs(1)
mask_soiltile=un
soiltile(:,jst)=un
profil_froz_hydro_ns=zero
do j=1,n
 nroot=zero
 us=zero
 read(*,*) mode,flag,mc(1,:,ins),mcl(1,:,ins),nroot(1,14,:)
 if(mode==1)then
  if(maxval(mc(1,:,ins))>=mcs(1))stop 2
{src(7666, 7718)}
{src(7722, 7755)}
{src(6318, 6330)}
 else
  is_under_mcr(1,ins)=flag==1
 endif
{src(6474, 6537)}
{src(6558, 6563)}
{src(6570, 6578)}
 jv=14
{src(6590, 6602)}
{src(6638, 6640)}
{src(6665, 6666)}
{src(6669, 6672)}
{src(6676, 6685)}
{src(6703, 6714)}
{src(6718, 6722)}
 shumdiag=zero
{src(9258, 9270)}
 write(*,'(69(ES26.17E3,1X))') mc(1,:,ins),mcl(1,:,ins),shumdiag(1,:),nroot(1,14,:),us(1,14,ins,:), &
  sm(1,:)-smw_tmp(1,:),humrelv(1,14,ins),vegstressv(1,14,ins),merge(un,zero,is_under_mcr(1,ins))
enddo
end program inspect_profile
"""
    )


def fortran(binary, config, data, roots, *, smooth):
    mat = config["materials"]
    profile_check.grid(config)
    verify(
        config["njsc"] == 1
        and mat["mcr"] == mat["mcw_mineral"] == 0.045
        and mat["pcent"] == 0.8
        and config["flags"]["dyn_nroot_larix"]
        and not config["flags"]["NEW_WATSTRESS"],
        "observed dry mineral branch",
    )
    n = len(roots)
    mc = data["tri" if smooth else "mc"]
    verify(
        n > 0 and (not smooth or mc.max() < mat["mcs_mineral"]) and roots.shape == mc.shape == (n, 11), "layer inputs"
    )
    verify(np.all(roots[:, 0] == 0) and np.all(roots >= 0), "first node is excluded")
    text = f"{n} {config['njsc']}\n" + profile_check.real_line(config["dz_mm"])
    text += profile_check.real_line(mat[k] for k in ("mcr", "mcw_mineral", "mcf_mineral", "mcs_mineral", "pcent"))
    x = np.column_stack([np.full(n, int(smooth)), data["under"], mc, data["liquid"], roots])
    verify(x.shape == (n, 35) and np.isfinite(x).all(), "finite inputs")
    buf = io.StringIO()
    np.savetxt(buf, x, fmt=["%d", "%d"] + ["%.17g"] * 33)
    inp = (text + buf.getvalue()).encode()

    def run():
        return subprocess.check_output([str(binary)], input=inp, timeout=90)

    raw = run()
    verify(raw == run(), "Fortran repeat")
    y = np.fromstring(raw.decode(), sep=" ").reshape(n, 69)
    verify(np.isfinite(y).all() and np.isin(y[:, -1], [0, 1]).all(), "local Fortran columns")
    return {k: y[:, 11 * i : 11 * i + 11] for i, k in enumerate(LAYOUT)} | {k: y[:, 66 + i] for i, k in enumerate(TAIL)}


def process(binary, home, token, log):
    m = records.data(home / "run.json", token)
    verify(m["matched"] and m["status"] == "probe" and not m["teacher"] and not m["release"], "unmatched observation")
    label = m["key"] + "-" + str(m["year"])
    pair = records.load(home, m, "paired-" + str(m["year"]))
    report = {}
    arrays = {"clock": pair["clock"]}
    for name in ("native", "compact"):
        side = records.load(home, m, name)
        np.testing.assert_array_equal(side["clock"], pair["clock"])
        own = profile_check.take(side, "actual.")
        replay = profile_check.take(pair, "replay." + name + ".")
        roots = side["full.fast.soil.soil.roots"]
        for tag in ("layer", "smooth"):
            sample = np.ones(len(roots), bool)
            source = own
            if tag == "smooth":
                if name == "compact":
                    source = replay
                # CWRR frozen fraction is identically zero outside the
                # 2 K transition. Oversaturation and imposed WTD are excluded.
                sample = (side["full.fast.thermal.ptn"].min((1, 2, 3)) > 274.15) & (
                    source["tri"].max(1) < m["input"]["materials"]["mcs_mineral"]
                )
                np.testing.assert_allclose(source["mc"][sample], source["liquid"][sample], rtol=0, atol=1e-15)
            selected = {k: source[k][sample] for k in ("liquid", "mc", "under", *(("tri",) if tag == "smooth" else ()))}
            result = fortran(binary, m["input"], selected, roots[sample], smooth=tag == "smooth")
            target = name + "." + tag
            data = {k: y[sample] for k, y in source.items() if k in TARGET}
            clocks = pair["clock"][sample]
            arrays[target + ".clock"] = clocks
            metrics = {}
            for k, y in result.items():
                arrays[target + "." + k] = y
                if k not in data:
                    continue
                err = abs(data[k] - y)
                delta = err.reshape(len(err), -1).max(1)
                changes = np.any(((y > 0) != (data[k] > 0)).reshape(len(y), -1), axis=1)
                metrics[k] = dict(
                    peak=delta.max(),
                    peak_k=clocks[delta.argmax()],
                    over_abs=np.count_nonzero(err > 1e-8),
                    switches=clocks[changes].tolist(),
                )
            check = abs(source["mc"][sample] - own["mc"][sample])
            report[target] = dict(
                count=len(clocks),
                own_profile_peak=check.max(),
                source="C_self_replay" if source is replay else "observed",
                metrics=metrics,
                repeat=True,
                signature=records.tree_signature(result),
            )
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    digest = records.write(log / (label + ".npz"), buf.getvalue())
    return dict(
        label=label,
        pin=token,
        contents=records.tree_signature(arrays),
        file=digest,
        checks=report,
        clocks=len(arrays["clock"]),
    )


def inspect(root, pin, rev):
    spec = records.data(inputs.TRANSFER / "literal-cases.json", pin)
    folder = inputs.OUTPUT / root
    binary = folder / "check"
    verify(
        re.fullmatch("literal-[0-9]{2}", root)
        and re.fullmatch("ibtest0[1-4]", platform.node().split(".")[0])
        and not os.getenv("SLURM_JOB_ID")
        and len(os.sched_getaffinity(0)) == 1
        and folder.resolve() == folder
        and binary.resolve() == binary
        and Path.cwd() == inputs.WORK.with_name(inputs.TAG + "-" + rev[:12]),
        "one test core",
    )
    verify(
        sha((folder / "check.f90").read_bytes()) == spec["digest"]
        and len(spec["cases"]) == 5
        and spec["source"] == matrix.SOURCE,
        "source",
    )
    cases = {}
    for p, token in spec["cases"].items():
        path = inputs.OUTPUT / p
        verify(
            path.resolve() == path
            and path.is_relative_to(inputs.OUTPUT)
            and path.parent.name in ("focus-01", "january-02", inputs.TAG),
            "source path",
        )
        tag = path.name
        cases[tag] = process(binary, path, token, folder)
        print("checked", tag, cases[tag]["clocks"], flush=True)
    doc = dict(
        manifest=pin, code=rev, source=spec["digest"], binary=sha(binary.read_bytes()), cases=cases, release=False
    )
    out = records.write(folder / "run.json", records.encode(doc))
    print("sealed", out, flush=True)


def read(folder, token):
    doc = records.data(folder / "run.json", token)
    verify(
        not doc["release"]
        and doc["source"] == sha((folder / "check.f90").read_bytes())
        and doc["binary"] == sha((folder / "check").read_bytes()),
        "compiler pins",
    )
    verify(len(doc["cases"]) == 5, "scope")
    for spec in doc["cases"].values():
        verify(re.fullmatch(r"\d{3}\.0-\d{3}\.0-\d{4}", spec["label"]), "identity")
        raw = folder / (spec["label"] + ".npz")
        verify(sha(raw.read_bytes()) == spec["file"], "observation pin")
        with np.load(raw, allow_pickle=False) as f:
            verify(records.tree_signature(dict(f)) == spec["contents"], "source control readback")
    return doc


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=("emit", "run", "read"))
    a.add_argument("home")
    a.add_argument("pin")
    a.add_argument("rev", nargs="?")
    opt = a.parse_args()
    if opt.action == "emit":
        print(records.write(Path(opt.pin).resolve(), emit(Path(opt.home).resolve()).encode("ascii")))
    elif opt.action == "run":
        inspect(opt.home, opt.pin, opt.rev)
    else:
        print("verified", list(read(Path(opt.home).resolve(), opt.pin)["cases"]))

"""Verify extant, independently cold-started daily references. A daily series never supplies process labels."""

import csv

import numpy as np

from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import multisoil_restart as restart
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import domain, experiment, scope
from ..atlas import source
from . import inventory, pilot, registry

# 17 complete Linux training chains. 00 is two years, 03 and 33 are recovery-only.
# No other remote record (including development or diagnostic outputs) is read.
LINUX = {
    "315.0-097.0": ("native-01", "e69b2c7f150e5962e5f9146814e680e7cf01c8664e68394e525fe6577d05becd"),
    "291.0-087.0": ("native-23", "c3320dc48d458cf606dac234de5b183fd7605813c36504a4129e51b6c99b32b6"),
    "231.0-115.0": ("native-24", "7cea591af43175ae713b01cbb3b3364f49bbbcc38c0974342bc230e3dda9f0ee"),
    "307.0-075.0": ("native-25", "9b5fa76aac27968ef59c8299647213f0dacc6be3e0d3d15128c48f6b6af08c6d"),
    "325.0-103.0": ("native-26", "5a3ef397ab2acffcca587b9e4edc765e77f3beb4caa407ba2ec6f25c5b620967"),
    "109.0-107.0": ("native-27", "0e2b09aa624bd6b6c9f1e30b3beb5098f4b4f12b0c6510633001c14b05e606ec"),
    "255.0-101.0": ("native-28", "4f4c0915e818ca91648a8c9f8716edbbbab13d17518eb22ff6f40276d644bd4e"),
    "277.0-105.0": ("native-29", "6b32e4eb7873a076406f879d105a1d150eff21ef44856264984a59c015f03697"),
    "221.0-107.0": ("native-30", "ef00e8c5a7a575b968f0e189d17cdf87b0af2b515d4279340fdb63203bb972ef"),
    "225.0-101.0": ("native-31", "038e22d2ae87d3fbab14fcaf15fa7be21eb6f45dfaf2f43b0ca6187211bbe2c2"),
    "331.0-085.0": ("native-32", "77a7bde61cfcbe8cc207d5ac5c61723978ad93c91230de80035418363796232a"),
    "291.0-089.0": ("native-34", "6f15be59cc1b1321c6ab273d8a6be09b5eaca6f115acbff5bca611cf6cb95ee8"),
    "247.0-115.0": ("native-35", "2d607829efc0486bd97f1fab1f11265e2a16bd324e903847c916ed296aa97b41"),
    "287.0-107.0": ("native-36", "e7cac9efab98cad23446aeacfaaf7cf4b56d5b53ebff035d785bf72dccd029b9"),
    "239.0-115.0": ("native-37", "23db61be02dc5ec4c8cd27d620355087c2c7dc33054c28863b60c60598b0e42e"),
    "103.0-109.0": ("native-38", "018cc2300b5d1a2c6a495e4167ce18c29597eb514a351cf472588b89aeef2cd2"),
    "281.0-091.0": ("native-39", "a82012d9b9aab45d403980a59de0128daf960d98106203634efab64666a84e6d"),
}

JOINT = "d415d5496391079c7f08468ba40c016aafae4401c993ce1b308db2ce85bcba66"


def origins(root, stations):
    out = {}
    for s, v in stations.items():
        if s in scope.ATLAS:
            name, pin = scope.ATLAS[s]
            verify(pin == v["reference"], "wrong Compact control")
            out[s] = source.OUT / name, pin
        else:
            d5 = s in scope.D5
            table = "MULTISOIL_RUNS.tsv" if d5 else "EXPAND_RUNS.tsv"
            with (common.HERE / table).open(encoding="utf8") as f:
                (x,) = [
                    a
                    for a in csv.DictReader(f, delimiter="\t")
                    if a["site"] == s and a["stage"].startswith("native-") and a["stage"][7:].isdigit()
                ]
            verify(x["receipt" if d5 else "sha256"] == v["reference"], "different reference control")
            out[s] = (
                source.HOME.parent / ("multisoil_631620da" if d5 else "expand_837c9fb5") / "sites" / s / x["stage"],
                v["reference"],
            )
    for x in registry.table(registry.fixed("JOINT_USE.tsv"), JOINT):
        if x["provider"] == "joint_ac0e292d":
            out[x["site"]] = source.HOME.parent / x["provider"] / "sites" / x["site"] / "native-01", x["native"]
    for s, pair in pilot.TRIALS.items():
        home = source.HOME / "sites" / s
        receipt = store.sealed(root / home / "pairs-01", pair)[0]
        verify(receipt["site"] == s and receipt["full"] and receipt["through"] == 2010, "bad trial")
        out[s] = home / "native-02", receipt["native"]
    for s, (tag, pin) in LINUX.items():
        out[s] = source.HOME / "remote" / tag, pin
    verify(len(out) == 45 and out.keys() <= source.roster().keys(), "unexpected full-model coverage")
    return out


def chain(root, s, path, pin, weather):
    """Hash both restart packets and all ten daily fields. Never deserialize executables."""
    d = root / path
    r = store.sealed(d, pin)[0]
    linux = s in LINUX
    item = r["job"] if linux else r
    proof = item["paper"]
    library = r["runtime"]
    platform = "Linux" if linux else "Windows"
    verify(
        r["physics"] == source.PHYSICS
        and r["site"] == item["site"] == proof["site"] == s
        and library["platform"][0] == platform
        and library["backend"] == "cpu"
        and library["x64"]
        and not library["disable_jit"]
        and library["source_sha256"] == store.PACKAGE
        and r["last_clock"] == 876000
        and list(r["years"]) == list(map(str, store.YEARS))
        and item["njsc"] == int(source.roster()[s]["njsc"]),
        "wrong reference scope " + s,
    )
    if linux:
        verify(
            item["role"] == "train"
            and item["through"] == 2010
            and r["protocol"] == source.PLAN
            and r["mode"] == "full"
            and r["plan"]
            and item["index"] == int(path.name[-2:]),
            "not a training chain",
        )
    with registry.registration(root, s):
        p, local = common.paper(root, s)
    verify(
        all(p[k] == proof[k] for k in ("parameter_readback", "arjv", "original_sha", "used_sha", "config", "restart")),
        "mismatched reference parameters " + s,
    )
    deck = (d / "1961/used_run.def").read_bytes()

    def imposed(b):
        verify(b"\nIMPOSE_VEG = y\n" in b, "vegetation mask")
        (line,) = [v for v in b.splitlines() if v.startswith(b"VEGETATION_FILE = ")]
        return b.replace(line, b"VEGETATION_FILE = ")

    verify(imposed(deck) == imposed(local), "unexpected deck differences " + s)
    prior, stock, series = "-", 0.0, []
    for y in store.YEARS:
        folder = d / str(y)
        prior, m, _ = restart.validate(folder, proof, y, prior, item["njsc"])
        forcing = [m["forcing_sha256"], m["co2"]]
        verify(
            prior == r["years"][str(y)]
            and weather.setdefault(str(y), forcing) == forcing
            and m["fields"] == list(hybrid_run.FIELDS),
            "different forcing, clock or fields " + s,
        )
        a = np.load(folder / "days.npy", allow_pickle=False)
        verify(a.shape == (365, 10) and a.dtype == np.float64, "daily payload")
        np.testing.assert_array_equal(a[0], [m["first"][k] for k in hybrid_run.FIELDS])
        np.testing.assert_allclose(m["initial"], stock, rtol=0, atol=1e-10)
        if y == 1961:
            c = m["cold"]
            verify(
                c["mode"] == "cold_start_no_restart"
                and c["first_istp"] == 1
                and c["initial_carbon"] == m["initial"] == c["pre_main_lai"] == 0
                and c["pre_main_veget"] == 1,
                "bad cold origin",
            )
        stock = a[-1, 6]
        series.append(a)
    a = np.concatenate(series)
    domain.Series("full_jax", pin, 1, 876000, a).check("full_jax", pin)
    audit = hybrid_run.audit(a, 0.0)
    return dict(
        site=s,
        source=path.as_posix(),
        reference=pin,
        platform=platform,
        producer=r.get("git", r.get("commit")),
        native_deck=proof["deck"],
        annual_last=prior,
        daily_bytes_sha=sha(a.tobytes()),
        days=len(a),
        fields=10,
        gpp_negative=int((a[:, 0] < 0).sum()),
        gpp_zero=audit["gpp_zeros"],
        **audit["closure"],
        continuous_labels=False,
    ), a


def run(args, r):
    db, _ = registry.check_source(args, r)
    stations, _, _ = inventory.before(args.root)
    paths = origins(args.root, stations)
    result = []
    weather = {}
    for s, (path, pin) in sorted(paths.items()):
        row, _ = chain(args.root, s, path, pin, weather)
        result.append(row)
    r.update(
        references=inventory.write(args.output / "daily.tsv", result),
        drivers=weather,
        selected=registry.STATIONS,
        joint=JOINT,
        days=18250,
        fallback_labels=0,
    )
    db.finish()
    print(r["references"], flush=True)


if __name__ == "__main__":
    experiment.execute(run)

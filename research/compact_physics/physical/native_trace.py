"""Triangulate the three approved training-site events with archived Fortran observations.

Read-only replay of stored *measurements*. No JAX computation, joining model
states, solving a column, or extending a partial observation to a full year.
F = full JAX, C = Compact, B = observed Fortran (separate jobs/machines).
"""

import argparse
import gzip
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..renewal import records
from . import event_detail, pairs, route_audit

OBS = {
    1983: (
        "181.0-097.0",
        "focus-01/181.0-097.0-1983",
        "cf7ae3d43b2dd004f6690614aee6f1da80ce35eaba2a7ffd6309eddd62342804",
        "7f0eb718b51cfa9c640edda11696ae30cadb3b90dc2d225d30acc09c5d7d2155",
    ),
    1984: (
        "181.0-097.0",
        "focus-01/181.0-097.0-1984",
        "12ed0581d520a917e16ab69d35b225fe03291f6fed970ea4896d56d076796441",
        "ea2511e4a59dcb5774fdd0bd75308796ba563a4d8c95c77f0919e0afe278e6a0",
    ),
    1962: (
        "231.0-115.0",
        "dry-231-02",
        "20cadc628b1d796a5abd63e272a2beac375d7aa121dff9b9f31e228b3f298dcd",
        "d8d29271a5ba4a04826730e69b141c01e346b1e14b0022559cf038e9d81c0476",
    ),
    1968: (
        "185.0-097.0",
        "january-02/185.0-097.0-1968",
        "578b14083dbd5fbb812cebe1e3a5c435b79fdfd68c8c4615e617d6ed9beaaabf",
        "331619e9e713bee2a9a2dcfe8e15e12b989b7697f35f65e8e00658f9b897da15",
    ),
}
TAGS = ("gpp", "npp", "maint", "growth")
HYDRO_KEY = ("mc", "liquid", "roots", "us", "exit_humrel", "humrel", "gpp", "growth")


def settings(raw, inp, co2):
    expected = dict(
        inp["flags"],
        DT_SECHIBA=1800.0,
        NVM=14,
        ATM_CO2=co2,
        TIDES=False,
        CHECK_CWRR2=False,
        READ_TIDE=True,
        READ_SALINITY=True,
    )
    expected.update({k + "__00014": v for k, v in inp["effective"].items()})
    found = {}
    for line in raw.decode("latin-1").splitlines():
        tag, sep, value = line.strip().partition("=")
        name = tag.strip()
        if name in expected and sep:
            v = value.strip()
            verify(name not in found, "duplicate effective key " + name)
            found[name] = {"TRUE": True, "FALSE": False}[v] if isinstance(expected[name], bool) else float(v)
    verify(expected == found and inp["effective"] == inp["executed"], "effective setup differs")
    return found


# Positions in native1/incoming/observer.patch. The actual znt(:) spans
# 32 thermal levels on this build; count the last three water arrays from
# the right. Never assign 11 to znt based on the template schema.
def read_181(data, year):
    result = defaultdict(list)
    root = []

    def row(key):
        return np.asarray(result[key], dtype=float)

    for raw in data:
        phase, _, tail = raw.lstrip().partition(b" ")
        if phase == b"RS_ROOT_IN":
            r = tail.split()
            verify(
                len(r) == 151 and r[1:5] == [b"4", b"1", b"11", b"T"] and r[6:11] == [b"T", b"F", b"T", b"F", b"T"],
                "root input",
            )
            verify(float(r[15]) == 1.0e-8 and float(r[17]) == 1 and float(r[18]) == 1, "threshold or tile")
            # k, under, sm, smw_tmp, input nroot, total, liquid
            root.append([r[0], int(r[5] == b"T"), *r[20:31], *r[53:64], *r[-33:]])
            verify(r[5] in (b"T", b"F"), "invalid residual flag")
        elif phase == b"RS_ROOT_OUT":
            r = tail.split()
            verify(len(r) == 27 and r[1] == b"4" and r[2] in (b"T", b"F"), "output width")
            result["out"].append([r[0], int(r[2] == b"T"), *r[3:]])
        elif phase in (b"RS_HY_OUT", b"RS_DIFF_OUT", b"RS_DIFF_IN", b"MR_DAY_END"):
            result[phase].append(tail.split())
    a = np.array(root, dtype=float)
    b = row("out")
    c, d, e, g = map(row, (b"RS_HY_OUT", b"RS_DIFF_IN", b"RS_DIFF_OUT", b"MR_DAY_END"))
    off = (year - 1961) * 17520
    for k in (a, b, c, d, e):
        np.testing.assert_array_equal(k[:, 0], off + np.arange(1, 17521))
    np.testing.assert_array_equal(g[:, 0], off + 48 * np.arange(1, 366))
    np.testing.assert_array_equal(a[:, 1], b[:, 1])
    np.testing.assert_array_equal(b[:, 2], c[:, 3])
    np.testing.assert_array_equal(b[:, 3], c[:, 4])
    np.testing.assert_array_equal(b[:-1, 4:15], a[1:, -33:-22])
    np.testing.assert_array_equal(c[:-1, 3], d[1:, 1])
    return dict(
        clock=a[:, 0].astype(int),
        under=a[:, 1],
        mc=a[:, -22:-11],
        liquid=a[:, -11:],
        mm=a[:, 2:13] - a[:, 13:24],
        roots=b[:, 4:15],
        us=b[:, 15:26],
        exit_humrel=c[:, 3],
        growth=c[:, 4],
        transpir=c[:, 5],
        humrel=d[:, 1],
        ccanopy=d[:, 5],
        swdown=d[:, 6],
        salinity=d[:, 21],
        gpp=e[:, 1],
        daily=g[:, [2, 5, 3, 4]],
    )


def read_231(home):
    path = home / "observed/231.0-115.0/1962"
    info = records.data(path / "observations.json", "6b1cd0953360000dccc0f6173954d2b74b41c44202875cb308b66cc385979066")
    verify(info["job"] == 132976885 and info["half_steps"] == 17520 and info["day_steps"] == 365, "231 site")
    verify(sha((path / "obs.npz").read_bytes()) == info["sha"], "231 digest")
    pair = records.data(path / "pair.json", "ac8cdf3cd9df9f5cc5a56e5f68894d16e561f48d393ca682a7e6c6f1211d4049")
    verify(all(a["values_equal"] for a in pair.values()), "231 Fortran A/B")
    with np.load(path / "obs.npz", allow_pickle=False) as x:
        root = "RS_ROOT_IN__"
        out = "RS_ROOT_OUT__"
        hy = "RS_HY_OUT__"
        sky = "RS_DIFF_IN__"
        end = "MR_DAY_END__"
        clocks = np.arange(17521, 35041)
        for tag in (root, out, hy, sky, "RS_DIFF_OUT__"):
            np.testing.assert_array_equal(x[tag + "k"], clocks)
        np.testing.assert_array_equal(x[end + "k"], clocks[47::48])
        np.testing.assert_array_equal(x[root + "nroot"][1:], x[out + "nroot"][:-1])
        np.testing.assert_array_equal(x[root + "is_under_mcr"], x[out + "is_under_mcr"])
        verify(np.all(x[root + "min_sechiba"] == 1e-8), "source supply threshold")
        np.testing.assert_array_equal(x[out + "humrelv"], x[hy + "humrel"])
        np.testing.assert_array_equal(x[hy + "humrel"][:-1], x[sky + "humrel"][1:])
        for k, v in (
            ("jst", 4),
            ("njsc", 1),
            ("nslm", 11),
            ("peat_hydro", 0),
            ("dyn_nroot_larix", 1),
            ("new_watstress", 0),
        ):
            verify(np.all(x[root + k] == v), "unexpected mode")
        return dict(
            clock=clocks,
            under=x[root + "is_under_mcr"],
            mc=x[root + "mc"],
            liquid=x[root + "mcl"],
            mm=x[root + "sm"] - x[root + "smw_tmp"],
            roots=x[out + "nroot"],
            us=x[out + "us"],
            exit_humrel=x[hy + "humrel"],
            growth=x[hy + "vegstress"],
            transpir=x[hy + "transpir"],
            humrel=x[sky + "humrel"],
            ccanopy=x[sky + "ccanopy"],
            swdown=x[sky + "swdown"],
            salinity=x[sky + "salinity"],
            gpp=x["RS_DIFF_OUT__gpp"],
            daily=np.column_stack([x[end + k] for k in ("gpp_daily", "npp", "resp_maint", "resp_growth")]),
        )


def archived(root, y, m, info):
    site, _, _, digest = OBS[y]
    fn = root / "main-physics-20261229/whole-site-evidence"
    early = root / "main-physics-20261227/native-seven-early"
    if y == 1962:
        arch = early / "cancon/receipts/fetch01.tar"
        member = "result-231-B-1962-132976885.tar.gz"
        code = "231"
        pos = (51, 25)
        info.update(job=132976885)
    else:
        arch = fn / "native1/operations/fetch24.tar"
        member = f"result-{site}-B-{y}-133186605.tar.gz"
        code = site
        pos = (1, 7)
        check = fn / "native1/incoming/observer.patch"
        verify(
            sha(check.read_bytes()) == "b11412097a3ddb7330c3449d3413dd5ad48a9724356e96a97fb2ade65cba30f6", "observer"
        )
        info.update(job=133186605)
    with tarfile.open(arch, mode="r:") as pkg:
        raw = pkg.extractfile(member).read()
    verify(sha(raw) == digest, "station member digest")
    step = (y - 1961) * 17520
    met = m["input"]["weather"][y - 1961]
    header = used = obs = None
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r|gz") as tar:
        for q in tar:
            tag = Path(q.name).name
            if tag == "stage.json":
                header = json.loads(tar.extractfile(q).read())
            elif tag == "used_run.def":
                source = tar.extractfile(q).read()
                used = settings(source, m["input"], met["co2"])
                info["used_sha"] = sha(source)
                if y == 1962:
                    obs = read_231(early)
                    break
            elif tag == "observations.log.gz":
                with gzip.GzipFile(fileobj=tar.extractfile(q)) as stream:
                    obs = read_181(stream, y)
                break
    verify(
        used and header and obs and header["site"] == code and header["arm"] == "B" and header["year"] == y,
        "observation identity",
    )
    h = header["start"]
    verify(
        h["source_step"] == step
        and h["files"] == 3
        and h["source_seconds"] == step * 1800
        and (h["longitude"], h["latitude"]) == pos
        and header["first_step"] == step + 1
        and header["last_step"] == step + 17520
        and float(header["co2_ppm"]) == met["co2"]
        and header["forcing_sha256"] == met["original_sha"],
        "source time or driver",
    )
    info.update(
        archive=arch.relative_to(root).as_posix(),
        member=member,
        used_keys=len(used),
        annual=header["original_annual_sha256"],
    )
    return obs


def day185(root, m, info):
    """R185_* job 129741714 (day) and 129720593 (year) share all three January files."""
    s = root / "main-physics-20261202/185-first-day-and-strict-followup/185-native/raw-129741714/B/1968"
    y = root / "main-physics-20261201/first-eight-185-native-execution/v2-execution/raw-129720593/B/1968"
    log = (s / "out_orchidee_0000").read_bytes()
    verify(sha(log) == OBS[1968][-1], "original G0 log")
    met = m["input"]["weather"][7]
    d = records.data(
        root / "main-physics-20261202/185-root-and-water-controls/restore1968/root-intervention.json",
        "c7e4eb92b0dcc197a679520d4847ead848690b8dd9571ed96bce95c4579c6441",
    )
    verify(
        met["original_sha"] == d["forcing"]["sha256"]
        and d["native_seed"]["sha256"] == sha(log)
        and m["input"]["forcing_indices"] == [[92, 41]],
        "original CRUNCEP",
    )
    for name in ("driver", "sechiba", "stomate"):
        n = name + "_start.nc"
        verify((s / n).read_bytes() == (y / n).read_bytes(), "different January " + n)
        info[n] = sha((s / n).read_bytes())
    for col, dir_, pin in (
        ("short", s, "7f2cfe8b6308bec64120f74793bd56a3a2b1ab7262ddc6422266fd1c6ffd5004"),
        ("full", y, "915b7ee8682a0aaac77dc848ece42e4519d1c25bbb195d63b6a8d614bab7fc67"),
    ):
        content = (dir_ / "used_run.def").read_bytes()
        verify(sha(content) == pin, "used_run in " + col)
        info["used_" + col] = pin
        info["used_keys"] = len(settings(content, m["input"], met["co2"]))
    rows = defaultdict(list)
    for line in log.splitlines():
        tokens = line.split()
        if len(tokens) > 1 and tokens[0].startswith(b"R185_"):
            rows[tokens[0][5:].decode()].append(tokens[1:])

    def read(name, width):
        obs = rows[name][:48]
        verify(len(obs) == 48 and all(len(x) == width for x in obs), "width " + name)
        np.testing.assert_array_equal([int(x[0]) for x in obs], np.arange(122641, 122689))
        return np.array([[v if v not in (b"T", b"F") else int(v == b"T") for v in r] for r in obs], dtype=float)

    driver = read("DRIVER", 27)
    hy = read("HY_OUT", 48)
    rt = read("HY_ROOT", 66)
    photo = read("DIFF_IN", 22)
    en = read("EN_IN", 13)
    verify(
        np.all(driver[:, 6] == 1800)
        and np.all(driver[:, 8:10] == [5.0, 7.0])
        and np.all(rt[:, 1:4] == [4, 1, 1])
        and np.all(rt[:, 5:9] == [0, 0, 1, 1]),
        "185 active site",
    )
    np.testing.assert_array_equal(photo[1:, 6], hy[:-1, 9])
    np.testing.assert_array_equal(hy[:, 9], rt[:, 9])
    # hydrol.f90:6735,6736 both external aliases store the TOTAL profile.
    np.testing.assert_array_equal(hy[:, 11:22], hy[:, 22:33])
    first = np.array(rows["DAY_END"][0], dtype=float)
    year = records.data(y / "observation.json", "08737fe6990c89a08bf4f05c384d0c838495c0019d00c6f5459d531410d6a180")
    obs, turn, begin = [np.asarray(year[t], dtype=float) for t in ("DAILY_OUT", "TURN_IN", "DIFFUCO_IN")]
    np.testing.assert_array_equal(obs[:, 0], 122640 + 48 * np.arange(1, 366))
    np.testing.assert_array_equal(begin[:, 0], obs[:, 0] - 47)
    verify((begin[:, 3] == met["co2"]).all(), "year CO2")
    np.testing.assert_array_equal(first[:9], obs[0, :9])
    np.testing.assert_array_equal(first[9:11], turn[0, 2:4])
    np.testing.assert_array_equal(turn[:, 1], obs[:, 3])
    info.update(
        job="129741714+129720593",
        archive=s.relative_to(root).as_posix(),
        member="out_orchidee_0000",
        annual=y.relative_to(root).as_posix(),
    )
    return dict(
        clock=rt[:, 0].astype(int),
        under=rt[:, 4],
        mc=hy[:, 11:22],
        mm=rt[:, 11:22] - rt[:, 22:33],
        roots=rt[:, 44:55],
        us=rt[:, 55:66],
        exit_humrel=hy[:, 9],
        growth=hy[:, 10],
        transpir=rt[:, 10],
        humrel=photo[:, 6],
        swdown=driver[:, 10],
        salinity=photo[:, 17],
        ccanopy=photo[:, 5],
        gpp=en[:, 1],
        daily=np.column_stack([obs[:, 2:4], turn[:, 2:4]]),
    )


def trace(out, spec, actual, expected, clock):
    """Summarize signed errors and all strictly positive support switches."""
    a, b = actual, expected
    verify(a.shape == b.shape and len(a) == len(clock) and np.isfinite(a).all() and np.isfinite(b).all(), "comparison")
    diff = a.astype(float) - b.astype(float)
    flip = (a > 0) != (b > 0)
    changed = np.any(flip.reshape(len(a), -1), 1)
    peak = np.unravel_index(abs(diff).argmax(), diff.shape)

    def first(q):
        i = np.flatnonzero(q)
        return None if not len(i) else int(clock[i[0]])

    out["summary"].append(
        dict(
            **spec,
            count=a.size,
            peak=abs(diff[peak]),
            peak_k=clock[peak[0]],
            first_gt_1em8=first(np.max(abs(diff).reshape(len(diff), -1), 1) > 1.0e-8),
            first_switch=first(changed),
            switches=np.count_nonzero(flip),
            zero_mismatch=np.count_nonzero((a == 0) != (b == 0)),
            model_negative=np.count_nonzero(a < 0),
            fortran_negative=np.count_nonzero(b < 0),
            steps=changed.sum(),
            mae=abs(diff).mean(),
            mean=diff.mean(),
            signed_sum=diff.sum() if spec["scope"] == "daily" else None,
            abs_sum=abs(diff).sum() if spec["scope"] == "daily" else None,
        )
    )


def gates(out, meta, data):
    """DIFFUCO 2358–62: supply is one prerequisite, not the entire test."""
    clock = data["B"]["clock"]
    masks = {}
    for name, bound in (("humrel", 1e-8), ("exit_humrel", 1e-8), ("gpp", 0.0)):
        states = {arm: data[arm][name] > bound for arm in ("B", "F", "C")}
        masks[name] = np.zeros(len(clock), dtype=bool)
        for a, b in (("F", "B"), ("C", "B"), ("F", "C")):
            different = states[a] != states[b]
            masks[name] |= different
            out["gates"].append(
                dict(
                    site=meta["key"],
                    year=meta["year"],
                    field=name,
                    above=bound,
                    left=a,
                    right=b,
                    count=len(clock),
                    different=different.sum(),
                    first=route_audit.first(clock, different),
                    left_only=(states[a] & ~states[b]).sum(),
                    right_only=(states[b] & ~states[a]).sum(),
                )
            )
    signed = np.stack([x["gpp"] for x in data.values()])
    zero = np.any(signed == 0, axis=0) & np.any(signed != 0, axis=0)
    for i in np.flatnonzero(masks["humrel"] | masks["exit_humrel"] | masks["gpp"] | zero):
        detail = route_audit.index(meta, clock, i)
        detail["zero_gpp_diff"] = zero[i]
        detail.update({name + "_diff": row[i] for name, row in masks.items()})
        for arm, v in data.items():
            detail.update({arm + "_" + k: v[k][i] for k in masks})
        out["turns"].append(detail)


def compare(out, campaign, root, y):
    site, folder, pin, digest = OBS[y]
    base = campaign / folder
    m = records.data(base / "run.json", pin)
    entry = m["input"]
    verify(
        m["matched"]
        and m["key"] == entry["key"] == site
        and entry["role"] == "train"
        and m["year"] == y
        and entry["njsc"] == 1
        and not m["teacher"]
        and not m["release"],
        "unmatched station",
    )
    met = entry["weather"][y - 1961]
    spec = dict(site=site, year=y)
    proof = dict(**spec, probe=pin, log_or_member=digest, original_sha=met["original_sha"], co2=met["co2"])
    b = day185(root, m, proof) if y == 1968 else archived(root, y, m, proof)
    n = (y - 1961) * 17520
    weather = records.load(base, m, "paired-" + str(y))
    clock = weather["clock"]
    index = clock - 1 - n
    np.testing.assert_array_equal(b["clock"][index], clock)
    verify(np.all(b["ccanopy"] == met["co2"]), "effective CO2")
    sal_error = abs(b["salinity"] - entry["salinity"]).max()
    verify(sal_error < 1.0e-10, "salinity or unit")
    sw = weather["air.swdown"] - b["swdown"][index]
    gap = abs(b["gpp"].reshape(-1, 48).sum(axis=1) - b["daily"][: len(b["clock"]) // 48, 0])
    verify(gap.max() < 1e-10, "Fortran daily GPP phase")
    proof.update(
        B_steps=len(b["clock"]),
        B_days=len(b["daily"]),
        salinity_peak=sal_error,
        sw_selected=len(sw),
        sw_peak=abs(sw).max(),
        B_gpp_reduce=gap.max(),
    )
    out["provenance"].append(proof)
    trajectory = dict(B=b["daily"])
    traces = dict(B={k: v[index] for k, v in b.items() if k != "daily"})
    begin = 0 if y == 1968 else 48
    matched = {"B": {k: b[k][begin:] for k in ("clock", "humrel", "exit_humrel", "gpp")}}
    if y == 1968:
        fhome = campaign / "paired-01" / site
        nf = records.data(fhome / "run.json", "0277580a144418bf744f6a61204922f7cf54a4d318dc195fc04e3fd2bcf44b88")
        verify(
            nf["site"] == site and nf["code"] == pairs.CODE and nf["success"] and nf["through"] == 2010, "full history"
        )
        f = pairs.reference.pkg.read_npz(fhome / "y-1968.npz", nf["files"]["y-1968"])["days"]
        chome, token = pairs.earlier(campaign, site)
        cm = records.data(chome / "run.json", token)
        c = records.load(chome, cm, "history")["days"][7 * 365 : 8 * 365]
        # focus.compact_inputs binds the full cold prefix through this year.
        # Three water-campaign annotations only exist on the 50-year owner.
        prior = cm["input"]
        verify(
            cm["status"] == "complete"
            and cm["through"] == 2010
            and m["compact"] == token
            and cm["key"] == site
            and set(prior) - set(entry) == {"group", "previous", "old_k"}
            and prior["group"] == "water"
            and prior["previous"] == "soil_balance"
            and prior["old_k"] == 211489
            and entry == {k: (prior[k][:8] if k == "weather" else prior[k]) for k in entry}
            and nf["files"]["y-1968"] == m["native_inputs"]["expected"],
            "Compact history",
        )
        proof.update(annual_C=token)
    else:
        both = records.load(base, m, "continuous")
        f, c = both["daily.native"], both["daily.compact"]
        np.testing.assert_array_equal(b["clock"][48:], both["clock"])
    for (arm, label), ref in zip(event_detail.SIDES, (f, c), strict=True):
        orig = records.load(base, m, label)
        np.testing.assert_array_equal(orig["clock"], clock)
        trajectory[arm] = ref[:, [0, 1, 4, 5]]
        steps = {k[7:]: v for k, v in orig.items() if k.startswith("actual.")}
        steps["humrel"] = orig["full.fast.humrel"]
        traces[arm] = steps
        if y == 1968:
            np.testing.assert_array_equal(orig["daily"][:6], ref[0, :6])
            short = {k: steps[k] for k in HYDRO_KEY if k in b}
            start = 0
        else:
            short = {k: both[label + "." + k] for k in HYDRO_KEY}
            start = 48
            for name, vals in short.items():
                np.testing.assert_array_equal(vals[index - start], steps[name])
        matched[arm] = short
        np.testing.assert_array_equal(short["humrel"][1:], short["exit_humrel"][:-1])
        for name, arr in short.items():
            trace(
                out,
                dict(**spec, arm=arm, scope="D1" if not start else "D2_D365", field=name),
                arr,
                b[name][start:],
                b["clock"][start:],
            )
        for name in ("under", "transpir"):
            trace(out, dict(**spec, arm=arm, scope="selected", field=name), steps[name], b[name][index], clock)
        for col, name in enumerate(TAGS):
            trace(
                out,
                dict(**spec, arm=arm, scope="daily", field=name),
                trajectory[arm][:, col],
                b["daily"][:, col],
                n + 48 * np.arange(1, 366),
            )
    gates(out, m, matched)
    for j in range(365):
        day = dict(**spec, day=j + 1, k=n + 48 * (j + 1))
        for label, v in trajectory.items():
            day.update({label + "_" + k: value for k, value in zip(TAGS, v[j], strict=True)})
        day["positive_diff"] = len({v[j, 0] > 0 for v in trajectory.values()}) > 1
        day["zero_diff"] = len({v[j, 0] == 0 for v in trajectory.values()}) > 1
        out["daily"].append(day)
    examples = event_detail.EXAMPLES[site, y]
    take = np.min(abs(clock[:, None] - np.array(examples)[None, :]), axis=1) <= 2
    for i in np.flatnonzero(take):
        row = route_audit.index(m, clock, i)
        for arm, data in traces.items():
            row.update({arm + "_" + k: data[k][i] for k in ("humrel", "exit_humrel", "gpp", "under", "transpir")})
            row[arm + "_active"] = ",".join(str(j + 1) for j in np.flatnonzero(data["roots"][i] > 0))
        row["B_sw"] = traces["B"]["swdown"][i]
        row["JAX_sw"] = weather["air.swdown"][i]
        out["events"].append(row)
        for j in range(11):
            col = dict(**route_audit.index(m, clock, i), layer=j + 1, B_mm=traces["B"]["mm"][i, j])
            for arm, data in traces.items():
                col.update({arm + "_" + k: data[k][i, j] for k in ("mc", "liquid", "roots", "us") if k in data})
            out["layers"].append(col)


def run(root, campaign, dest):
    tables = defaultdict(list)
    for year in sorted(OBS):
        compare(tables, campaign, root / "outputs/reviews", year)
    dest.mkdir()
    files = {k: dict(count=len(v), sha=route_audit.write_table(dest / (k + ".tsv"), v)) for k, v in tables.items()}
    return records.write(dest / "index.json", records.encode(dict(tables=files, release=False, teacher=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "campaign", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(run(args.root.resolve(), args.campaign.resolve(), args.dest.resolve()))

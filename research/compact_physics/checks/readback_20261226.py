"""Independent readback for the 20261226 D5/D6 experiment. No model imports or snapshots unpickled."""

import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

FIXED = "a7a31c1ad3a279b5eac153c292a76eb332707c3c"
BASE = "ac0e292d41ab4c4c5424bfd4c186a03def877c90"
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
COLD, WARM, SAND = "249.0-113.0", "141.0-075.0", "221.0-087.0"
BATCHES = {
    "D5": ("multisoil_631620da", "MULTISOIL_RUNS.tsv", "receipt"),
    "D6": ("expand_837c9fb5", "EXPAND_RUNS.tsv", "sha256"),
}
NATIVE = {
    "D5": {SAND, "281.0-089.0"},
    "D6": {COLD, "297.0-089.0", "177.0-095.0", "281.0-087.0", "323.0-083.0", "319.0-073.0"},
}
TEN = "GPP NPP AGB BGB resp_maint resp_growth biomass co2_to_bm bm_to_litter turnover_daily".split()
MISSING = "humrel qsurf next_humrel next_qsurf growth shumdiag stempdiag lai veget vcmax temp_growth inundation moisture roots".split()
if not __debug__:
    raise RuntimeError("Run without -O")
if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--publish"):
    raise SystemExit("usage: readback_20261226.py PROJECT_ROOT [--publish]")
root = Path(sys.argv[1]).resolve()
x = root / "outputs/research/compact-physics/20261226-domain-replay"
w = root / "runtime/worktrees/compact-physics"
assert x.is_dir() and x.resolve().is_relative_to((root / "outputs/research/compact-physics").resolve())
orig = root / "outputs/research/monthly_coarse_graining"
m = w / "research/monthly_coarse_graining"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(p):
    return sha(p.read_bytes())


def js(p):
    return json.loads(p.read_bytes())


def table(p):
    return list(csv.DictReader(p.read_text(encoding="utf8").splitlines(), delimiter="\t"))


def seal(p, expected=None):
    token = js(p / "complete.json")["report"]
    assert digest(p / "run.json") == token and (expected is None or token == expected), p
    return js(p / "run.json")


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), (a.shape, b.shape)


def load(p):
    return np.load(p, allow_pickle=False)


def source_site(folder, registry, pinkey, row, kind):
    token = row["receipts"][kind]
    (stage,) = [it["stage"] for it in registry if it["site"] == row["site"] and it[pinkey] == token]
    assert stage.startswith(kind + "-")
    p = folder / stage
    meta = seal(p, token)
    assert meta["site"] == row["site"] and meta["physics"] == PHYSICS
    return p, meta


def reference(p, meta, r):
    arrays = []
    prev = "-"
    for i in range(50):
        y = str(1961 + i)
        fp = p / y
        pin = digest(fp / "year.json")
        assert meta["years"][y] == pin
        link = js(fp / "link.json")
        assert (link["previous"], link["annual"], link["year"]) == (prev, pin, int(y))
        row = js(fp / "year.json")
        assert row["site"] == r["site"] and row["fields"] == TEN
        assert row["initial_clock"] == 17520 * i and row["last_clock"] == 17520 * (i + 1)
        assert row["parameters"] == r["paper"]["parameter_readback"] and row["arjv"] == r["paper"]["arjv"]
        assert row["before"] == row["after"] and row["deck_sha256"] == r["paper"]["deck"]
        assert digest(fp / "days.npy") == row["daily"]
        ar = load(fp / "days.npy")
        assert ar.shape == (365, 10) and ar.dtype == np.float64 and np.isfinite(ar).all()
        if i == 0:
            assert row["cold"]["mode"] == "cold_start_no_restart" and row["cold"]["first_istp"] == 1
        else:
            assert abs(row["initial"] - arrays[-1][-1, 6]) < 1e-8
        prev = pin
        arrays.append(ar)
    return np.concatenate(arrays)


def candidate(p, meta, weather):
    assert digest(p / "daily.npz") == meta["files"]["daily"]
    with load(p / "daily.npz") as a:
        np.testing.assert_array_equal(a["clock"], 48 * np.arange(1, 18251))
        assert a["carbon.valid"].all()
        return np.column_stack(
            [
                a["obs"],
                a["carbon.live_carbon"],
                np.r_[weather["seed_gC"], np.zeros(18249)],
                a["carbon.death"],
                a["carbon.turnover"],
            ]
        )


def first(mask):
    k = np.flatnonzero(mask)
    return None if len(k) == 0 else (1961 + int(k[0]) // 365, 1 + int(k[0]) % 365)


def unique(p, raw):
    if p.exists():
        assert p.read_bytes() == raw, p
    elif "--publish" in sys.argv:
        with p.open("xb") as f:
            f.write(raw)
        assert p.read_bytes() == raw
    else:
        raise FileNotFoundError(p)


result = dict(
    code=FIXED, physics=PHYSICS, batches={}, sites={}, early_source_package=digest(x / "source-by-sha256.zip")
)
routes = []
assert result["early_source_package"] == "3cdce91a8ae7b584517be876a1a2a1e2e766c1720181c8abe77db36876d70cdf"
for run_id, pin in {
    "d5-02": "4c4e3734b6ca638a393a81dc67cd77162cef52d5a451bd6363a99335c056bf7f",
    "d6-02": "cdc7fabf06702282f6e112912e8463eb56e79f9ff96a221a26c0818ec2056cc9",
    "cold-native-01": "e85c22da4a2c8ad21868dd757e37217af98294f716cdc3ef1e9f9e789cd06872",
    "sand-review-02": "3ff1b0d123135e71ceec20512beff7629ae8226435c84e2a61d91989b82b69ef",
}.items():
    seal(x / run_id, pin)
with zipfile.ZipFile(x / "source-by-sha256.zip") as z:
    assert len(z.namelist()) == 17 and z.testzip() is None
    for member in z.namelist():
        assert sha(z.read(member)) == member.split("/")[0]
    for name in [
        "d5-01",
        "d6-01",
        "sand-review-01",
        "sand-compact-01",
        "sand-1961-01",
        "sand-1961-02",
        "sand-1974-01",
        "cold-native-01",
        "sand-slope-01",
    ]:
        rec = js(x / name / "failure.json") if name == "sand-1961-01" else seal(x / name)
        assert rec["commit"] == BASE and rec["physics"] == PHYSICS and rec["status"]
        for name, token in rec["sources"].items():
            assert sha(z.read(f"{token}/{name}")) == token
result["early_sources"] = 17
for name in ("d5-02", "d6-02", "sand-review-02"):
    rec = seal(x / name)
    assert rec["commit"] == FIXED and rec["physics"] == PHYSICS and rec["status"] == ""
    assert rec["runtime"]["backend"] == "cpu" and rec["runtime"]["x64"] and rec["cpu"] == 20
    for fn, h in rec["sources"].items():
        assert digest(w / "research/compact_physics" / fn) == h
    result["batches"][name] = digest(x / name / "run.json")
for batch, (experiment, table_name, pinfield) in BATCHES.items():
    path = x / (batch.lower() + "-02")
    run = seal(path)
    pilot = table(m / table_name)
    out = table(path / "routes.tsv")
    assert digest(path / "routes.tsv") == run["routes"]
    assert [it["site"] for it in out] == list(run["sites"])
    assert len(out) == (6 if batch == "D5" else 8)
    assert {it["site"] for it in out if it["engine"] == "full_jax"} == NATIVE[batch]
    for it in out:
        site = it["site"]
        assert it["receipt"] == run["sites"][site] and site not in result["sites"]
        sub = path / site
        r = seal(sub, it["receipt"])
        assert r["campaign_table"] == digest(m / table_name)
        assert r["site"] == site and r["fields"] == TEN and r["arm"] == "base"
        assert not r["training_ready"] and not r["mixed"] and r["cold"]
        assert r["missing_targets"] == MISSING and r["available_targets"] == ["obs"]
        assert r["engine"] == it["engine"] and "|".join(e["reason"] for e in r["events"]) == it["reasons"]
        assert (r["first_clock"], r["last_clock"], r["linked_native_years"]) == (1, 876000, 50)
        assert r["daily"] == it["daily"] == digest(sub / "days.npy")
        data = load(sub / "days.npy")
        assert data.shape == (18250, 10) and data.dtype == np.float64 and np.isfinite(data).all()
        assert data[0, 7] > 0 and not data[1:, 7].any()
        assert list(data[-1, 2:4]) == [float(it["AGB_2010"]), float(it["BGB_2010"])]
        c = np.diff(np.r_[0.0, data[:, 6]]) - data[:, 7] + data[:, 8] + data[:, 9] - data[:, 1]
        n = data[:, 0] - data[:, 4] - data[:, 5] - data[:, 1]
        assert max(abs(c).max(), abs(n).max()) < 1e-8
        same(data, load(x / (batch.lower() + "-01") / site / "days.npy"))
        base = orig / experiment / "sites" / site
        assert base == Path(r["folder"])

        def src(kind):
            return source_site(base, pilot, pinfield, r, kind)

        p, meta = src("native")
        ref = reference(p, meta, r)
        _, inputs = src("input")
        assert inputs["paper"] == r["paper"] == meta["paper"]
        audit = dict(
            engine=r["engine"],
            source=str(p.relative_to(root)),
            receipt=it["receipt"],
            live_max=float(abs(c).max()),
            npp_max=float(abs(n).max()),
        )
        if site != COLD:
            cp, manifest = src("physical")
            comp = candidate(cp, manifest, inputs)
            _, pairs = src("pairs")
            assert pairs["native"] == r["receipts"]["native"] and pairs["physical"] == r["receipts"]["physical"]
            assert pairs["full"] and pairs["through"] == 2010 and pairs["passed"] == (site not in NATIVE[batch])
            delta = comp - ref
            over = (abs(delta) > 1e-8).any(axis=1)
            zero = (comp[:, 0] == 0) != (ref[:, 0] == 0)
            assert int(over.sum()) == pairs["daily"]["over_days"] and int(zero.sum()) == pairs["daily"]["zero_mismatch"]
            audit.update(
                over_days=int(over.sum()),
                zero_mismatch=int(zero.sum()),
                first_failure=first(over | zero),
                end_delta_agb_bgb=delta[-1, 2:4].tolist(),
                max_abs_year_end_agb_bgb=abs(delta[364::365, 2:4]).max(0).tolist(),
            )
            if site == SAND:
                assert over[: 13 * 365].sum() == 1 and first(over) == (1967, 74)
                assert over[13 * 365 : 14 * 365].sum() == 359 and first(abs(delta[:, 2]) > 1e-8) == first(
                    abs(delta[:, 3]) > 1e-8
                ) == (1974, 11)
                audit.update(
                    first_per_field={k: first(abs(delta[:, j]) > 1e-8) for j, k in enumerate(TEN)},
                    days_over_by_year=over.reshape(50, 365).sum(1).tolist(),
                    delta_1967_d74=delta[2263].tolist(),
                )
                sand_ref, sand_comp, sand_delta = ref, comp, delta
            if site == WARM:
                assert (
                    r["replay"]["replay_exact"]
                    and r["replay"]["replay_days"] == 21
                    and r["replay"]["replay_fields"] == 33
                )
        else:
            assert r["observations"]["max_snowfall"] == 0 and r["observations"]["min_air_K"] > 273.15
            assert r["events"][0]["clock"] == 18482 and it["reasons"] == "soil_temperature"
            cold_ref, cold_site = ref, r
        if site in NATIVE[batch]:
            same(data, ref)
            assert it["source"] == r["receipts"]["native"] and r["engine"] == "full_jax"
        else:
            same(data, comp)
            assert it["source"] == r["receipts"]["physical"] and r["engine"] == "compact"
            audit["source"] = str(cp.relative_to(root))
        result["sites"][site] = audit
        routes.append(dict(batch=batch, **it, product=sub.relative_to(x).as_posix()))
        print(batch, site, r["engine"], it["reasons"], "exact")
result["totals"] = dict(
    sites=len(routes),
    native_years=50 * len(routes),
    output_values=18250 * 10 * len(routes),
    full_jax=8,
    compact=6,
    training_ready=0,
    byte_identical_to_source=True,
)
p = x / "cold-native-01"
r = seal(p)
assert digest(p / "1962.npz") == r["file"] and r["identity"] == cold_site["input_identity"]
assert r["checks"]["source_clock"] == [17569, 18912] and r["checks"]["different"] == 0
assert r["pins"] == cold_site["receipts"]
with load(p / "1962.npz") as ar:
    same(ar["daily_control"], cold_ref[366:394])
    low = ar["temperature"].min(1)
    ice = ar["frozen"].max(1)
    assert not ar["snowdz"].any() and len(low) == len(ice) == 1344
    at = 18482 - 17569
    assert np.flatnonzero(low <= 274.15)[0] == at and int((low <= 274.15).sum()) == 16
    assert np.flatnonzero(ice > 0)[0] == at + 1 and int((ice > 0).sum()) == 11
    assert ice.min() == 0 and ice.max() == r["window"]["max_frozen"] and ice[at] == 0
    assert r["window"]["first_hydro"] == 18483 and r["window"]["first_thermal"] == 18482
    for cell in cold_site["events"][0]["details"]["affected"]:
        field = "temperature" if cell["pft"] == 14 else "bare_temperature"
        assert abs(ar[field][at, cell["level"] - 1] - cell["K"]) < 1e-10
    result["cold"] = dict(
        receipt=digest(p / "run.json"),
        window=r["window"],
        source_clock=[17569, 18912],
        at_exit=r["at_exit"],
        first_hydro_surface=float(ar["frozen"][at + 1, 0]),
        exact_daily_values=280,
    )

p = x / "sand-review-02"
r = seal(p)
assert r["daily"] == digest(p / "daily.tsv") == digest(x / "sand-review-01/daily.tsv")
assert r["identity"] == seal(x / "d5-02" / SAND)["input_identity"]
rows = table(p / "daily.tsv")
assert len(rows) == 23
for row in rows:
    k = (int(row["year"]) - 1961) * 365 + int(row["day"]) - 1
    assert [float(row["delta_" + f]) for f in TEN[:4]] == sand_delta[k, :4].tolist()
assert sum(int(t["vcmax25_jvp_misses"] or 0) for t in rows) == 6


def trace(folder, year):
    q = x / folder
    meta = seal(q, r["traces"][folder])
    assert meta["identity"] == r["identity"] and meta["mode"] == "diagnostic_only"
    file = q / (str(year) + ".npz")
    if year == "slope":
        assert digest(file) == meta["file"] and meta["daily_exact"] == 33
    else:
        win = meta["windows"][str(year)]
        assert (
            digest(file) == win["file"]
            and win["checks"]["source_clock"] == ({1961: [4369, 4608], 1974: [227809, 228624]}[year])
        )
    with load(file) as z:
        return dict(z)


for y, source, n in [(1961, "sand-1961-02", 112), (1974, "sand-1974-01", 28)]:
    a, b = trace("sand-compact-01", y), trace(source, y)
    offset = (y - 1961) * 365
    same(b["daily_control"], sand_ref[offset + 1 : offset + 1 + n])
    same(a["daily_control"], sand_comp[1:96, :6] if y == 1961 else sand_comp[offset : offset + 18, :6])
    np.testing.assert_array_equal(a["roots"] > 0, b["roots"] > 0)
    if y == 1961:
        split = 3 * 48 + 23
        assert ((a["roots"][:split] > 0).sum(axis=1) == 3).all() and ((a["roots"][split:] > 0).sum(axis=1) == 1).all()
        assert (a["roots"][:split, 8:] > 0).all() and (a["roots"][split:, 8] > 0).all()
    else:
        assert (a["roots"][:, 1] > 0).all() and (a["roots"] > 0).sum() == 816
slope = trace("sand-slope-01", "slope")
same(slope["inlet"][1:].ravel()[1:], a["humrel"][:-1])
for t in (a, b):
    m = (t["mc"][:, 0] + 9 * t["mc"][:, 1] + 2 * t["mc"][:, 2]) / 12
    np.testing.assert_allclose(np.clip((m - 0.045) / 0.00344, 0, 1), t["humrel"], atol=1e-12, rtol=0)
dg = a["gpp"] - b["gpp"]
dh = a["humrel"] - b["humrel"]
estimate = slope["slope"][1:].ravel()[1:] * dh[:-1]
residual = dg[1:] - estimate
supply = r["windows"]["1974"]["supply"]
assert len(estimate) == 815 and supply["residual_L1"] == abs(residual).sum()
assert supply["measured_L1"] == abs(dg[1:]).sum() and not ((a["gpp"] == 0) != (b["gpp"] == 0)).any()
assert np.flatnonzero((a["humrel"] > 1e-8) != (b["humrel"] > 1e-8)).tolist() == [15 * 48 + 2]
assert a["swdown"][15 * 48 + 3] == 0
assert np.flatnonzero(a["gpp"][15 * 48 : 16 * 48]).tolist() == [7, 8]
result["sand"] = dict(
    table=r["daily"],
    source_pins=r["traces"],
    transitions=len(estimate),
    residual_ratio=float(abs(residual).sum() / abs(dg[1:]).sum()),
    zero_disagreements=0,
    root_mask_disagreements=0,
    native_exact_daily_values=(112 + 28) * 10,
    compact_exact_obs_values=(95 + 18) * 6,
)
buf = io.StringIO()
writer = csv.DictWriter(buf, fieldnames=list(routes[0]), delimiter="\t", lineterminator="\n")
writer.writeheader()
writer.writerows(routes)
manifest = buf.getvalue().encode()
result["routes"] = sha(manifest)
unique(x / "routes.tsv", manifest)
unique(x / "verification.json", (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())
print("verified", result["totals"], result["routes"], result["sand"]["residual_ratio"])

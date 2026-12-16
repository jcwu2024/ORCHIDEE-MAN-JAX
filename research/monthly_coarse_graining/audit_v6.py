"""Read the frozen v6 sample and existing reference outputs. No physical model calls."""

import argparse
import csv
import hashlib
import io
import json
import pickle
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import jax
import netCDF4
import numpy as np

from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference

V6 = "19087b171564f44b49eb96fa1217169deca5d57a"
MANIFEST = "5fc2c0691bfa53252f875f7646f3c1a5bea203c2759a6e947b26bb51dc13aa99"
CPU = "29a2b31647623cdfbad0cc15b16e6e4370aed0d5"
SITES = ("001.0-071.0", "109.0-103.0", "359.0-071.0")
MONTHS = {1961: [2], 1962: [12], 1963: [1, 2, 4, 7], 1990: [12], 1991: [1]}
EDGES = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
PARTS = "LEAF_M SAP_M_AB SAP_M_BE HEART_M_AB HEART_M_BE ROOT_M FRUIT_M RESERVE_M AGR_SAP_ST_M AGR_SAP_PN_M AGR_HRT_ST_M AGR_HRT_PN_M".split()
# Retain the paper's accumulation order, including for float32 history variables.
ABOVE, BELOW = [0, 1, 3, 8, 10, 9, 11], [2, 4, 5]
SLOW = "slowproc_stomate_previous_step_state"
DIFF = "diffuco_previous_step_state"
PARAMS = ("ALLOC_MIN", "RESIDENCE_TIME", "VCMAX25", "MAINT_RESP_SLOPE_C")


def require(test, detail):
    if not test:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def maxabs(x):
    return float(np.abs(x).max())


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_year(db, row, contract_hash):
    blobs = {}
    for key in ("metadata", "shard", "typed_shard", "checkpoint"):
        data, stored = db.execute("SELECT data,sha256 FROM assets WHERE path=?", (row[key],)).fetchone()
        require(digest(data) == stored == row[key + "_sha256"], row[key])
        blobs[key] = data
    meta = json.loads(blobs["metadata"])
    for name in (
        "landpoint_id",
        "year",
        "spatial_split",
        "temporal_split",
        "input_hashes",
        "preceding_checkpoint_sha256",
        "checkpoint_sha256",
        "shard_sha256",
        "typed_shard_sha256",
    ):
        require(meta[name] == row[name], name)
    require(meta["teacher_git_head"] == V6 and meta["markov_contract_sha256"] == contract_hash, "version")
    require(row["spatial_split"] == row["temporal_split"] == "train", "held out")
    with np.load(io.BytesIO(blobs["shard"]), allow_pickle=False) as data:
        z = dict(data)
    offset = int(row["year"] == 1961)
    days = np.arange(offset + 1, 366)
    np.testing.assert_array_equal(z["day_index"], days)
    with np.load(io.BytesIO(blobs["typed_shard"]), allow_pickle=False) as typed:
        np.testing.assert_array_equal(typed["day_index"], days)
    require(int(z["year"]) == row["year"] and row["day_count"] == len(days), "date")
    require(len(z["state_trajectory"]) == len(days) + 1, "missing boundary")
    return z


def extract(z, contract):
    def field(array, group, name):
        (leaf,) = [item for item in contract[group] if item.get("key", item.get("name")) == name]
        values = z[array][:, leaf["start"] : leaf["stop"]].reshape((-1, *leaf["shape"]))
        require(np.isfinite(values).all(), name)
        if "nvm" in leaf.get("axis_names", []):
            axis = 1 + leaf["axis_names"].index("nvm")
            pfts = leaf.get("selected_pft_indices") or list(range(leaf["shape"][axis - 1]))
            values = np.take(values, pfts.index(13), axis=axis)
        flat = values.reshape(len(values), -1)
        return flat[:, 0] if flat.shape[1] == 1 else flat

    def state(name, component=SLOW):
        return field("state_trajectory", "state_leaves", component + "." + name)

    def fast(name):
        return field("fast_day_target", "fast_day_target_leaves", name)

    data = {
        name: state(name)
        for name in (
            "biomass",
            "age",
            "leaf_age",
            "leaf_frac",
            "lai",
            "veget_max",
            "moiavail_week",
            "soilhum_month",
            "tsoil_month",
            "bm_to_litter",
            "turnover_daily",
            "co2_to_bm",
            "resp_hetero",
            "soilc_total",
            "litter_below",
        )
    }
    data["pft_present"] = z["state_discrete__" + SLOW + ".pft_present"][:, 0, 1]
    data["ptn"] = state("ptn", "thermosoil_previous_step_state")
    data["nroot"] = state("nroot", "hydrol_previous_step_state")
    data["mc"] = state("mc", "hydrol_previous_step_state")
    data["final_frac_age"] = state("frac_age", "sechiba_finalize_state")
    data["leaf_ci"] = state("leaf_ci", "sechiba_finalize_state")
    for name in ("control_inudate", "control_salinity"):
        data[name] = state(name, DIFF)
        np.testing.assert_array_equal(data[name][1:], fast(DIFF + "." + name))
    for name in ("gpp_daily", "humrel_daily", "tsoil_daily", "soilhum_daily"):
        data[name] = fast("daily_interface." + name)
        other = field("diagnostics", "diagnostic_leaves", "daily_fold." + name)
        np.testing.assert_allclose(data[name], other, rtol=0, atol=1e-12)
    data["fast_lai"] = fast("diffuco_previous_step_state.lai")
    data["GPP"] = data["gpp_daily"]
    for name, key in [("NPP", "npp_daily"), ("MAINT_RESP", "resp_maint"), ("GROWTH_RESP", "resp_growth")]:
        data[name] = state(key)[1:]
    for label, indices in (("AGB", ABOVE), ("BGB", BELOW)):
        data[label] = 0.02 * sum(data["biomass"][:, i] for i in indices)
    return data


def forcing_check(root, z, contract, year):
    static = {
        i["name"]: z["landpoint_static"][i["start"] : i["stop"]]
        for i in contract["static_conditions"]["landpoint_static_leaves"]
    }
    fields = contract["native_forcing"]["fields"]
    require(
        fields[5:8] == ["Rainf", "Snowf", "SWdown"] and contract["native_forcing"]["source_interval_seconds"] == 21600,
        "units",
    )
    require(len(fields) == 9 and len(static["tide_height"]) == 584, "input layout")
    require(np.isfinite(z["landpoint_static"]).all(), "static")
    idx = z["forcing_record_indices"]
    expected = np.arange(1460).reshape(365, 4)[z["day_index"] - 1]
    np.testing.assert_array_equal(idx[:, 1:], expected)
    np.testing.assert_array_equal(idx[:, 0], np.where(expected[:, 0] == 0, 3, expected[:, 0] - 1))
    with netCDF4.Dataset(root / f"data/forcing/cruncep_twodeg_{year}.nc") as nc:
        ((y, x),) = np.argwhere((nc["nav_lat"][:] == static["lat"][0]) & (nc["nav_lon"][:] == static["lon"][0]))
        raw = np.ma.stack([nc[k][:, y, x] for k in fields], axis=-1)
        require(not np.ma.getmaskarray(raw).any() and np.isfinite(raw).all(), "missing forcing")
        np.testing.assert_array_equal(z["forcing_native"], raw.data[idx])
    return float(static["salinity"][0])


def monthly(z, d, month):
    start, stop = EDGES[month - 1 : month + 1]
    lo, hi = np.array([start, stop]) - (z["day_index"][0] - 1)
    require(lo >= 0 and hi <= len(z["day_index"]), "incomplete month")
    sl = slice(lo, hi)
    end = slice(lo + 1, hi + 1)
    bm = d["biomass"][lo : hi + 1]
    flow = {k: d[k][sl] for k in ("GPP", "NPP", "MAINT_RESP", "GROWTH_RESP")}
    npp_error = flow["GPP"] - flow["MAINT_RESP"] - flow["GROWTH_RESP"] - flow["NPP"]
    out = {k: d[k][end].sum(1) for k in ("bm_to_litter", "turnover_daily")}
    live_error = np.diff(bm, axis=0).sum(1) - flow["NPP"] - d["co2_to_bm"][end] + sum(out.values())
    weather = z["forcing_native"][sl, 1:].reshape(-1, 9)
    # Conditional diagnostics only. Keep the observed monthly net change fixed.
    # Pair sapwood and heartwood so internal conversions cancel.
    wood = bm[:, [1, 2, 3, 4, 8, 9, 10, 11]].sum(1)
    uniform_wood = np.linspace(wood[0], wood[-1], hi - lo + 1)
    net = flow["GPP"] - flow["MAINT_RESP"]
    row = dict(
        days=hi - lo,
        intervals=len(weather),
        rain_mm=weather[:, 5].sum() * 21600,
        sw_MJ_m2=weather[:, 7].sum() * 21600 / 1e6,
        co2=z["annual_conditions"][0],
        present_days=d["pft_present"][end].sum(),
        area_min=d["veget_max"][lo : hi + 1].min(),
        area_max=d["veget_max"][lo : hi + 1].max(),
        min_pool=bm.min(),
        co2_to_bm=d["co2_to_bm"][end].sum(),
        npp_max_day=maxabs(npp_error),
        npp_residual=npp_error.sum(),
        live_max_day=maxabs(live_error),
        live_residual=live_error.sum(),
        lai_pre_maxdiff=maxabs(d["fast_lai"][sl] - d["lai"][lo:hi]),
        frozen_lai_maxdiff=maxabs(d["fast_lai"][sl] - d["lai"][lo]),
        frozen_leaf_age_maxdiff=maxabs(d["leaf_age"][lo:hi] - d["leaf_age"][lo]),
        wood_uniform_mean_diff=(uniform_wood[1:] - wood[1:]).mean(),
        wood_uniform_maxdiff=maxabs(uniform_wood[1:] - wood[1:]),
        negative_net_days=(net < 0).sum(),
        negative_net_exposure=np.maximum(-net, 0).sum() - max(-net.sum(), 0),
        leaf_age_shift=maxabs(d["leaf_age"][hi] - d["leaf_age"][lo]),
        age_start=d["age"][lo],
        age_end=d["age"][hi],
        humrel_mean=d["humrel_daily"][sl].mean(),
        top_tsoil_mean=d["tsoil_daily"][sl, 0].mean(),
        inundation=d["control_inudate"][lo + 1],
        salinity_factor=d["control_salinity"][lo + 1],
    )
    for k, values in {**flow, **out}.items():
        row[k + "_sum"], row[k + "_mean"] = values.sum(), values.mean()
    for k, series in {
        "AGB": d["AGB"],
        "BGB": d["BGB"],
        "live": d["biomass"].sum(1),
        **dict(zip(PARTS, d["biomass"].T, strict=True)),
    }.items():
        row[k + "_start"], row[k + "_end"], row[k + "_mean"] = series[lo], series[hi], series[end].mean()
    return row


def paper_values(fields):
    return dict(
        GPP=fields["GPP"],
        NPP=fields["NPP"],
        AGB=0.02 * sum(fields[PARTS[i]] for i in ABOVE),
        BGB=0.02 * sum(fields[PARTS[i]] for i in BELOW),
    )


def history_compare(ref, d, year):
    path = ref.output_dir / f"stomate_history_{year}.nc"
    with netCDF4.Dataset(path) as nc:
        values = paper_values(
            {k: np.asarray(nc[k][0, 13, 0, 0])[()] for k in ["GPP", "NPP", *(PARTS[i] for i in ABOVE + BELOW)]}
        )
    row = {"history_sha256": digest(path.read_bytes())}
    for k, v in values.items():
        v = float(v)
        require(np.isfinite(v), "history")
        # GPP/NPP are daily amounts. Stocks include one extra incoming state.
        actual = d[k][-365:].mean()
        row.update(
            {
                k + "_mean": actual,
                k + "_reference": v,
                k + "_diff": actual - v,
                k + "_scaled": abs(actual - v) / (1e-5 + 1e-3 * abs(v)),
            }
        )
    return row


def compare_cpu(hp, site, year, d, params):
    if (site, year) not in [(SITES[1], 1962), (SITES[2], 1963)]:
        return [], []
    # Only load the project's own trusted CPU handoff. Never unpickle v6.
    states = pickle.loads((hp / f"multisite/{site[:3]}/centre/states.pkl").read_bytes())["states"]
    require(len(states) == 3, "CPU short window")
    pairs = list(enumerate(states))
    daily = []
    if site == SITES[2]:
        base = hp / "annual/ordinary/runs/base"
        info = json.loads((base / "annual.json").read_bytes())
        require((info["site"], info["year"], info["production_source_commit"]) == (site, year, CPU), "CPU base")
        require(info["effective_driver_operands"] == params, "CPU parameters")
        pairs.append((365, pickle.loads((base / "year-end.pkl").read_bytes())["state"]))
        cpu = {k: np.asarray(v) for k, v in json.loads((base / "daily.json").read_bytes()).items()}
        cpu.update(paper_values(cpu))
        for k in ("GPP", "NPP", "MAINT_RESP", "GROWTH_RESP", "LAI", "AGB", "BGB", *(PARTS[i] for i in ABOVE + BELOW)):
            if k in PARTS:
                actual = d["biomass"][1:, PARTS.index(k)]
            elif k == "LAI":
                actual = d["lai"][1:]
            else:
                actual = d[k][-365:]
            require(cpu[k].shape == actual.shape == (365,) and np.isfinite(cpu[k]).all(), k)
            delta = actual - cpu[k]
            daily.append(
                dict(
                    field=k,
                    max_abs=maxabs(delta),
                    day_of_max=np.abs(delta).argmax() + 1,
                    annual_mean_diff=delta.mean(),
                    cpu_mean=cpu[k].mean(),
                )
            )
    checks = []
    for day, s in pairs:
        c = s.fields_by_component

        def compare(k, ref):
            return maxabs(np.asarray(d[k][day]).reshape(-1) - np.asarray(ref).reshape(-1))

        row = dict(site=site, year=year, day=day)
        for k in ("biomass", "age", "leaf_age", "leaf_frac", "lai", "moiavail_week", "veget_max", "resp_hetero"):
            row[k] = compare(k, c[SLOW][k][0, 13])
        row["soilc_total"] = compare("soilc_total", c[SLOW]["soilc_total"][0, :, 13])
        row["litter_below"] = compare("litter_below", c[SLOW]["litter_below"][0, :, 13, :, :])
        row["mc"] = compare("mc", c["hydrol_previous_step_state"]["mc"][0])
        row["final_frac_age"] = compare("final_frac_age", c["sechiba_finalize_state"]["frac_age"][0, 13])
        row["cpu_frac_vs_prior_v6_leaf"] = (
            maxabs(d["leaf_frac"][day - 1] - np.asarray(c["sechiba_finalize_state"]["frac_age"][0, 13]))
            if day
            else None
        )
        row["leaf_ci"] = compare("leaf_ci", c["sechiba_finalize_state"]["leaf_ci"][0, 13])
        leaf_ci = np.asarray(c["sechiba_finalize_state"]["leaf_ci"][0, 13])
        row["leaf_ci_diff_gt_1ppm"] = int((np.abs(leaf_ci - d["leaf_ci"][day]) > 1).sum())
        row["leaf_ci_diff_gt_1ppm_cpu_nonzero"] = int(
            ((np.abs(leaf_ci - d["leaf_ci"][day]) > 1) & (leaf_ci != 0)).sum()
        )
        row["v6_resp_hetero"] = d["resp_hetero"][day]
        row["cpu_resp_hetero"] = float(c[SLOW]["resp_hetero"][0, 13])
        for k in ("control_inudate", "control_salinity"):
            row[k] = compare(k, c[DIFF][k])
        row["ptn"] = compare("ptn", c["thermosoil_previous_step_state"]["ptn"][0, :, 13])
        row["nroot"] = compare("nroot", c["hydrol_previous_step_state"]["nroot"][0, 13])
        checks.append(row)
    return daily, checks


def audit(root, archive, output):
    jax.config.update("jax_enable_x64", True)
    manifest = (root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes()
    require(digest(manifest) == MANIFEST, "v6 manifest")
    m = json.loads(manifest)
    storage = json.loads((archive / "teacher-storage.json").read_bytes())
    require(storage["dataset_manifest_sha256"] == MANIFEST and m["teacher_git_head"] == V6, "archive identity")
    contract = m["markov_contract"]
    require(contract["active_pft_indices"] == [0, 13], "PFT14 compression")
    hp = root / "outputs/reviews/main-physics-20261213/pft14-gradient-cpu-handoff"
    cfg = digest((root / "configs/orchidee_man_250919.yaml").read_bytes())
    months, years, joins, histories, daily, states = [], [], [], [], [], []
    for site in SITES:
        ref = resolve_paper_landpoint_reference(root, site)
        require(ref.layout == "raw_server_copy", site)
        deck = {
            k.strip(): v.strip()
            for line in ref.used_run_def.read_text().splitlines()
            if "=" in line and not line.lstrip().startswith("#")
            for k, v in [line.split("=", 1)]
        }
        params = {k + "__00014": float(deck[k + "__00014"]) for k in PARAMS}
        rows = [row for row in m["shards"] if row["landpoint_id"] == site and row["year"] in MONTHS]
        require(len(rows) == len(MONTHS), "site years")
        point = storage["points"][site]
        path = archive / "points" / (site + ".sqlite")
        require(path.stat().st_size == point["bytes"] and point["container"] == f"points/{site}.sqlite", site)
        previous = None
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            for year, selected in MONTHS.items():
                (row,) = [r for r in rows if r["year"] == year]
                require(row["input_hashes"]["teacher_config"] == cfg, "configuration")
                z = read_year(db, row, m["markov_contract_sha256"])
                param_values = {}
                for leaf in contract["static_conditions"]["parameter_leaves"]:
                    key = leaf["name"].upper()
                    key = "MAINT_RESP_SLOPE_C" if key == "MAINT_RESP_SLOPE" else key
                    param_values[key + "__00014"] = float(
                        z["parameters"][leaf["start"] : leaf["stop"]].reshape(14, -1)[13, 0]
                    )
                np.testing.assert_allclose([param_values[k] for k in params], list(params.values()), rtol=0, atol=1e-12)
                sal = forcing_check(root, z, contract, year)
                d = extract(z, contract)
                record = dict(site=site, year=year)
                years.append(
                    dict(
                        **record,
                        days=len(z["day_index"]),
                        co2=z["annual_conditions"][0],
                        salinity=sal,
                        **param_values,
                        arjv_reference=deck["ARJV__00014"],
                        v6_deck=row["input_hashes"]["run_def"],
                        paper_deck=digest(ref.used_run_def.read_bytes()),
                        tide_range=np.ptp(d["control_inudate"][1:]),
                        salt_range=np.ptp(d["control_salinity"][1:]),
                        frac_vs_end_leaf=maxabs(d["final_frac_age"][1:] - d["leaf_frac"][1:]),
                        **{key: row[key + "_sha256"] for key in ("shard", "typed_shard", "metadata", "checkpoint")},
                    )
                )
                if 1 in selected and previous and year == previous[0]["year"] + 1:
                    last, old = previous
                    require(row["preceding_checkpoint_sha256"] == last["checkpoint_sha256"], "year link")
                    require(maxabs(d["nroot"][0]) == 0, "expected v6 year-start nroot placeholder")
                    joins.append(
                        dict(
                            **record,
                            **{
                                k: maxabs(d[k][0] - old[k][-1])
                                for k in (
                                    "biomass",
                                    "lai",
                                    "age",
                                    "leaf_frac",
                                    "leaf_age",
                                    "moiavail_week",
                                    "tsoil_month",
                                    "ptn",
                                    "nroot",
                                )
                            },
                            tide_dec=old["control_inudate"][-1],
                            nroot_jan1_sum=d["nroot"][1].sum(),
                            tide_in=d["control_inudate"][0],
                            tide_jan=d["control_inudate"][1],
                            salt_dec=old["control_salinity"][-1],
                            salt_in=d["control_salinity"][0],
                            salt_jan=d["control_salinity"][1],
                        )
                    )
                previous = row, d
                for month in selected:
                    months.append(dict(**record, month=month, **monthly(z, d, month)))
                if year != 1961:
                    histories.append(dict(**record, **history_compare(ref, d, year)))
                a, b = compare_cpu(hp, site, year, d, params)
                daily.extend(a)
                states.extend(b)
                print(site, year, "read")
    require((len(months), len(joins), len(histories), sum(r["days"] for r in months)) == (24, 6, 12, 723), "scope")
    base = hp / "annual/ordinary/runs/base"
    cpu_reference = json.loads((base / "annual.json").read_bytes())["run"]["reference_annual_modelout"]
    (baseline,) = [h for h in histories if h["site"] == SITES[2] and h["year"] == 1963]
    for k in ("GPP", "NPP", "AGB", "BGB"):
        require(baseline[k + "_reference"] == cpu_reference[k + "_model"], k + " reference precision")
    for r in months:
        require(r["intervals"] == 4 * r["days"] and r["present_days"] == r["days"], "month coverage")
        require(r["area_min"] == r["area_max"] == 1 and r["min_pool"] >= 0, "PFT area or stocks")
        scale = max(r["live_start"], r["live_end"], 1.0)
        require(
            max(r["npp_max_day"], r["live_max_day"]) < 64 * np.finfo(float).eps * scale, "unexplained daily residual"
        )
    output.mkdir(parents=True, exist_ok=False)
    for name, records in [
        ("months", months),
        ("years", years),
        ("boundaries", joins),
        ("fortran", histories),
        ("cpu_359_1963", daily),
        ("cpu_snapshots", states),
    ]:
        write_csv(output / (name + ".csv"), records)
    print(sys.executable, jax.__version__, np.__version__, netCDF4.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="project with the trusted local CPU acceptance files")
    parser.add_argument("--archive", required=True, type=Path, help="v6 point storage directory")
    parser.add_argument("--output", required=True, type=Path, help="new evidence directory")
    args = parser.parse_args()
    audit(args.root, args.archive, args.output)

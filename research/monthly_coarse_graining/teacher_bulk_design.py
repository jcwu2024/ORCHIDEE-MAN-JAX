"""Freeze D3 additional single-axis sites using only training-side inputs."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
TABLE = HERE / "TEACHER_BULK_DESIGN.tsv"
TABLE_SHA256 = "442bed3b8df0c36cebbc60dc016a161703934593b0b495dd834f038d407891e4"
CLIMATE_TABLE = HERE / "BRIDGE_EXPAND_CANDIDATES.tsv"
CLIMATE_SHA256 = "c6b0df5b6e6bb8abdad3ba6c90c2c75f76f20d5b555a0ee4e8391cb0172d4e6a"
BASE = Path("outputs/research/monthly_coarse_graining")
B18 = BASE / "bridge_644ca7bf/direction/selection/run.json"
B18_SHA256 = "94f0dd993bf1ebf3a209e199ee5477faaf60851e8f23ea9f66632be2413e4416"
COHORT = BASE / "scaling_round1_3fed736e/cohorts/run.json"
COHORT_SHA256 = "052ba3062e46b86aee33fe73e54865b3b3fca09cbdd8d286ce3f271a47ef43a7"
COUNT = 20
PRIORITY_COUNTS = {"P1_train24": 35, "P2_train6": 23, "P3_unused26": 26}
EXTRA_ARMS = {
    "maint_minus": (1.0, 0.85, 1.0, 1.0),
    "maint_plus": (1.0, 1.15, 1.0, 1.0),
    "alloc_minus": (1.0, 1.0, 0.90, 1.0),
    "alloc_plus": (1.0, 1.0, 1.10, 1.0),
}
PARAMETERS = ("vcmax25", "maint_resp_slope_c", "alloc_min", "residence_time")
CLIMATE = ("temperature_K", "temperature_month_sd_K", "rain_mm_year", "rain_month_daily_cv", "shortwave_Wm2")
COAST = ("salinity", "tide_mean_m", "tide_range_m")
FIELDS = (
    "site",
    "priority",
    "extra",
    "b18_role",
    "longitude",
    "latitude",
    "longitude_stratum",
    "stratum_quota",
    "selection_rank",
    "selection_distance",
    *PARAMETERS,
    *CLIMATE,
    *COAST,
    "weather_receipt_sha256",
    "atmosphere_sha256",
    "deck_sha256",
    "short_transfer",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_bytes(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"changed input metadata: {path}")
    return raw


def selected_sites():
    """Return the frozen twenty sites, in Teacher50 candidate order, from the checked table alone."""
    raw = checked_bytes(TABLE, TABLE_SHA256)
    reader = csv.DictReader(io.StringIO(raw.decode("utf8")), delimiter="\t")
    require(reader.fieldnames == list(FIELDS), "D3 design columns")
    rows = list(reader)
    require(
        len(rows) == len({row["site"] for row in rows}) == 84
        and Counter(row["priority"] for row in rows) == PRIORITY_COUNTS
        and all(row[key] in {"0", "1"} for row in rows for key in ("extra", "short_transfer"))
        and sum(row["short_transfer"] == "1" for row in rows) == 4
        and sum(row["b18_role"] == "fit" for row in rows) == 38
        and sum(row["b18_role"] == "diagnostic" for row in rows) == 8,
        "D3 design roster",
    )
    chosen = [row for row in rows if row["extra"] == "1"]
    require(
        len(chosen) == COUNT
        and all(row["b18_role"] == "fit" for row in chosen)
        and sorted(int(row["selection_rank"]) for row in chosen) == list(range(1, COUNT + 1)),
        "D3 additional design",
    )
    return tuple(row["site"] for row in chosen)


def quotas(strata, count):
    """Give each occupied spatial stratum one place and then approximate proportional allocation."""
    sizes = Counter(strata.values())
    require(0 < len(sizes) <= count <= len(strata), "D3 spatial quota size")
    places = dict.fromkeys(sorted(sizes), 1)
    while sum(places.values()) < count:
        remaining = [key for key in places if places[key] < sizes[key]]
        # The integer numerator of the difference from the proportional target avoids rounding ties.
        key = max(remaining, key=lambda k: (count * sizes[k] - places[k] * len(strata), -k))
        places[key] += 1
    return places


def choose(features, coordinates, count):
    """Greedy maximin within spatial quotas, with equal total weights for four feature groups."""
    import numpy as np

    sites = sorted(features)
    require(set(sites) == set(coordinates), "D3 features and coordinates")
    raw = np.array([features[site] for site in sites], dtype=np.float64)
    xy = np.array([coordinates[site] for site in sites], dtype=np.float64)
    require(
        raw.shape == (len(sites), 12)
        and xy.shape == (len(sites), 2)
        and np.isfinite(raw).all()
        and np.isfinite(xy).all()
        and (raw[:, :4] > 0).all(),
        "D3 finite static features",
    )
    strata = {site: math.floor((coordinates[site][0] + 180) / 60) for site in sites}
    places = quotas(strata, count)
    # Relative changes in C and residence motivate log coordinates, especially near zero C.
    raw[:, [1, 3]] = np.log10(raw[:, [1, 3]])
    groups = []
    for values in (raw[:, :4], raw[:, 4:9], raw[:, 9:]):
        scale = values.std(axis=0)
        require((scale > 0).all(), "D3 constant feature")
        groups.append((values - values.mean(axis=0)) / scale / math.sqrt(values.shape[1]))
    lon, lat = np.deg2rad(xy).T
    earth = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=1)
    earth -= earth.mean(axis=0)
    scale = math.sqrt(float(np.square(earth).sum(axis=1).mean()))
    require(scale > 0, "D3 constant location")
    groups.append(earth / scale)
    # All groups have the same total variance, and Earth chord distance crosses the date line smoothly.
    z = np.concatenate(groups, axis=1) / math.sqrt(len(groups))
    index = {site: i for i, site in enumerate(sites)}
    distance = np.linalg.norm(z[:, None] - z[None, :], axis=2)
    nearest = np.linalg.norm(z, axis=1)  # First pick is farthest from the multivariate center.
    available = set(sites)
    remaining = places.copy()
    chosen, scores = [], {}
    for _ in range(count):
        pool = sorted(site for site in available if remaining[strata[site]] > 0)
        site = max(pool, key=lambda s: nearest[index[s]])  # Lexical site order resolves ties.
        chosen.append(site)
        scores[site] = float(nearest[index[site]])
        available.remove(site)
        remaining[strata[site]] -= 1
        previous = distance[index[site]]
        nearest = previous if len(chosen) == 1 else np.minimum(nearest, previous)
    return chosen, scores, strata, places


def weather_features(folder, row):
    """Read only the sealed six-year input archive, after checking its run and clock."""
    import numpy as np

    case = json.loads(checked_bytes(folder / "case.json", row["case"]))
    require(
        case["bundle"]["site_code"] == row["site"] and case["bundle"]["start"]["initial_clock"] == 35040,
        "D3 six-year case",
    )
    receipt = json.loads(checked_bytes(folder / "weather/run.json", case["weather"]))
    require(
        receipt["counts"] == [365] * 6 and [r["year"] for r in receipt["years"]] == list(range(1963, 1969)),
        "D3 six-year weather scope",
    )
    raw = checked_bytes(folder / "weather/atmosphere.npz", receipt["forcing"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        days = 6 * 365
        np.testing.assert_array_equal(data["istp"], 35040 + np.arange(1, days * 48 + 1).reshape(days, 48))
        np.testing.assert_array_equal(data["new_year"], np.arange(days) % 365 == 0)
        inputs = [data[name] for name in ("temp_air", "precip_rain", "swdown")]
        require(
            all(v.shape == (days, 48) and v.dtype == np.float64 and np.isfinite(v).all() for v in inputs),
            "D3 six-year climate arrays",
        )
        t, rain, sw = (v.reshape(6, 365, 48) for v in inputs)
        require(np.all(t > 273.15) and np.all(rain >= 0) and np.all(sw >= 0), "D3 warm climate")
        months = np.split(np.arange(365), np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[:-1])
        monthly_t = np.array([t[:, month, :].mean() for month in months])
        monthly_rain = np.array([rain[:, month, :].sum() / (6 * len(month)) for month in months])
        require(monthly_rain.mean() > 0, "D3 seasonal rain")
        climate = (t.mean(), monthly_t.std(), rain.sum() / 6, monthly_rain.std() / monthly_rain.mean(), sw.mean())
        salt, tide = data["salinity"], data["tide_height"]
        require(
            salt.shape == (1,) and tide.shape == (1, 584) and np.isfinite(salt).all() and np.isfinite(tide).all(),
            "D3 static salt and tides",
        )
        coast = (salt.item(), tide.mean(), np.ptp(tide))
    return (*climate, *coast), case["weather"], receipt["forcing"]


def render(root):
    """Recompute the input-only selection and the text of the published table."""
    import numpy as np

    from .parameter_inventory import original_deck
    from .teacher50_inventory import candidate_sites, load_inventory
    from .teacher50_parameters import PAPER_DECKS, PAPER_TABLE, read_selected_parameters

    root = Path(root)
    all_rows = load_inventory()
    candidates = candidate_sites(all_rows)
    inventory = {row["site"]: row for row in all_rows if row["site"] in candidates}
    admitted = {site for site in candidates if inventory[site]["priority"] != "P3_unused26"}
    b18 = json.loads(checked_bytes(root / B18, B18_SHA256))
    fit, diagnostic = set(b18["fit"]), set(b18["diagnostic"])
    old_groups = set(b18["legacy"]) | set(b18["extended"])
    hashed = sorted(
        admitted - old_groups, key=lambda s: hashlib.sha256(("ORCHIDEE-MAN-B18-v1/" + s).encode()).hexdigest()
    )
    require(
        b18["group"] == "train"
        and set(b18["roster"]) == admitted
        and len(fit) == 38
        and len(diagnostic) == 8
        and b18["new"] == hashed
        and b18["diagnostic"] == hashed[:8]
        and b18["fit"] == hashed[8:],
        "D3 B18 permission scope",
    )
    prior = csv.DictReader(io.StringIO(checked_bytes(CLIMATE_TABLE, CLIMATE_SHA256).decode("utf8")), delimiter="\t")
    old_climate = {row["site"]: row for row in prior}
    transfers = {site for site, row in old_climate.items() if row["role"] == "six_year_transfer"}
    require(
        len(transfers) == 4 and transfers <= admitted and set(old_climate) <= admitted and len(old_climate) == 56,
        "D3 historical transfer roster",
    )
    cohort = json.loads(checked_bytes(root / COHORT, COHORT_SHA256))
    short = {row["site"]: row for row in cohort["rows"] if row["status"] == "admitted"}
    require(set(short) == admitted, "D3 sealed short training roster")
    parameters = read_selected_parameters(root, fit)
    deck_sha = {}
    with (root / PAPER_TABLE).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Igrid"] in fit:
                deck = original_deck(root / PAPER_DECKS, row)
                deck_sha[row["Igrid"]] = hashlib.sha256(deck.read_bytes()).hexdigest()
    require(set(deck_sha) == fit, "D3 original deck identity")
    features, coordinates, receipts = {}, {}, {}
    for site in sorted(fit):
        row = short[site]
        require(row == b18["roster"][site], "D3 changed six-year case")
        folder = root / cohort["roots"][row["pool"]] / row["folder"] / "cases" / site
        require(folder.resolve().is_relative_to((root / BASE).resolve()), "D3 weather path")
        values, weather_sha, atmosphere_sha = weather_features(folder, row)
        if site in old_climate:
            prior_row = old_climate[site]
            require(
                prior_row["weather_receipt_sha256"] == weather_sha and prior_row["atmosphere_sha256"] == atmosphere_sha,
                "D3 archived early weather identity",
            )
            np.testing.assert_allclose(values[:5], [float(prior_row[k]) for k in CLIMATE], rtol=5e-12, atol=1e-13)
        features[site] = (*parameters[site][:4], *values)
        coordinates[site] = tuple(int(inventory[site][k]) for k in ("longitude", "latitude"))
        receipts[site] = (weather_sha, atmosphere_sha)
    require(fit - set(old_climate) == {"249.0-111.0"}, "D3 complete climate pool")
    chosen, scores, strata, places = choose(features, coordinates, COUNT)

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for site in candidates:
        info = inventory[site]
        role = (
            "fit"
            if site in fit
            else "diagnostic"
            if site in diagnostic
            else "legacy_or_extended"
            if site in old_groups
            else "unused"
        )
        row = dict(
            site=site,
            priority=info["priority"],
            extra=str(int(site in chosen)),
            short_transfer=str(int(site in transfers)),
            b18_role=role,
            longitude=info["longitude"],
            latitude=info["latitude"],
        )
        if site in fit:
            row.update(
                longitude_stratum=strata[site],
                stratum_quota=places[strata[site]],
                weather_receipt_sha256=receipts[site][0],
                atmosphere_sha256=receipts[site][1],
                deck_sha256=deck_sha[site],
            )
            row.update(
                {
                    key: format(value, ".15g")
                    for key, value in zip((*PARAMETERS, *CLIMATE, *COAST), features[site], strict=True)
                }
            )
        if site in chosen:
            row.update(selection_rank=chosen.index(site) + 1, selection_distance=format(scores[site], ".12g"))
        writer.writerow(row)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("E:/ORCHIDEE-MAN-JAX"))
    parser.add_argument("--cpu", type=int, default=20)
    args = parser.parse_args()
    os.environ.update(
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_X64="1",
        PJRT_NPROC="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    require(TABLE.read_text(encoding="utf8") == render(args.root), "D3 input-only selection differs from frozen table")
    print("Checked D3 twenty additional single-axis sites:", ", ".join(selected_sites()))


if __name__ == "__main__":
    main()

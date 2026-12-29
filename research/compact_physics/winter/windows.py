"""Recheck the two archived independent 249 daily references, optionally audit pinned boundaries."""

import io
import json
from pathlib import Path

import numpy as np

from ..global_validation.domain_readback import TREE, Records, U, equal_bytes, require

SITE = "249.0-113.0"
BASE = Path("monthly_coarse_graining/expand_837c9fb5/sites") / SITE / "native-01"
PARENT = "f55339cc1067aa92344a4444401708350af72c75f6ba42ffd75bda7219adff19"
FIELDS = "GPP NPP AGB BGB resp_maint resp_growth biomass co2_to_bm bm_to_litter turnover_daily".split()


def annual(data, folders, deck, effective, weather, *, observer=None):
    """Each year is pinned by an authenticated parent record. No state by default."""
    parts = []
    previous, stock = "-", 0.0
    for y in range(1961, 2011):
        offset = y - 1961
        path, pin = folders[str(y)]
        row = json.loads(data.read(path / "year.json", pin))
        link = json.loads((data.folder / path / "link.json").read_bytes())
        require(
            link["year"] == row["year"] == y and link["previous"] == previous and link["annual"] == pin,
            "annual reference link",
        )
        require(row["deck_sha256"] == deck and row["before"] == row["after"] == effective, "different parameters")
        require(
            row["fields"] == FIELDS
            and row["initial_clock"] == offset * 17520
            and row["last_clock"] == (offset + 1) * 17520
            and row["site"] == SITE,
            "clock or fields",
        )
        # The sum over live pools is re-evaluated at annual initialization.
        # multisoil_pairs.native_year:119 checks this absolute error.
        np.testing.assert_allclose(row["initial"], stock, rtol=0, atol=1e-10)
        if not offset:
            cold = row["cold"]
            require(
                cold["first_istp"] == 1 and cold["initial_carbon"] == 0 and cold["mode"] == "cold_start_no_restart",
                "native cold origin",
            )
        if offset < len(weather):
            require(
                weather[offset]["year"] == y and row["forcing_sha256"] == weather[offset]["original_sha"], "weather"
            )
        x = np.load(io.BytesIO(data.read(path / "days.npy", row["daily"])), allow_pickle=False)
        require(x.shape == (365, 10) and x.dtype == np.float64 and np.isfinite(x).all(), "daily schema")
        np.testing.assert_array_equal(x[0], [row["first"][k] for k in FIELDS])
        if observer is not None:
            observer(data, path, row, x)
        previous, stock = pin, x[-1, 6]
        parts.append(x)
    return np.concatenate(parts)


def selected(data, parent, deck, weather, *, observer=None):
    """The old Compact run stopped. Its selected file must equal the entire native chain."""
    require(
        parent["site"] == SITE
        and parent["deck"] == deck
        and parent["reference"] == PARENT
        and parent["arm"] == "vcmax25_plus"
        and parent["selected"] == "full_jax"
        and not parent["trajectory_passed"]
        and not parent["full"]
        and len(parent["segments"]) == 10,
        "unmatched intervention",
    )
    folders, previous = {}, parent["station"]
    for end, token in zip(range(1965, 2011, 5), parent["segments"], strict=True):
        name, pin = token
        require(name == f"native-{SITE}-vcmax25_plus-{end}-01", "segment name")
        folder = U / name
        seg = data.run(folder, pin)
        require(
            seg["previous"] == previous
            and seg["through"] == end
            and seg["stage"] == "matched_native"
            and all(seg[k] == parent[k] for k in ("arm", "identity", "site", "deck", "parameters", "arjv"))
            and list(seg["years"]) == [str(i) for i in range(end - 4, end + 1)],
            "segment link",
        )
        folders.update({k: (folder / k, sha) for k, sha in seg["years"].items()})
        previous = token
    keys = "VCMAX25 MAINT_RESP_SLOPE_C ALLOC_MIN RESIDENCE_TIME".split()
    effective = dict(zip(keys, parent["parameters"], strict=True), ARJV=parent["arjv"])
    days = annual(data, folders, deck, effective, weather, observer=observer)
    target = U / f"response-{SITE}-vcmax25_plus-02/selected.npz"
    require(equal_bytes(data.packet(target, parent["selection"])["days"], days), "selected not native")
    return days


def nominal(archive, deck, effective, weather, *, observer=None):
    """Compare only the authorized training-site reference. The integration has no access to it."""
    data = Records(archive.folder.parent)
    root = json.loads(data.read(BASE / "run.json", PARENT))
    require(root["physics"] == TREE and root["site"] == SITE and root["last_clock"] == 876000, "base reference")
    folders = {k: (BASE / k, sha) for k, sha in root["years"].items()}
    days = annual(data, folders, deck, effective, weather, observer=observer)
    return days, data.pins

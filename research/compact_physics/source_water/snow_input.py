"""Host-only audit of returned physical samples and the exact warm forcing admission.

Never call a network. Alter one input in a *copy* of the encoder inputs to
identify an omitted channel, not to bypass the physics or train a sample.
"""

import argparse
import hashlib
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research.monthly_coarse_graining import compact_driver as driver
from research.monthly_coarse_graining import daily_boundary, decoder_weather, hybrid_run
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation import inventory
from ..renewal import records
from . import evidence, summary

HYBRID = "30439b53bc79b234f3ad366b241139657590316b"
BLOBS = {
    driver: "9fd02d82a4ae490ee863465a11d3c7d5e269f740",
    daily_boundary: "a953866aa89c7e6c578d184750ee30962613daf2",
    decoder_weather: "b147db922e6d495bc9b06dd9260234a271051e21",
    hybrid_run: "982aff3a5bf5ae8548232790cfabe769ff74321e",
}
LABELS = "04d6f7ff3b205fa44da092ed2a6ffa612fe570e001b2636d3a0a16a58843f80a"
REFERENCES = "d26c1c91c195bf462bbd6114c156e66198ed2c23bb03ac623df6a5fb04b73224"
CASES = ("warm", "natural", "snow319", "snow329", "leaf221")


def check_bindings():
    for module, value in BLOBS.items():
        raw = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        header = f"blob {len(raw)}\0".encode()
        verify(hashlib.sha1(header + raw).hexdigest() == value, "different fixed reader " + module.__name__)


def view(met, co2):
    """Use the identical slicing function with NumPy arrays. No local JAX tracing."""
    days = SimpleNamespace(met=met, air=SimpleNamespace(ccanopy=co2))
    with patch.object(daily_boundary, "jnp", np):
        x = daily_boundary.atmosphere(days)
    verify(x.shape == met.shape and x.shape[-1] == 13 and np.isfinite(x).all(), "weather shape")
    return x


def sensitivity(met, co2, observed):
    x = view(met, co2)
    np.testing.assert_array_equal(x[..., :7], observed[..., :7])
    np.testing.assert_array_equal(x[..., 8:], observed[..., 8:])
    np.testing.assert_allclose(np.expm1(observed[..., 7]), met[..., 7] * 1800, rtol=1e-13, atol=1e-13)
    # Positive and negative read controls. The original on-disk inputs remain untouched.
    copy = met.copy()
    copy[..., 8] = 0
    without = view(copy, co2)
    np.testing.assert_array_equal(x, without)
    copy[..., 8] = met[..., 8]
    copy[..., 7] = 0
    changed = np.any(x != view(copy, co2), axis=-1)
    np.testing.assert_array_equal(changed, met[..., 7] > 0)
    return dict(
        rain_log_delta_vs_cache=float(np.max(abs(x[..., 7] - observed[..., 7]))),
        snow_removed_changes=int(np.sum(x != without)),
        rain_removed_changed_steps=int(changed.sum()),
    )


def gate(prefix, side):
    """Reconstruct only fields used by compact_driver.validate from their measured values."""
    raw = {k: prefix["days.air." + k] for k in driver.Atmosphere._fields}
    snow = side["precip_snow"]
    rain = side["precip_rain"]
    np.testing.assert_array_equal(prefix["days.met"][..., 8], snow / 1800)
    np.testing.assert_array_equal(prefix["days.met"][..., 7], rain / 1800)
    np.testing.assert_array_equal(raw["precip_rain"], rain)
    raw.update(
        precip_snow=snow,
        tide_height=prefix["site.tide"],
        salinity=np.atleast_1d(prefix["site.salt"]),
        istp=np.arange(1, 35041).reshape(730, 48),
        new_year=prefix["days.new_year"],
    )
    np.testing.assert_array_equal(raw["istp"][:, -1], prefix["days.end_clock"])
    try:
        passed = driver.validate(raw, [365, 365], 0)
    except ValueError as e:
        if str(e) != "warm no-snow forcing":
            raise
        accepted = False
    else:
        np.testing.assert_array_equal(passed.end_clock, prefix["days.end_clock"])
        accepted = True
    cold = raw["temp_air"] <= 273.15
    verify(accepted == (not cold.any() and not snow.any()), "gate")
    only = (rain == 0) & (snow > 0)
    verify(np.all(prefix["sample.weather"][..., 7][only] == 0), "mixed precipitation")
    return dict(
        forcing_admitted=accepted,
        cold_steps=int(cold.sum()),
        min_air_K=float(raw["temp_air"].min()),
        snow_steps=int((snow > 0).sum()),
        snow_only=int(only.sum()),
        snow_mm=float(snow.sum()),
        snow_only_mm=float(snow[only].sum()),
        snow_layer_steps=int(np.any(side["snowdz"] > 0, axis=-1).sum()),
        **sensitivity(prefix["days.met"], raw["ccanopy"], prefix["sample.weather"]),
    )


def compare_masks(prefix, other, m):
    result = {}
    for i in (0, 1):
        year = 1961 + i
        y = records.load(other, m, "native-" + str(year))
        np.testing.assert_array_equal(y["clock"], i * 17520 + np.arange(1, 17521))
        for name, field, threshold in (
            ("shumdiag", "target.shumdiag", 0.0),
            ("stempdiag", "target.stempdiag", None),
            ("exit_humrel", "target.humrel", 1e-8),
            ("roots", "roots", 0.0),
        ):
            x = prefix["sample." + field][i * 365 : (i + 1) * 365]
            ref = y[name].reshape(x.shape)
            verify(x.dtype == ref.dtype == np.float64 and np.isfinite(x - ref).all(), "comparison")
            over = abs(x - ref) > 1e-8 + 1e-10 * abs(ref)
            result[name + "_over"] = result.get(name + "_over", 0) + int(over.sum())
            peak = float(np.max(abs(x - ref)))
            result[name + "_peak"] = max(peak, result.get(name + "_peak", 0))
            if threshold is not None:
                flip = (x > threshold) != (ref > threshold)
                for suffix, count in (("flip", flip.sum()), ("flip_over", (flip & over).sum())):
                    col = name + "_" + suffix
                    result[col] = result.get(col, 0) + int(count)
    return result


def recovered(base, m, prefix):
    state = records.load(base, m, "obs-1961")
    cut = records.load(base, m, "cut-1961")
    dec = records.load(base, m, "dec")
    verify(
        len(state) == 70 and int(state["column.clock"]) == 17520 and int(prefix["column.clock"]) == 0,
        "cold != December",
    )
    verify(
        records.tree_signature(state)
        == records.tree_signature(cut)
        == records.tree_signature({k: v[0] for k, v in dec.items()}),
        "December origin",
    )
    missing = set(state) - prefix.keys()
    verify(
        len(missing) == 25
        and missing == {k for k in state if k.startswith(("pack.", "active."))} | {"liquid", "frozen"},
        "restart layout",
    )
    verify(not any(k.startswith("site.snow.optics") for k in prefix) and m["input"]["optics"], "optics")
    return dict(
        dynamic=sorted(missing),
        available=len(state) - len(missing),
        clock=17520,
        state=records.tree_signature(state),
        deck=m["input"]["deck"],
        optics=m["input"]["optics"],
    )


def inspect(root, tag):
    check_bindings()
    base = root / inventory.ROOT
    old = base / evidence.OLD
    dest = base / evidence.NEW / tag
    verify(re.fullmatch("inputs-[0-9]{2}", tag) and not dest.exists(), "new report only")
    refs = records.data(old / "readout-03/report.json", REFERENCES)["checks"]
    checks = records.data(old / "labels-01/report.json", LABELS)["checks"]
    verify(set(checks) == {refs[k]["site"] for k in CASES}, "five training cases only")
    rows = []
    states = {}
    for key in CASES:
        pair = refs[key]
        site = pair["site"]
        label = checks[site]
        folder = old / "results/probes-01/train" / site
        other = old / ("results/onsite-01" if key in ("warm", "natural") else "results/window-01") / key
        m = records.data(folder / "run.json", label["receipt"])
        n = records.data(other / "run.json", pair["receipt"])
        verify(
            m["key"] == site == n["input"]["site"]
            and m["witness"]["unchanged"]
            and n["ctrl_exact"]
            and n["compact_trial"] == label["receipt"]
            and m["input"]["role"] == "train"
            and not (m["release"] or n["release"] or label["teacher"]),
            "scope",
        )
        pin = m["witness"]["prefix"]["pin"]
        path = folder / "prefix.npz"
        verify(sha(path.read_bytes()) == pin, "prefix")
        with np.load(path, allow_pickle=False) as z:
            prefix = dict(z)
        side = records.load(folder, m, "side")
        states[site] = recovered(folder, m, prefix)
        row = dict(
            site=site, **gate(prefix, side), **compare_masks(prefix, other, n), prefix=pin, reference=pair["receipt"]
        )
        rows.append(row)
        print(
            site,
            row["forcing_admitted"],
            row["cold_steps"],
            row["snow_steps"],
            row["snow_only"],
            row["shumdiag_over"],
            row["stempdiag_over"],
            row["shumdiag_flip"],
            row["exit_humrel_flip"],
            row["roots_flip"],
        )
    dest.mkdir()
    pin = summary.write_rows(dest / "views.tsv", rows)
    doc = dict(
        labels=LABELS,
        native=REFERENCES,
        views=pin,
        training=False,
        release=False,
        hybrid=HYBRID,
        states=states,
        script=sha(Path(__file__).read_bytes()),
        blobs={k.__name__: v for k, v in BLOBS.items()},
    )
    print("receipt", records.write(dest / "report.json", records.encode(doc)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("tag")
    args = cli.parse_args()
    inspect(args.root.resolve(strict=True), args.tag)

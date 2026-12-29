"""Read-only training weather control. Never export or ingest a trajectory."""

import io
import json
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..global_validation.drivers import arrays_sha
from ..supply.quota import RT

HOME = RT / "transfer/compact-thaw-99dea913"
CAPSULE = "shortwave-01.npz"
PIN = "8dd2a63785a9e8c98dded38232a43d703da78af1bbc8a8a11812e51eb39f34cb"
SITES = {"141.0-075.0": 2, "249.0-113.0": 50}
FRESH = {"sun-check": "natural", "sun-warm": "warm", "sun-natural": "natural", "sun-plus": "plus"}


def encode(base):
    """Offline export of one variable plus hashes. The original run pins the input manifest."""
    from .records import CYCLE, Records, U, windows

    src = Records(base.parent)
    archive = Records(base)
    data = {}
    for site, n in SITES.items():
        folder = windows.BASE.parent.parent / site / "input-01"
        ctrl = archive.run(U / ("cycle-" + site + "-01"), CYCLE[site])
        m = json.loads(src.read(folder / "run.json", ctrl["inputs"]))
        verify(m["site"] == ctrl["site"] == site and m["stage"] == "input" and m["physics"] == ctrl["physics"], "input")
        verify(m["checks"]["deck_sha256"] == ctrl["deck"]["original"] and m["initial_clock"] == 0, "unbound source")
        rows, sw = [], []
        for start in range(1961, 1961 + n, 5):
            last = start + 4
            b = m["blocks"][str(last)]
            half, raw = [src.packet(folder / f"{key}-{last}.npz", b[key]) for key in ("half", "raw")]
            for y in range(start, min(last + 1, 1961 + n)):
                yr = m["years"][y - 1961]
                sl = slice((y - start) * 365, (y - start + 1) * 365)
                block = {key: (x if key in ("salinity", "tide_height") else x[sl]) for key, x in half.items()}
                a = block["swdown"]
                verify(y == yr["year"] and sha(a[0].tobytes()) == yr["first_forcing"]["swdown"], "January")
                verify(a.shape == (365, 48) and a.dtype == np.float64 and (a >= 0).all(), "shortwave units")
                np.testing.assert_array_equal(block["istp"].ravel(), (y - 1961) * 17520 + np.arange(1, 17521))
                rows.append(
                    dict(
                        year=y,
                        co2=yr["co2"],
                        first_forcing=yr["first_forcing"],
                        raw=arrays_sha({k: v[sl] for k, v in raw.items()}),
                        half=arrays_sha(block),
                    )
                )
                sw.append(a)
        z = dict(source=ctrl["inputs"], years=rows, site=site, date0=m["date0"], indices=m["forcing_indices"])
        data[site] = np.stack(sw)
        data[site + ".meta"] = np.frombuffer(
            json.dumps(z, sort_keys=True, separators=(",", ":")).encode(), dtype=np.uint8
        )
    out = io.BytesIO()
    np.savez_compressed(out, **data)
    return out.getvalue()


def export(root):
    """Use an exclusive new destination or compare the existing pack exactly."""
    from .records import WINTER

    raw = encode(root)
    pin = sha(raw)
    dest = root / WINTER / "deploy" / CAPSULE
    verify(pin == PIN, "export fingerprint")
    if dest.exists():
        verify(dest.read_bytes() == raw, "different existing pack")
    else:
        with dest.open("xb") as h:
            h.write(raw)
    print(pin, len(raw))


def read(site):
    path = HOME / CAPSULE
    verify(path.resolve() == path and site in SITES, "solar file")
    raw = path.read_bytes()
    verify(sha(raw) == PIN, "solar pin")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        m = json.loads(data[site + ".meta"].tobytes())
        a = data[site]
    verify(m["site"] == site and a.shape == (SITES[site], 365, 48) and a.dtype == np.float64, "solar archive")
    return m, a


def replace_year(entry, raw, part, source, sw):
    """Every other operand and the six-hour columns must still match exactly."""
    before = part["swdown"]
    verify(
        source["year"] == entry["year"] and source["co2"] == entry["co2"] and source["raw"] == arrays_sha(raw),
        "original weather",
    )
    verify(before.shape == sw.shape == (365, 48) and before.dtype == sw.dtype == np.float64, "solar schema")
    verify(np.isfinite(sw).all() and (sw >= 0).all() and np.isfinite(before).all(), "solar values")
    adjusted = dict(part, swdown=sw)
    verify(arrays_sha(adjusted) == source["half"], "other half-hour difference")
    first = dict(entry["first_forcing"], swdown=sha(sw[0].tobytes()))
    verify(first == source["first_forcing"], "different first day")
    gap = sw - before
    row = dict(
        year=entry["year"],
        prior=arrays_sha(part),
        current=source["half"],
        peak=float(abs(gap).max()),
        count=int(np.count_nonzero(gap)),
        gate=int(np.count_nonzero((sw > 1e-8) != (before > 1e-8))),
        signed_J_m2=float(gap.sum() * 1800.0),
    )
    return dict(entry, first_forcing=first), adjusted, row


def control(site, record, result):
    m, a = read(site)
    verify(m["date0"] == record["date0"] and m["indices"] == record["forcing_indices"], "different cursor")
    result.update(input=m["source"], file=PIN, rows=[])

    def adjust(entry, raw, part):
        i = entry["year"] - 1961
        if record["name"] == "cross" and i < 2:
            return entry, part
        e, q, row = replace_year(entry, raw, part, m["years"][i], a[i])
        result["rows"].append(row)
        return e, q

    return adjust


if __name__ == "__main__":
    import sys

    export(Path(sys.argv[1]).resolve(strict=True))

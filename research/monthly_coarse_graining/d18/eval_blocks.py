"""Small NPZ releases. A restart reuses complete station batches, never a teacher reinitialization."""

import io
import json

import numpy as np

from ..d17 import route
from ..d17.split import require, sha
from . import eval_pins as pin
from . import metrics as M

ORDER = M.ORDER + ("M2_pred", "co_moment")


def measure(p, r):
    require(p.shape == r.shape == (1825, len(M.COLUMNS)), "five-year daily geometry")
    base = M.moments(p, r)
    x, y = p - p.mean(0), r - base[:, 1]
    sums = np.column_stack((base, (x * x).sum(0), (x * y).sum(0)))
    # Check the station and layer offset decomposition before discarding daily arrays.
    np.testing.assert_allclose(
        sums[:, 2] + sums[:, 6] - 2 * sums[:, 7] + sums[:, 3] ** 2 / 1825, sums[:, 5], rtol=1e-9, atol=2e-8
    )
    return sums, np.stack([M.aggregates(a, [365] * 5) for a in (p, r)])


def seal(dest, name, obj):
    raw = route.encode(obj)
    return route.write(dest / name, route.encode(dict(payload=obj, sha256=sha(raw))))


def open_meta(file):
    require(file.resolve() == file.absolute(), "aliased receipt")
    meta = json.loads(file.read_bytes())
    require(sha(route.encode(meta["payload"])) == meta["sha256"], "receipt digest")
    return meta["payload"]


def read(home, group, number, sites, epoch, binding):
    name = pin.label(group, number, epoch)
    rec = open_meta(home / (name + ".json"))
    path = home / (name + ".npz")
    require(
        path.resolve() == path.absolute()
        and rec["binding"] == binding
        and rec["name"] == name
        and rec["sites"] == list(sites)
        and rec["epoch"] == epoch
        and rec["group"] == group
        and rec["pin"] == pin.PINS[f"epoch-{epoch:02}.npz"],
        "role, job or model change",
    )
    raw = path.read_bytes()
    require(sha(raw) == rec["sha256"], "data digest")
    n = len(sites)
    with np.load(io.BytesIO(raw), allow_pickle=False) as src:
        data = {k: src[k] for k in src.files}
    shapes = dict(
        length=(n,),
        daily=(n, 10, len(M.COLUMNS), len(ORDER)),
        years=(n, 10, 2, 5, len(M.SCALAR)),
        negative=(n, 10),
        closure=(n, 10),
        clock=(n, 10),
        origin=(n, 10, 2),
    )
    require(data.keys() == shapes.keys() and all(data[k].shape == shape for k, shape in shapes.items()), "batch layout")
    length = data["length"]
    mask = np.arange(10)[None, :] < length[:, None]
    require(
        ((length >= 0) & (length <= 10)).all()
        and {s for i, s in enumerate(sites) if length[i] < 10} == set(rec["failed"]),
        "trajectory coverage",
    )
    for k in ("years", "daily", "closure", "origin"):
        require(np.isfinite(data[k][mask]).all() and np.isnan(data[k][~mask]).all(), "missing data mix")
    require(
        (data["daily"][mask][:, :, 0] == 1825).all()
        and (data["closure"][mask] < 1e-8).all()
        and (data["negative"][mask] >= 0).all()
        and (data["negative"][mask] <= 1825).all(),
        "gate",
    )
    np.testing.assert_array_equal(data["clock"], np.where(mask, np.arange(1, 11)[None, :] * 87600, -1))
    previous = np.zeros((n, 10, 2))
    previous[:, 1:] = data["years"][:, :-1, 0, -1, 2:4]
    np.testing.assert_allclose(data["origin"][mask], previous[mask], rtol=1e-12, atol=1e-10)
    require(
        sum(length == 10) == rec["passed"] and sum((length == 10) & (data["negative"].sum(1) == 0)) == rec["strict"],
        "strict or signed coverage",
    )
    return rec, data


def release(home, group, number, sites, epoch, binding, arrays, log):
    tag = pin.label(group, number, epoch)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    checksum = route.write(home / (tag + ".npz"), stream.getvalue())
    good = arrays["length"] == 10
    rec = dict(
        name=tag,
        group=group,
        sites=list(sites),
        epoch=epoch,
        binding=binding,
        pin=pin.PINS[f"epoch-{epoch:02}.npz"],
        sha256=checksum,
        passed=int(good.sum()),
        strict=int(np.sum(good & (arrays["negative"].sum(1) == 0))),
        **log,
    )
    seal(home, tag + ".json", rec)
    reopened, _ = read(home, group, number, sites, epoch, binding)
    require(reopened == rec, "receipt roundtrip")
    return rec


def allocate(n):
    return dict(
        length=np.zeros(n, np.int16),
        daily=np.full((n, 10, len(M.COLUMNS), len(ORDER)), np.nan),
        years=np.full((n, 10, 2, 5, len(M.SCALAR)), np.nan),
        negative=np.full((n, 10), -1, np.int32),
        closure=np.full((n, 10), np.nan),
        clock=np.full((n, 10), -1, np.int64),
        origin=np.full((n, 10, 2), np.nan),
    )


def compare(sites, arrays, reference):
    """Compare the 50 year ends, not the rounded score. Preserve discrepancies."""
    differences = {}
    max_gap = 0.0
    for i, s in enumerate(sites):
        count = int(arrays["length"][i])
        x = arrays["years"][i, :count].transpose(1, 0, 2, 3).reshape(2, 5 * count, -1 if count else len(M.SCALAR))
        row = reference[s]
        np.testing.assert_array_equal(x[1, :, 2:4], row["reference"][: 5 * count] if count else np.empty((0, 2)))
        if count:
            gap = float(np.max(np.abs(x[0, :, 2:4] - np.asarray(row["predicted"][: 5 * count]))))
            max_gap = max(max_gap, gap)
        else:
            gap = None
        if count != 10 or gap > pin.TOL or int(arrays["negative"][i].sum()) != row["negative_days"]:
            differences[s] = [count * 5, gap]
    return max_gap, differences

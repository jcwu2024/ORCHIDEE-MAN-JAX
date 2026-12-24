"""Float64 D5 training shards, with disjoint files for the 35-year prefix and suffix.

No suffix bytes are opened when the caller requests the earlier time experiment.
The initial column, six-hour samples and original DIM2 forcing are shared by all
arms. Each target contains only fields consumed by the two current objectives.
"""

from time import perf_counter, process_time

import numpy as np

from . import compact_package as pkg
from . import multisoil_common as common
from . import multisoil_filters as codec
from . import multisoil_input as inputs
from . import multisoil_labels as labels
from . import teacher50_source as source
from . import teacher50_store as store
from .delivery_capture import verify

SOURCES = (
    *labels.SOURCES,
    "multisoil_cache",
    "multisoil_filters",
    "multisoil_net",
    "teacher50_data",
    "bridge_origin_data",
    "daily_joint",
    "daily_boundary",
)
PERIODS = ((1961, 1995), (1996, 2010))
TARGETS = (
    "obs",
    "humrel",
    "qsurf",
    "next_humrel",
    "next_qsurf",
    "growth",
    "shumdiag",
    "stempdiag",
    "lai",
    "veget",
    "vcmax",
    "temp_growth",
    "inundation",
    "moisture",
    "roots",
)


def periods(last):
    verify(type(last) is int and last in (1995, 2010), "choose the 35- or 50-year study explicitly")
    return PERIODS[:1] if last == 1995 else PERIODS


def split(data, prefix):
    return {k.removeprefix(prefix + "."): v for k, v in data.items() if k.startswith(prefix + ".")}


def join(parts):
    verify(parts and all(p.keys() == parts[0].keys() for p in parts), "cache shard columns")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def example(start, days, fields, params):
    from . import bridge_origin_data, daily_fit, teacher50_data

    n = len(days.end_clock)
    verify(
        set(fields) == set(TARGETS) and all(v.shape[0] == n and np.isfinite(v).all() for v in fields.values()),
        "process targets",
    )
    verify(params.shape == (4,) and params.dtype == np.float64 and np.isfinite(params).all(), "arm parameters")
    case = bridge_origin_data.Case(**start, days=days)
    sample = daily_fit.sample(case.site, case.column, case.days, fields)
    return teacher50_data.Example(case, params, sample, fields["obs"])


def check_properties(start, material):
    from . import multisoil_net as net

    hj = start["site"].heat.njsc
    actual = np.asarray(net.properties(hj))
    mapping = dict(mcs="mcs_mineral", mcf="mcf_mineral", mcw="mcw_mineral")
    truth = np.array([material[mapping.get(k, k)] for k in net.CHANNELS])
    np.testing.assert_array_equal(actual, truth)
    verify(material["porosity"] == material["mcs_mineral"], "mineral porosity")
    return dict(zip(net.CHANNELS, actual.tolist(), strict=True))


def write_fields(path, fields, mode):
    return store.saved(path, codec.pack(fields) if mode == codec.FORMAT else fields)


def read_fields(path, pin, mode):
    fields = pkg.read_npz(path, pin)
    return codec.unpack(fields) if mode == codec.FORMAT else fields


def write_drivers(where, folder, weather, mode):
    start = pkg.read_npz(folder / "initial.npz", weather["initial"])
    initial = store.saved(where / "initial.npz", start)
    records = {}
    for first, last in PERIODS:
        ends = range(first + 4, last + 1, 5)
        data = {}
        for kind, combine in (("raw", join), ("half", source.join)):
            x = combine([pkg.read_npz(folder / f"{kind}-{e}.npz", weather["blocks"][str(e)][kind]) for e in ends])
            data.update({kind + "." + k: v for k, v in x.items()})
        records[str(last)] = write_fields(where / f"forcing-{last}.npz", data, mode)
    return initial, records


def write_arm(where, folder, record, params, arm, mode):
    tables, parts, meta = {}, [], None
    for end, header, fields, _, _ in labels.read(folder, record, params, arm):
        link = header["link"]
        if meta is None:
            meta = link
        verify(link == meta, "constant arm")
        parts.append({k: fields[k] for k in TARGETS})
        if end in (1995, 2010):
            tables[str(end)] = write_fields(where / f"{arm}-{end}.npz", join(parts), mode)
            parts = []
    verify(not parts and len(tables) == 2, "two target partitions")
    return dict(link=meta, files=tables)


def read_data(folder, site, record, arm, *, last):
    windows = periods(last)
    verify(
        record["format"] in (codec.RAW, codec.FORMAT) and record["site"] == site and arm in record["arms"],
        "cache identity",
    )
    start = pkg.rebuild(pkg.read_npz(folder / "initial.npz", record["initial"]))
    verify(set(start) == {"site", "column", "params", "seed"} and int(start["column"].clock) == 0, "clock-zero schema")
    np.testing.assert_array_equal(start["site"].heat.njsc, [record["njsc"]])
    np.testing.assert_array_equal(start["column"].plant.carbon, 0)
    np.testing.assert_array_equal(start["params"], record["paper"]["parameter_readback"])
    np.testing.assert_array_equal(start["site"].arjv, record["paper"]["arjv"])
    verify(check_properties(start, record["materials"]) == record["properties"], "site material changed")
    meta = record["arms"][arm]
    verify(
        meta["link"] == labels.binding(site, arm, record["inputs"], start["params"], record["label_sources"]),
        "parameter link",
    )
    raw, half, target = [], [], []
    for first, end in windows:
        n = (end - first + 1) * 365
        data = read_fields(folder / f"forcing-{end}.npz", record["drivers"][str(end)], record["format"])
        a, b = split(data, "raw"), split(data, "half")
        verify(
            len(a) + len(b) == len(data)
            and a.keys() == {*source.RAW, "Height_Lev1", "Height_Levuv"}
            and all(v.shape == (n, 4) and v.dtype == np.float64 and np.isfinite(v).all() for v in a.values()),
            "six-hour arrays",
        )
        z = read_fields(folder / f"{arm}-{end}.npz", meta["files"][str(end)], record["format"])
        verify(set(z) == set(TARGETS) and all(len(v) == n for v in z.values()), "target length")
        raw.append(a)
        half.append(b)
        target.append(z)
    days = source.check_weather(source.join(half), record["years"][: last - 1960], start)
    return example(start, days, join(target), np.asarray(meta["link"]["params"])), join(raw)


def load(folder, site, arm, *, last, pin):
    verify(isinstance(pin, str) and len(pin) == 64, "published cache pin required")
    record, _ = common.verified(folder, site, "cache", pin)
    return read_data(folder, site, record, arm, last=last)


def compare_batch(ex, direct):
    import jax

    from . import multisoil_net as net

    result = {}
    for mode in ("conditional", "joint"):
        a, b = net.item(ex, mode), net.item(direct, mode)
        verify(jax.tree.structure(a) == jax.tree.structure(b), "batch tree")
        left, right = map(jax.tree.leaves, (a, b))
        for x, y in zip(left, right, strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y), strict=True)
        result[mode] = dict(values=sum(np.size(x) for x in left), fields=len(left))
    return result


def verify_prefix(where, src, lab, r, teacher, site, arm, last):
    before = perf_counter(), process_time()
    ex, raw = read_data(where, site, r, arm, last=last)
    cost = store.elapsed(before)
    start, days, expected, _ = inputs.load(src, site, last, digest=r["inputs"], with_raw=True)
    store.equal(raw, expected)
    parts = [
        {k: fields[k] for k in TARGETS} for _, _, fields, _, _ in labels.read(lab, teacher, start["params"], arm, last)
    ]
    direct = example(start, days, join(parts), np.asarray(start["params"]) * labels.ARMS[arm])
    return dict(read=cost, days=len(ex.obs), raw=sum(x.size for x in raw.values()), **compare_batch(ex, direct))


def run(args, report):
    parent, site = args.output.parent, args.site
    src, lab = parent / args.inputs, parent / args.labels
    weather, pin = common.verified(src, site, "input")
    teacher, token = common.verified(lab, site, "labels")
    verify(teacher["inputs"] == pin and teacher["paper"] == weather["paper"], "shared deck and weather")
    verify(teacher["materials"] == weather["materials"], "shared soil")
    # A base-only method shard must also match the uninstrumented control.
    # Separate perturbation-only shards can never masquerade as that control.
    if "base" in teacher["arms"]:
        ctl, report["control"] = common.verified(parent / args.control, site, "control")
        verify(
            ctl["inputs"] == pin and ctl["labels"] == token and ctl["trace"]["bits_different"] == 0 and ctl["passed"],
            "physical instrument control and D2 regression",
        )
    report.update(
        format=codec.FORMAT if args.packed else codec.RAW,
        inputs=pin,
        labels=token,
        paper=weather["paper"],
        years=weather["years"],
        materials=weather["materials"],
        arms={},
        label_sources=teacher["source"],
        mode="method pilot only",
    )
    start = pkg.rebuild(pkg.read_npz(src / "initial.npz", weather["initial"]))
    report["properties"] = check_properties(start, weather["materials"])
    report["initial"], report["drivers"] = write_drivers(args.output, src, weather, report["format"])
    for arm in teacher["arms"]:
        report["arms"][arm] = write_arm(args.output, lab, teacher, start["params"], arm, report["format"])
        report["arms"][arm]["checks"] = {
            str(k): verify_prefix(args.output, src, lab, report, teacher, site, arm, k) for k in (1995, 2010)
        }
        print(site, arm, report["arms"][arm]["checks"], flush=True)
    report["bytes"] = {p.name: p.stat().st_size for p in args.output.glob("*.npz")}


if __name__ == "__main__":
    p = common.parser(__doc__)
    p.add_argument("--packed", action="store_true", help="lossless integer and byte filters before compression")
    for name in ("inputs", "labels", "control"):
        stem = "input" if name == "inputs" else name
        p.add_argument("--" + name, default=stem + "-01", choices=[stem + f"-{i:02}" for i in range(1, 5)])
    common.job(p.parse_args(), "cache", SOURCES, run)

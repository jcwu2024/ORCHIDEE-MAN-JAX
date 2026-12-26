"""Independent numeric check of the two D6 pilot pairs, cold starts and January traces.

Only NumPy and trusted local run manifests. No imports of simulation or training
code, no deserialization of annual packets, no writes, no external data search.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O")

# SHA-256 of run.json, also recorded in each producer's completion marker.
PINS = {
    "249.0-113.0": {
        "pair": ["pair-249-01", "aa1118ee28d8ea9e01dd9db5d80b179212d6ea9f644dfe7b4842f7f5afe57dc4"],
        "origin": ["check-249-origin-02", "a70ad2e548c441afad2bd9f298455a23c9c20cd9bbd58641ccdefcd1e543a91b"],
        "january": ["check-249-january-02", "f7873a0254abc1b5d4d78540ae86682cd3e66560bf68a2ab4010f2f1e13472fe"],
        "dawn": ["dawn-249-01", "bac42c1de4eeb126b88fb13d3b56b9bafe2d5eb12e3c257b0f49db95c47ad10c"],
        "trace": ["phase-trace-249-01", "8f689372823442bae4dfb16e626128cbd07550d7981714b8646e2ebc9641c85a"],
    },
    "141.0-075.0": {
        "pair": ["pair-141-01", "2bb4d96c97b9cbc80787b3c7c6668ec91aebf8f8693b767794d15f93a03b2d89"],
        "origin": ["check-141-origin-02", "58b06cb51ad974f0e8214aefa42536dcad672ef54fc6bedbb1711614e3b5541c"],
        "january": ["check-141-january-02", "d78a83a3aabf3f20f3d9ffe0bb6622821af819043f10683ca75fb81a5ade0d94"],
        "dawn": ["dawn-141-01", "6273efb361da15e61575cfff0d905b407e84fc86bcccb0828f0974da471bb77f"],
        "trace": ["phase-trace-141-01", "6733b9478b34ba9e7e9f6f7c439fbaeccf611f01e9f88f4722b9d67df45ab551"],
    },
}
TEN = "GPP NPP AGB BGB resp_maint resp_growth biomass co2_to_bm bm_to_litter turnover_daily".split()
DAWN = "lai veget vcmax temp_growth inundation".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, pin):
    assert digest(path) == pin, path
    return json.loads(path.read_bytes())


def sealed(folder, pin):
    assert json.loads((folder / "complete.json").read_bytes()) == {"report": pin}
    return read(folder / "run.json", pin)


def pack(path, pin, keys=None):
    assert digest(path) == pin, path
    with np.load(path, allow_pickle=False) as z:
        fields = {k: z[k] for k in (z.files if keys is None else keys)}
    assert all(np.isfinite(v).all() for v in fields.values())
    return fields


def same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def daily(folder, pair):
    full = sealed(folder, pair["reference"])
    assert full["site"] == pair["site"] and full["physics"] == pair["physics"]
    parts = []
    previous = "-"
    for i, y in enumerate(map(str, range(1961, 2011))):
        year = folder / y
        pin = full["years"][y]
        row = read(year / "year.json", pin)
        link = json.loads((year / "link.json").read_bytes())
        assert (link["previous"], link["annual"], link["year"]) == (previous, pin, int(y))
        assert row["site"] == pair["site"] and row["fields"] == TEN
        assert row["initial_clock"] == 17520 * i and row["last_clock"] == 17520 * (i + 1)
        assert row["deck_sha256"] == pair["deck"]["original"] and row["before"] == row["after"]
        path = year / "days.npy"
        assert digest(path) == row["daily"]
        a = np.load(path, allow_pickle=False)
        assert a.shape == (365, 10) and a.dtype == np.float64 and np.isfinite(a).all()
        assert abs(row["initial"] - (parts[-1][-1, 6] if parts else 0.0)) < 1e-8
        parts.append(a)
        previous = pin
    return np.concatenate(parts)


def targets(trace, days, start):
    n = len(days)
    np.testing.assert_array_equal(trace["clock"], np.arange(start, start + 48 * n))
    assert not trace["snowdz"].any()
    fields = {"obs": days[:, :6]}
    for k in ("qsurf", "humrel"):
        same(trace[k][1:], trace["exit_" + k][:-1])
        fields[k] = trace[k].reshape(n, 48)
        fields["next_" + k] = trace["exit_" + k][47::48]
    for k in DAWN:
        fields[k] = trace[k][::48]
        same(np.repeat(fields[k], 48), trace[k])
    for k in ("growth", "shumdiag", "stempdiag"):
        fields[k] = trace[k].reshape((n, 48, *trace[k].shape[1:]))
    for k in ("roots", "moisture"):
        fields[k] = trace[k][47::48]
    np.testing.assert_allclose(trace["gpp"].reshape(n, 48).sum(1), days[:, 0], atol=1e-13, rtol=1e-13)
    assert len(fields) == 15
    return fields


def window(x, site, pin, pair, full, labels_folder, labels_sha):
    folder = x / pin[0]
    checked = sealed(folder, pin[1])
    cold = checked["cold"]
    assert checked["site"] == site and checked["identity"] == pair["identity"]
    assert checked["pair"] == PINS[site]["pair"]
    assert checked["reader_passed"] and not checked["training_ready"] and checked["targets_vs_phase"]["beyond"] == 0
    assert digest(folder / "targets.npz") == checked["targets"]
    journal = pack(folder / "journal.npz", checked["journal"])
    capture = x / checked["capture"][0]
    native = sealed(capture, checked["capture"][1])
    assert native["passed"] and not native["state_changes"] and native["identity"] == pair["identity"]
    trace = pack(capture / "trace.npz", native["readout"]["trace"])
    assert journal.keys() == trace.keys() | {"daily"}
    for k in trace:
        same(trace[k], journal[k])
    offset = 0 if cold else 366
    n = 29 if cold else 28
    start = offset * 48 + 1
    days = full[offset : offset + n]
    same(journal["daily"], days)
    for mode in ("plain", "readout"):
        data = pack(capture / (mode + ".npz"), native[mode]["daily"])
        same(days[-28:], data["days"])
    fields = targets(trace, days, start)
    labels = pack(labels_folder, labels_sha, fields)
    for k, v in fields.items():
        assert checked["fields"][k] == list(v.shape)
        trial = labels[k][offset : offset + n]
        gap = abs(trial - v)
        assert float(gap.max()) == checked["targets_vs_phase"]["absolute"][k]
        assert np.all(gap <= 1e-8 + 1e-10 * abs(v))
    if cold:
        name, token = PINS[site]["dawn"]
        r = sealed(x / name, token)
        assert r["passed"] and r["capture"] == checked["capture"]
        for k, v in pack(x / name / "precalls.npz", r["direct"]).items():
            same(v, trace[k][1:48])
    return dict(
        days=n,
        values=sum(z.size for z in fields.values()),
        first=start,
        ice=int((trace["frozen"].max(axis=1) > 0).sum()),
    )


def check_site(root, x, site, references):
    name, token = references["pair"]
    folder = x / name
    pair = sealed(folder, token)
    assert pair["site"] == site and pair["passed"] and pair["selected"] == "compact"
    assert not pair["events"] and not pair["training_ready"] and pair["arm"] == "base"
    assert len(pair["phase_states"]) == 101 and all(not v["beyond"] for v in pair["phase_states"].values())
    assert len(pair["annual"]) == 50 and all(r["passed"] for r in pair["annual"].values())
    full = daily(root / "outputs/research/monthly_coarse_graining/expand_837c9fb5/sites" / site / "native-01", pair)
    candidate = x / pair["candidate"]
    trial = sealed(candidate, pair["candidate_sha"])
    assert trial["identity"] == pair["identity"] and not trial["control"]["bits_different"]
    selected = pack(folder / "selected.npz", pair["selection"])["days"]
    for key in ("plain", "labels"):
        mode = trial["runs"][key]
        fields = pack(candidate / key / "daily.npz", mode["files"]["daily"])
        assert len(fields) == 33 and fields["carbon.valid"].all()
        np.testing.assert_array_equal(fields["clock"], 48 * np.arange(1, 18251))
        carbon = np.column_stack(
            [
                fields["obs"],
                fields["carbon.live_carbon"],
                np.r_[mode["amount"], np.zeros(18249)],
                fields["carbon.death"],
                fields["carbon.turnover"],
            ]
        )
        same(selected, carbon)
    for a in (selected, full):
        assert a.shape == (18250, 10) and a.dtype == np.float64
        npp = a[:, 0] - a[:, 4] - a[:, 5] - a[:, 1]
        flow = np.diff(np.r_[0.0, a[:, 6]]) - a[:, 7] + a[:, 8] + a[:, 9] - a[:, 1]
        assert max(abs(npp).max(), abs(flow).max()) <= 1e-8
    gap = abs(selected - full)
    assert np.max(gap) <= 1e-8 and not ((selected[:, 0] == 0) != (full[:, 0] == 0)).any()
    assert dict(zip(TEN, gap.max(0).tolist(), strict=True)) == pair["daily"]["by_field"]
    assert gap[364::365, 2:4].max(0).tolist() == pair["max_abs_year_end"]
    labels = candidate / "labels/labels-1965.npz"
    pin = trial["runs"]["labels"]["files"]["labels-1965"]
    windows = {k: window(x, site, references[k], pair, full, labels, pin) for k in ("origin", "january")}
    name, token = references["trace"]
    run = sealed(x / name, token)
    assert run["observations_neutral"] and run["pair"] == references["pair"]
    assert not any(e["different"] for e in run["phase_events"].values())
    capture = x / run["capture"][0]
    source = sealed(capture, run["capture"][1])
    native = pack(capture / "trace.npz", source["readout"]["trace"])
    flags = {}
    for variant in ("legacy", "phase"):
        if variant not in run:
            continue
        steps = pack(x / name / (variant + ".npz"), run[variant]["steps"])
        diff = run["vs_native"][variant]
        for key, metric in diff["absolute"].items():
            raw = native["moisture" if key == "mc" else key]
            delta = abs(steps[key][1:].reshape(raw.shape) - raw)
            assert float(np.max(delta)) == metric
            outside = delta > 1e-8 + 1e-10 * abs(raw)
            if key == "soilflx":
                flags[variant] = native["clock"][outside].tolist()
                assert flags[variant] == diff["flux_steps"]
            else:
                assert not outside.any()
    return dict(
        native_years=50,
        values=selected.size,
        maximum=pair["daily"]["by_field"],
        windows=windows,
        flux_exceptions=flags,
        extra_phase_passed=run["passed"],
    )


def main(root):
    x = root / "outputs/research/compact-physics/20261226-freeze-labels"
    result = {s: check_site(root, x, s, pins) for s, pins in PINS.items()}
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

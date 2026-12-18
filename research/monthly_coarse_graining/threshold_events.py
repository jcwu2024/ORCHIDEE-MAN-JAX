"""Reproduce the 109/2002 root transitions, with and without flux interventions."""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

from .delivery_capture import digest_state, sha, verify
from .memory_swap import D, weights
from .paired_cost import pin
from .threshold_capture import CHECKPOINT, SITE


def mask(roots):
    import numpy as np

    return (np.asarray(roots) > 0) @ (2 ** np.arange(11))


def start(s, field, x, day):
    import numpy as np

    from jax_orchidee.sechiba import enerbil as en

    from .exchange import Air, wind_at_2m

    air = Air(field("qsintveg"), field("rstruct"), field("evap_bare_lim"), s.humidity)
    sat = en.qsat_moisture_qsatcalc(np.array([field("temp_sol")]), np.array([x[day, 0, 1]]))[0]
    weather = np.zeros((*x.shape[:2], 14))
    weather[day:, :, :9] = x[day:]
    weather[day:, :, 5] = wind_at_2m(x[day:, :, 5], field("z0m"))
    growth = s.temp
    for i in range(day, len(x)):
        weather[i, :, 8] = growth
        growth = (19 * growth + x[i, :, 0].mean() - 273.15) / 20
    return (s, air, float(sat)), weather


def packet(directory, day, row, x, meta=None):
    import numpy as np

    from .causal_data import start_from_fields

    blob = (directory / f"d{day}.pkl").read_bytes()
    if meta is not None:
        verify(sha(blob) == meta["packets"][str(day)], "packet hash")
    state = pickle.loads(blob)
    verify(
        row["day"] == day
        and int(state.source_clock_runtime.last_applied_istp) == row["clock"]
        and digest_state(state) == row["state_sha256"],
        "restart",
    )
    fields = state.fields_by_component

    def field(key):
        return float(np.asarray(fields[D][key]).ravel()[-1])

    return start(start_from_fields(fields), field, x, day)


def inputs(args, days):
    import jax
    import numpy as np

    from .canopy_cost import capture, prepare
    from .causal_data import from_v6

    dest = args.capture / "recorded"
    info = {}
    for mode in ("control", "recorded"):
        path = args.capture / mode
        ledger = (path / "days.jsonl").read_bytes()
        rows = [json.loads(r) for r in ledger.splitlines()[:days]]
        verify(
            len(rows) == days and all(r["clock"] == 718320 + 48 * i and r["day"] == i for i, r in enumerate(rows, 1)),
            "clock",
        )
        if mode == "control":
            control = rows
        else:
            verify(rows == control, "observer mismatch")
        if days == 365:
            meta = json.loads((path / "run.json").read_bytes())
            verify(meta["ledger"] == sha(ledger) and meta["checkpoint"] == CHECKPOINT and meta["site"] == SITE, mode)
            info[mode] = meta
    if days == 365:
        for key in ("ledger", "deck_sha256", "forcing", "parameters", "arjv", "source"):
            verify(info["control"][key] == info["recorded"][key], key)
    path = dest / f"frames_{days}.npz"
    frames_sha = sha(path.read_bytes())
    if info:
        verify(frames_sha == info["recorded"]["frames"][str(days)], "frames")
    with np.load(path) as data:
        f = dict(data)
    np.testing.assert_array_equal(f["istp"].ravel(), np.arange(718321, 718321 + days * 48))
    np.testing.assert_array_equal(mask(f["roots"][:, -1]), [r["mask"] for r in rows])
    x, dz, zz, old, p, gas, d, mc, entry = from_v6(args, 1, 2002)
    panel = (args.panel / "run.json").read_bytes()
    ref = json.loads(panel)
    frames, _, _, _, source = capture(args.root)
    verify(
        entry in ref["inputs"]
        and source == ref["template"]
        and jax.default_backend() == "cpu"
        and jax.config.x64_enabled,
        "frozen inputs",
    )
    if info:
        np.testing.assert_allclose(p[::-1][[0, 1, 3, 2]], info["recorded"]["parameters"], atol=1e-12, rtol=0)
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    coeff = tuple(map(np.array, ref["coeff"]["59"]))
    state, met = packet(dest, 1, rows[0], x, info.get("recorded"))
    weather = {}
    for k, j in zip(("t2m", "pb", "qair", "swdown", "rain", "temp_growth"), (0, 1, 2, 3, 6, 8), strict=True):
        weather[k] = float(abs(met[1:days, :, j] - f[k][1:]).max())
    for k, v in zip(("arjv", "ca", "control_salinity", "control_inudate"), gas, strict=True):
        weather[k] = float(abs(f[k][1:] - v).max())
    verify(max(weather.values()) < 1e-7, weather)
    archive = {
        k: float(abs(np.array([r[k] for r in rows]) - d[k][j : days + j]).max())
        for k, j in (("GPP", 0), ("NPP", 0), ("AGB", 1), ("BGB", 1))
    }
    archive.update(
        mc=float(abs(f["liquid"][:, -1] - mc[1 : days + 1]).max()),
        roots=float(abs(f["roots"][:, -1] - d["nroot"][1 : days + 1]).max()),
        mask_days=int((mask(d["nroot"][1 : days + 1]) != mask(f["roots"][:, -1])).sum()),
        initial_carbon=float(abs(state[0].carbon - old.carbon).max()),
    )
    audit = dict(
        entry=entry,
        panel=sha(panel),
        template=source,
        frames=frames_sha,
        weather=weather,
        archive=archive,
        control_days=days,
    )
    return (x, dz, zz, p, gas, template, coeff), (state, met), (rows, f, info), audit


def segment(month, state, par, gas, coeff, weather, a, b, flags=None):
    import jax
    import numpy as np

    verify(1 <= a < b <= len(weather) and b - a <= 31, "window")
    buf = np.zeros((31, 48, weather.shape[-1]))
    buf[: b - a] = weather[a:b]
    if flags is None:
        flags = np.zeros(6)
    new, out = jax.device_get(month(state, par, gas, coeff, buf, int(b - a), np.asarray(flags, dtype=float)))
    verify(np.isfinite(out).all() and abs(out[:, 7:9]).max() < 1e-8, "balances")
    return new, out[: b - a]


def manifest(args, proc, tic, **checks):
    import jax

    source = {
        name: sha(Path(__file__).with_name(name + ".py").read_bytes())
        for name in ("threshold_events", "exchange", "causal_data", "causal_water", Path(sys.argv[0]).stem)
    }
    report = dict(
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        source=source,
        seconds=time.perf_counter() - tic,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
        **checks,
    )
    (args.output / "run.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from jax_orchidee.sechiba import enerbil as en
    from jax_orchidee.sechiba import hydrol as hy

    from .audit_v6 import write_csv
    from .causal_water import column
    from .exchange import advance_month

    (_, dz, zz, p, gas, template, coeff), (state, met), (_, f, _), audit = inputs(args, 15)
    w = weights(dz)
    step = column(dz, zz, with_tile=True)
    normal = jax.jit(advance_month(step, template, dz, w))
    traced = jax.jit(advance_month(step, template, dz, w, trace=True))
    plain, control = segment(normal, state, p, gas, coeff, met, 1, 15)
    weather = np.zeros((15, 48, 20))
    weather[:, :, :9] = met[:15, :, :9]
    prev = np.asarray(en.qsat_moisture_qsatcalc(f["surface_temp"].ravel(), f["pb"].ravel())).reshape(-1, 48)
    actual = [
        f["wspeed"],
        prev,
        f["wspeed"] * f["drag"],
        f["qsat_new"],
        f["limit"],
        f["ground"],
        f["bare"],
        f["transpir"],
    ]
    supplied = np.stack(actual, axis=-1)
    target = mask(f["roots"][1:]).ravel()
    true_mc = f["liquid"][1:].reshape(-1, 11)
    true_us = f["uptake"][1:].reshape(-1, 11)
    cases, events = [], []
    traces = {}

    def trial(name, bits="000", flags="000000", window=slice(None)):
        buf = weather.copy()
        if name != "free":
            buf[:, :, 9:17] = supplied
            buf[1:, :, 17:].reshape(-1, 3)[window] = list(map(int, bits))
        end, y = segment(traced, state, p, gas, coeff, buf, 1, 15, list(map(int, flags)))
        if name == "free":
            for a, b in zip(jax.tree.leaves(plain) + [control], jax.tree.leaves(end) + [y[:, :23]], strict=True):
                np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
        z = y[:, 23:].reshape(-1, 44)
        pred = mask(z[:, 21:32])
        wrong = np.flatnonzero(pred != target)
        first = int(wrong[0]) if wrong.size else -1
        result = dict(
            mode=name,
            day=first // 48 + 2 if wrong.size else 0,
            slot=first % 48 + 1 if wrong.size else 0,
            wrong_slots=len(wrong),
            wrong_days=int((pred[47::48] != target[47::48]).sum()),
            last=pred[-1],
            true_last=target[-1],
            max_mc=abs(z[:, 10:21] - true_mc).max(),
            max_us=abs(z[:, 32:43] - true_us).max(),
            gpp=z[:, 0].sum(),
            tr=z[:, 1].sum(),
            net=z[:, 43].sum(),
            c_res=abs(y[:, 7]).max(),
            w_res=abs(y[:, 8]).max(),
        )
        cases.append(result)
        traces[name] = z
        print(name, result["day"], result["slot"], len(wrong), pred[-1], result["max_mc"], flush=True)
        return first

    first = trial("free")
    verify(first >= 0, "expected an event")
    for name, bits in (
        ("ground", "100"),
        ("bare", "010"),
        ("net", "110"),
        ("tr", "001"),
        ("tr_bare", "011"),
        ("tr_ground", "101"),
        ("all", "111"),
    ):
        trial(name, bits)
    for name, flags in (
        ("wind", "100000"),
        ("drag", "101000"),
        ("heat", "010100"),
        ("air", "111100"),
        ("limit", "000010"),
        ("all_air", "111110"),
        ("bounded", "000001"),
    ):
        trial(name, flags=flags)
    for key, interval in (
        ("step", slice(first, first + 1)),
        ("prior", slice(0, first)),
        ("through", slice(0, first + 1)),
        ("after", slice(first + 1, None)),
    ):
        trial(key, "111", window=interval)
    for day in range(2, 16):
        trial(f"day{day}", "111", window=slice(48 * (day - 2), 48 * (day - 1)))
    z = traces["free"]
    pred = mask(z[:, 21:32])

    def margin(mc):
        water = hy.hydrol_layer_moisture_content(mc, dz)
        wilt = hy.hydrol_layer_moisture_content(np.full_like(mc, hy.USDA_MCW[1]), dz)
        return np.asarray(water - wilt)

    free, base = margin(z[:, 10:21]), margin(true_mc)
    init = mask(state[0].soil.roots)
    for i in np.flatnonzero((np.diff(pred, prepend=init) != 0) | (np.diff(target, prepend=init) != 0)):
        flip = (pred[i] ^ (pred[i - 1] if i else init)) | (target[i] ^ (target[i - 1] if i else init))
        for j in np.flatnonzero(flip & (2 ** np.arange(11))):
            row = dict(
                day=i // 48 + 2,
                slot=i % 48 + 1,
                istp=f["istp"][1:].ravel()[i],
                node=j + 1,
                mask=pred[i],
                true_mask=target[i],
                mm=free[i, j],
                true_mm=base[i, j],
                water_delta=w @ (z[i, 10:21] - true_mc[i]),
                rain=f["rain"][1:].ravel()[i],
            )
            for k, col in (("gpp", 0), ("transpir", 1), ("ground", 2), ("bare", 3), ("wet", 4)):
                v = f[k][1:].ravel()
                row.update(
                    {k: z[i, col], "true_" + k: v[i], "cum_delta_" + k: float((z[: i + 1, col] - v[: i + 1]).sum())}
                )
            events.append(row)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "cases.csv", cases)
    write_csv(args.output / "events.csv", events)
    np.savez_compressed(args.output / "trace.npz", **traces)
    manifest(args, proc, tic, **audit)


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    for key in ("root", "archive", "panel", "capture", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=8)
    return cli


if __name__ == "__main__":
    run(parser(__doc__).parse_args())

"""Weather-driven PFT14 hybrid. No teacher values or station lookups during simulation."""

import argparse
import json
import sys
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .fast_assim import PARAMS, carbon_scan, check, export, kernels
from .paired_cost import pin

K = 0.3
POWER = 0.649


def read_weather(folder, year, lat, lon):
    """Extract the exact requested CRUNCEP cell without interpolation or a teacher."""
    import netCDF4
    import numpy as np

    with netCDF4.Dataset(folder / f"cruncep_twodeg_{year}.nc") as nc:
        ((i, j),) = np.argwhere((nc["nav_lat"][:] == lat) & (nc["nav_lon"][:] == lon))
        block = np.ma.stack([nc[name][:, i, j] for name in WEATHER], axis=-1)
        verify(block.shape == (1460, 9) and not np.ma.getmaskarray(block).any(), "forcing grid or gaps")
        return np.asarray(block, dtype=float).reshape(365, 4, 9)


WEATHER = "Tair PSurf Qair Wind_E Wind_N Rainf Snowf SWdown LWdown".split()


def load_case(path, forcing=None):
    import numpy as np

    if forcing is None:
        with np.load(path, allow_pickle=False) as z:
            data = dict(z)
    else:
        data = {k: np.asarray(v) for k, v in json.loads(path.read_bytes()).items()}
        verify("weather" not in data, "use a single meteorological input")
        data["weather"] = np.concatenate(
            [read_weather(forcing, int(data["start"]) + i, *data["env"][:2]) for i in range(len(data["co2"]))]
        )
    verify(set(data) == {"weather", "co2", "initial", "params", "start", "env"}, "case fields")
    data["weather"] = data["weather"].astype(float, copy=False)
    n = len(data["co2"])
    for key, shape in dict(weather=(n * 365, 4, 9), co2=(n,), env=(5,), initial=(21,), params=(4,), start=()).items():
        verify(n > 0 and data[key].shape == shape and np.isfinite(data[key]).all(), key)
    s = data["initial"]
    verify(np.all(s >= 0) and s[0] > 0 and abs(s[17:].sum() - 1) < 1e-7, "initial tree")
    verify(np.all(data["params"] > 0) and data["params"][0] < 1 and np.all(data["co2"] > 0), "parameters")
    return data


def features(weather, co2, env):
    """Causal meteorological summaries. No end padding or whole-window climatology."""
    import numpy as np
    from scipy.signal import lfilter

    t, p, q, u, v, r, s, sw, lw = np.moveaxis(weather, -1, 0)
    t = t - 273.15
    air = t.mean(1)
    rain = np.maximum(0, r + s).sum(1) * 21600
    sw = np.maximum(sw, 0)
    energy = sw.sum(1) * 0.0216
    vpd = np.maximum(0, 0.6108 * np.exp(17.27 * t / (t + 237.3)) - 0.001 * p * q / (0.622 + 0.378 * q))
    wind = np.hypot(u, v)

    def sun(a):
        return (a * sw).sum(1) / np.maximum(1, sw.sum(1))

    def memory(a, tau):
        b = np.exp(-1 / tau)
        return lfilter([1 - b], [1, -b], a, zi=[b * a[0]])[0]

    doy = 2 * np.pi * (np.arange(len(air)) % 365) / 365
    lat, lon, salt, clay, tide = env
    temp = memory(air, 14)
    x = [
        air,
        t.max(1) - t.min(1),
        sun(t),
        sun(vpd),
        vpd.mean(1),
        wind.mean(1),
        sun(wind),
        lw.mean(1),
        np.log1p(rain),
        energy,
        sun(sw),
        sun(r) * 21600,
        np.sin(doy),
        np.cos(doy),
        temp,
        air - temp,
    ]
    for tau in (3, 15, 60, 180):
        x.extend([np.log1p(memory(rain, tau)), memory(vpd.mean(1), tau), memory(energy, tau)])
    x.extend([np.full(len(air), v) for v in (abs(lat), salt, clay, tide)])
    light = energy * (np.repeat(co2, 365) / 340) ** 0.65
    return np.column_stack(x), light, air, temp


def network(weights, x, xp):
    h = xp.tanh(x @ weights["w0"] + weights["b0"])
    h = xp.tanh(h @ weights["w1"] + weights["b1"])
    y = h @ weights["w2"] + weights["b2"]
    return xp.stack((0.5 + 0.5 * xp.tanh(y[:, 0]), 0.55 + 0.45 * xp.tanh(y[:, 1]), y[:, 2]), axis=1)


def encode(case, weights):
    import numpy as np

    x, light, air, temp = features(case["weather"], case["co2"], case["env"])
    pred = network(weights, (x - weights["mu"]) / weights["sd"], np)
    exponent = float(weights["area_power"])
    verify(0 < exponent <= 1, "canopy exponent")
    power = pred[:, 1] if weights.get("resource_power", False) else np.full(len(air), exponent)
    drivers = np.column_stack((pred[:, 0] * light, air, temp + 3 * pred[:, 2], pred[:, 1], power))
    verify(np.isfinite(drivers).all(), "environment")
    return drivers


def model(initial, base, drivers, scale):
    import jax.numpy as jnp

    def flux(lai, vc, x):
        efficiency_light, air, root, resource, exponent = x
        gpp = efficiency_light * (-jnp.expm1(-K * lai)) ** exponent * (vc / 40) ** POWER
        return gpp, air, root, resource

    return carbon_scan(initial, base * scale, drivers, flux)


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64")
    case = load_case(args.case, args.forcing)
    with np.load(args.weights, allow_pickle=False) as f:
        weights = dict(f)
    x = encode(case, weights)
    scale = np.asarray(args.scale, dtype=float)
    p = case["params"] * scale
    verify(np.isfinite(p).all() and (p > 0).all() and p[0] < 1, "parameter scale")
    inputs = (case["initial"], case["params"], x, scale)
    fwd, diff = kernels(model)
    result = tuple(map(np.asarray, fwd(*inputs)))
    y = check(result)
    args.output.mkdir(exist_ok=False, parents=True)
    export(args.output, int(case["start"]), y)
    if args.jacobian:
        jac, aux = diff(*inputs)
        np.testing.assert_allclose(check(aux), y, atol=1e-8, rtol=0)
        verify(np.isfinite(jac).all(), "tangent")
        np.save(args.output / "jacobian.npy", jac)
    np.save(args.output / "year_ends.npy", result[2])
    report = dict(
        command=sys.argv,
        python=sys.executable,
        jax=jax.__version__,
        case=sha(args.case.read_bytes()),
        weather=sha(case["weather"].tobytes()),
        weights=sha(args.weights.read_bytes()),
        source=sha(Path(__file__).read_bytes()),
        carbon=sha(Path(__file__).with_name("fast_assim.py").read_bytes()),
        params=dict(zip(PARAMS, p.tolist(), strict=True)),
        balance=float(np.max(result[1])),
        months=len(y),
        wall_s=time.perf_counter() - tic,
        cpu_s=time.process_time(),
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    print(report["months"], report["balance"], report["wall_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("case", "weights", "output"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--scale", type=float, nargs=4, default=[1, 1, 1, 1], metavar=PARAMS)
    cli.add_argument("--jacobian", action="store_true")
    cli.add_argument("--forcing", type=Path, help="CRUNCEP directory when --case is a JSON initialization file")
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())

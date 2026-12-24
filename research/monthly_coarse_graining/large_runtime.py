"""Run frozen cold-origin D3 weights on prepared atmospheric drivers, without a teacher or a restart."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

FORMAT = 1
AXES = ("VCMAX25", "MAINT_RESP_SLOPE_C", "ALLOC_MIN", "RESIDENCE_TIME")
OUTPUT = ("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth")
COUNTS = dict(m48=34512, m96=75504, m96_soil=78312, wide=261424, lstm=343424)


class Case(NamedTuple):
    site: object
    column: object
    params: object
    seed: object
    days: object


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(folder, kind, pin=None):
    path = Path(folder)
    raw = (path / "manifest.json").read_bytes()
    saved = (path / "sha256.txt").read_text(encoding="ascii").strip()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == saved and (pin is None or digest == pin), "package digest")
    r = json.loads(raw)
    require(
        r["format"] == FORMAT and r["kind"] == kind and tuple(r["axes"]) == AXES and tuple(r["outputs"]) == OUTPUT,
        "incompatible runtime",
    )
    return r, digest


def weights(folder, pin=None):
    import jax

    from . import compact_package, large_boundary
    from .daily_boundary import Norm, Scale

    r, digest = read(folder, "model", pin)
    arch = r["model"]
    require(arch in COUNTS and jax.config.x64_enabled, "unknown network or double precision disabled")
    # Reconstruct shapes only. Every single leaf, including scales, comes from the frozen archive.
    template = large_boundary.initialize(arch)
    scales = Norm(*(Scale(np.empty(shape), np.empty(shape)) for shape in ((13,), (), (11,))))
    leaves, tree = jax.tree.flatten((template, scales))
    raw = compact_package.read_npz(Path(folder) / "network.npz", r["network"])
    require(set(raw) == {"leaf" + str(i) for i in range(len(leaves))}, "unexpected parameters")
    arrays = [raw["leaf" + str(i)] for i in range(len(leaves))]
    for v, t in zip(arrays, leaves, strict=True):
        require(
            v.shape == t.shape and v.dtype == t.dtype == np.float64 and np.isfinite(v).all(), "wrong network values"
        )
    p, norm = jax.tree.unflatten(tree, arrays)
    require(
        all(np.all(x.divisor > 0.0) for x in norm)
        and sum(a.size for a in jax.tree.leaves(p)) == COUNTS[arch] == r["parameters"],
        "weight count or scale",
    )
    return p, norm, digest


def inputs(folder, pin=None):
    from . import compact_driver
    from . import compact_package as pkg

    r, digest = read(folder, "inputs", pin)
    require(r["first_year"] == 1961 and r["years"] == 50, "expected 1961-2010")
    start = pkg.rebuild(pkg.read_npz(Path(folder) / "initial.npz", r["initial"]))
    require(
        set(start) == {"site", "column", "params", "seed"}
        and int(start["column"].clock) == 0
        and not np.any(start["column"].plant.carbon)
        and start["seed"].shape == (21,),
        "cold initialization",
    )
    np.testing.assert_array_equal(start["params"], r["nominal"])
    np.testing.assert_array_equal(start["site"].arjv, r["ARJV"])
    data = pkg.read_npz(Path(folder) / "forcing.npz", r["forcing"])
    require(
        set(data) == {*compact_driver.Atmosphere._fields, "salinity", "tide_height", "precip_snow", "istp", "new_year"},
        "unexpected atmospheric fields",
    )
    days = compact_driver.validate(data, [365] * 50, 0)
    np.testing.assert_array_equal(data["tide_height"], start["site"].tide)
    np.testing.assert_array_equal(days.air.qair[0, 0], start["column"].fast.qsurf)
    np.testing.assert_array_equal(days.air.temp_air[0, 0], start["column"].plant.t2m_month)
    np.testing.assert_array_equal(
        days.air.ccanopy.reshape((50, -1)), np.repeat(np.asarray(r["co2"])[:, None], 17520, axis=1)
    )
    return Case(**start, days=days), digest


class Model:
    """Freeze weather, network and starting site. Only the four physical multipliers vary."""

    def __init__(self, case, p, norm, *, signed=False, reuse=False):
        import jax

        from . import compact_run as run
        from . import large_inference, large_speed
        from .large_eval_core import _admit

        require(jax.config.x64_enabled and jax.default_backend() == "cpu", "D3 requires CPU float64")
        self.years = _admit(case) // 365
        self.nominal = np.array(case.params, dtype=np.float64, copy=True)
        require(
            np.all(self.nominal > 0) and tuple(run.PARAMS) == AXES and tuple(run.OBS) == OUTPUT,
            "physical parameter axes",
        )
        self.nominal.flags.writeable = False
        self._signed = bool(signed)
        self._reuse = bool(reuse)
        self.timing = {}
        self.executables = {}
        values, self.timing["device_put"] = run.measured(lambda: jax.block_until_ready(jax.device_put((case, p, norm))))
        if self.reuse:
            build, self.timing["prepare_build"] = run.compile_checked(large_inference.prepare, *values)
            cache, self.timing["prepare"] = run.execute(build, *values)
            self.values = (cache,)
        else:
            self.values = values
        self.function = large_inference.trajectory if self.reuse else large_speed.trajectory

    @property
    def signed(self):
        return self._signed

    @property
    def reuse(self):
        return self._reuse

    @classmethod
    def load(cls, model_path, input_path, *, model_pin=None, input_pin=None, **options):
        p, norm, m = weights(model_path, model_pin)
        case, i = inputs(input_path, input_pin)
        obj = cls(case, p, norm, **options)
        obj.packages = dict(inputs=i, model=m)
        return obj

    def _run(self, kind, fn, q, *extra):
        from . import compact_run as run

        a = np.asarray(q, dtype=np.float64)
        require(a.shape == (4,) and np.isfinite(a).all() and np.all(a > 0), "four positive parameter multipliers")
        args = (a, *self.values, *extra)
        if kind not in self.executables:
            self.executables[kind], self.timing[kind + "_build"] = run.compile_checked(fn, *args)
        out, self.timing[kind] = run.execute(self.executables[kind], *args)
        return out

    def forecast(self, q=(1.0, 1.0, 1.0, 1.0)):
        """Return all six checked daily outputs in OUTPUT order from a fresh clock zero."""
        from functools import partial

        fn = partial(self.function, signed=self.signed)
        _, daily = self._run("forecast", fn, q)
        return np.asarray(daily.obs)

    def value_and_grad(self, q, cotangent):
        """Return scalar and multiplier gradient. Each year has 12 GPP, 12 Ra, one AGB and one BGB."""
        import jax
        import jax.numpy as jnp

        from . import daily_inverse
        from .checked_fit import preserve_checks

        c = np.asarray(cotangent, dtype=np.float64)
        require(c.shape == (26 * self.years,) and np.isfinite(c).all(), "invalid output weights")

        def weighted(q, *values):
            _, daily = self.function(q, *values[:-1], signed=self.signed)
            return jnp.vdot(values[-1], daily_inverse.observe(daily.obs))

        fn = jax.value_and_grad(preserve_checks(weighted))
        value, grad = self._run("derivative", fn, q, c)
        require(np.isfinite(value) and np.isfinite(grad).all(), "nonfinite projection or derivative")
        return float(value), np.asarray(grad)


def command(args):
    import sys
    from time import perf_counter, process_time

    import psutil

    start, cpu = perf_counter(), process_time()
    psutil.Process().cpu_affinity([args.cpu])
    import jax

    import jax_orchidee

    from . import compact_package, large_eval_core, large_speed
    from .fit_horizon import write

    model = Model.load(
        args.model,
        args.inputs,
        model_pin=args.model_pin,
        input_pin=args.input_pin,
        signed=args.signed,
        reuse=args.reuse_weather,
    )
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    report = dict(
        **model.packages,
        command=sys.argv,
        python=sys.executable,
        module=jax_orchidee.__file__,
        jax=jax.__version__,
        runtime_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        signed=args.signed,
        weather_reuse=args.reuse_weather,
        multipliers=args.multipliers,
        axes=AXES,
        outputs=OUTPUT,
        annual=("end_AGB", "end_BGB", "sum_GPP", "sum_NPP", "sum_resp_maint", "sum_resp_growth"),
        nominal=model.nominal.tolist(),
        timing=model.timing,
        cpu=args.cpu,
    )
    try:
        daily = model.forecast(args.multipliers)
        annual = large_eval_core.annual(daily)
        report.update(
            negative_days=int((daily[:, 0] < 0.0).sum()),
            last_stocks=annual[-1, :2].tolist(),
            archive=compact_package.save_npz(path / "forecast.npz", dict(daily=daily, annual=annual)),
        )
        if args.gradient:
            value, g = model.value_and_grad(args.multipliers, large_speed.projection(model.years))
            report.update(value=value, multiplier_gradient=g.tolist(), physical_gradient=(g / model.nominal).tolist())
        mem = psutil.Process().memory_info()
        report.update(
            wall_s=perf_counter() - start, cpu_s=process_time() - cpu, peak_bytes=getattr(mem, "peak_wset", None)
        )
        write(path / "run.json", report)
        print(json.dumps(report, allow_nan=False))
    except Exception as exc:
        write(path / "failure.json", dict(report, reason=str(exc), error_type=type(exc).__name__))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-pin")
    parser.add_argument("--input-pin")
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--multipliers", type=float, nargs=4, default=[1.0] * 4, metavar=AXES)
    parser.add_argument("--signed", action="store_true")
    parser.add_argument("--reuse-weather", action="store_true")
    parser.add_argument("--gradient", action="store_true", help="standard 26-output/year projection")
    command(parser.parse_args())

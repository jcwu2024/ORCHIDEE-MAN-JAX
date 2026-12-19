"""Shared inversion adapters for the rooted and flux daily forecast models."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import compact_package as package
from . import daily_inverse as inverse
from . import flux_assess, rooted_assess, shared_inverse
from . import shared_assess as assess
from . import shared_data as data
from .compact_run import ENV, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime


class EncodedInverse:
    """Prepare a checked, shared four-direction JVP with dynamic case operands."""

    @classmethod
    def provenance(cls, folder, step):
        return cls.load_weights(folder, step)[2]

    def __init__(self, folder, ck):
        self.p, self.norm, loaded = self.load_weights(folder, ck["step"])
        verify(loaded == ck, "weight provenance")
        self.cache = shared_inverse.Executables()

    def prepare(self, case, days):
        import jax

        model = self.model()

        def prepare(p, norm, state, weather):
            return model.begin(p, state), model.encode(p, norm, weather)

        def daily(q, site, initial, params, encoded, p, norm):
            return model.scan(site, initial, q * params, encoded, p, norm)[1].obs

        args = jax.block_until_ready(jax.device_put((self.p, self.norm, case.state, days)))
        prep, prep_build = self.cache.get("prepare", prepare, *args)
        (initial, encoded), prep_time = execute(prep, *args)
        values = jax.block_until_ready(jax.device_put((case.site, initial, case.params, encoded, self.p, self.norm)))
        q0 = np.ones(4, dtype=np.float64)
        exe, build = self.cache.get("inverse", inverse.matrix(daily), q0, *values)

        def call(q):
            q = np.asarray(q, dtype=np.float64)
            verify(q.shape == (4,) and np.isfinite(q).all(), "four finite parameter multipliers")
            return execute(exe, q, *values)

        return call, dict(weather_build=prep_build, weather=prep_time, inverse_build=build)


class Rooted(EncodedInverse):
    forecast = rooted_assess.Rooted
    name = forecast.name
    sources = forecast.sources

    @staticmethod
    def load_weights(folder, step):
        from .rooted_boundary import load_fit

        return load_fit(folder, step)

    @staticmethod
    def model():
        from . import rooted_model

        return rooted_model


class Flux(EncodedInverse):
    forecast = flux_assess.Flux
    name = forecast.name
    sources = forecast.sources

    @staticmethod
    def load_weights(folder, step):
        from .flux_run import load_weights

        loaded = load_weights(folder, step)
        return loaded.p, loaded.norm, loaded.receipt

    @staticmethod
    def model():
        from . import flux_model

        return flux_model


BACKENDS = {b.name: b for b in (Rooted, Flux)}


def adapter_contract(output, backend):
    """Separate inversion implementation identity from the frozen forecast identity."""
    return dict(
        output=str(output.resolve()),
        backend=backend.name,
        adapter=scripts(("inverse_backend",)),
        forecast=scripts(backend.sources),
        protocol=assess.protocol(),
    )


def immutable(path, record):
    """An identical pre-existing receipt can be adopted, but never overwritten."""
    raw = json.dumps(record, indent=2, allow_nan=False).encode("utf8")
    try:
        with path.open("xb") as stream:
            stream.write(raw)
    except FileExistsError:
        verify(path.read_bytes() == raw, f"immutable backend receipt changed: {path}")
    return sha(raw)


def run(args, backend):
    """Use the unchanged shared inversion, including its partition and freeze guards."""
    # The sidecar must exist before model work starts, including a hard memory
    # watchdog exit. It has no influence on the frozen assessment fingerprint.
    contract = adapter_contract(args.output, backend)
    source = args.output.with_name(args.output.name + ".inverse_backend.json")
    if args.resume:
        verify(source.is_file(), "missing inverse adapter resume receipt")
    else:
        verify(not args.output.exists(), "output already exists")
    source.parent.mkdir(parents=True, exist_ok=True)
    digest = immutable(source, contract)
    result = shared_inverse.run(args, backend)
    verify(
        adapter_contract(args.output, backend) == contract and sha(source.read_bytes()) == digest,
        "inverse adapter source changed",
    )
    raw = (args.output / "run.json").read_bytes()
    report = sha(raw)
    complete = json.loads((args.output / "complete.json").read_bytes())
    verify(complete["run"] == report and result["complete"], "inversion completion")
    verify(
        result["contract"]["candidate"]["backend"] == backend.name
        and result["contract"]["candidate"]["source"] == contract["forecast"],
        "forecast fingerprint changed",
    )
    immutable(args.output / f"inverse-backend-{report}.json", dict(run=report, adapter=digest))
    return result


def training_case(args, ident, physics):
    """Admit only the named training case from a completed training receipt."""
    meta = json.loads((args.fit / "run.json").read_bytes())
    roster = meta["roster"]
    verify(roster["group"] == "train" and roster["selection"] == data.SELECTION, "training roster")
    ordered = data.group_sites(args.panel, "train", roster["prefix"])
    verify([r["site"] for r in roster["rows"]] == ordered, "training prefix")
    ck = assess.provenance(args.fit, args.step, roster)
    (row,) = [r for r in roster["rows"] if r["site"] == args.site and r["status"] == "admitted"]
    # load_case opens only the verified numeric case, without any target array.
    case = data.load_case(args.panel, ident, physics, row, count=shared_inverse.CALIBRATION_DAYS)
    return case, ck, row


def smoke(args, backend):
    """Test projection and finite JVP on training inputs, without fitting to targets."""
    t, c = perf_counter(), process_time()
    verify(shared_inverse.available_virtual() > 9 * 2**30, "less than 9 GiB system commit")
    proc, ident = runtime(args)
    verify(
        all(os.getenv(k) == "1" for k in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
        "single-thread environment",
    )
    case, ck, row = training_case(args, ident, identity(args)["physics"])
    record = dict(
        **identity(args),
        runtime=ident,
        environment={k: os.getenv(k) for k in ENV},
        site=args.site,
        row=row,
        origin=case.origin,
        days=len(case.days.end_clock),
        source=adapter_contract(args.output, backend),
        complete=False,
    )
    key = assess.fingerprint(backend.name, ck, record["physics"], scripts(backend.sources))
    verify(
        key == assess.fingerprint(backend.forecast.name, ck, record["physics"], scripts(backend.forecast.sources)),
        "public forecast fingerprint",
    )
    record["candidate"] = key
    args.output.mkdir(parents=True, exist_ok=False)
    report = args.output / "run.json"
    write(report, record)
    shared_inverse.memory_watch(proc, args.output)
    predictor = backend(args.fit, ck)
    call, record["prepare"] = predictor.prepare(case, case.days)
    public = backend.forecast(args.fit, ck)
    q0 = np.ones(4, dtype=np.float64)
    direction = np.array([1.0, 0.0, 0.0, 0.0])
    h = 1e-5
    samples, projections, jacobians, public_projections = [], [], [], []
    for q in (q0, q0 + h * direction, q0 - h * direction):
        (projection, jacobian), timing = call(q)
        projection, jacobian = np.asarray(projection), np.asarray(jacobian)
        verify(projection.shape == (78,) and jacobian.shape == (78, 4), "three-year inverse projection")
        verify(np.isfinite(projection).all() and np.isfinite(jacobian).all(), "nonfinite inverse result")
        _, fields, forecast_timing = public(case, case.params * q)
        expected = np.asarray(inverse.observe(fields["obs"]))
        np.testing.assert_allclose(projection, expected, rtol=0, atol=1e-8)
        samples.append(
            dict(
                q=q.tolist(),
                inverse=timing,
                public=forecast_timing,
                projection_max_abs=float(np.max(abs(projection - expected))),
                jacobian_max_abs=float(np.max(abs(jacobian))),
                jacobian_finite=True,
            )
        )
        projections.append(projection)
        jacobians.append(jacobian)
        public_projections.append(expected)
        print(backend.name, q.tolist(), samples[-1]["projection_max_abs"], timing, flush=True)
        record["samples"] = samples
        write(report, record)
    finite_difference = (projections[1] - projections[2]) / (2 * h)
    difference = finite_difference - jacobians[0] @ direction
    verify(np.isfinite(finite_difference).all(), "nonfinite central difference")
    # The central difference spans a small interval and may cross physical
    # gates, so disclose the diagnostic without a derivative-equivalence gate.
    record["secant"] = dict(
        step=h,
        direction=direction.tolist(),
        max_abs=float(abs(difference).max()),
        rmse=float(np.sqrt(np.mean(difference**2))),
    )
    record["archive"] = package.save_npz(
        args.output / "projection.npz",
        dict(
            q=np.stack([q0, q0 + h * direction, q0 - h * direction]),
            projection=np.stack(projections),
            jacobian=np.stack(jacobians),
            public_projection=np.stack(public_projections),
            finite_difference=finite_difference,
        ),
    )
    verify(record["source"] == adapter_contract(args.output, backend), "source changed")
    record.update(
        complete=True,
        cpu_s=process_time() - c,
        wall_s=perf_counter() - t,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    write(report, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=smoke.__doc__)
    for name in ("root", "cache", "panel", "fit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--site", default="021.0-111.0")
    parser.add_argument("--step", type=int)
    parser.add_argument("--cpu", default=6, type=int)
    args = parser.parse_args()
    smoke(args, BACKENDS[args.backend])

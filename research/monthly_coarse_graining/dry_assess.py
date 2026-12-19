"""Strict research-only evaluation of the subdaily mineral water budget."""

import json
from functools import partial

import numpy as np

from . import compact_package as package
from . import dry_fit, flux_run, ledger_run, shared_assess
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify


def block(site, initial, params, days, p, norm, *, restrict):
    from . import dry_model as model

    return model.scan(site, initial, params, model.encode(p, norm, days), p, norm, restrict=restrict)


def simulate(values, cache, *, restrict, length=1095):
    import jax

    site, s, params, days, p, norm = values
    verify(length > 0 and len(days.end_clock) > 0, "forecast length")
    packets, times, builds = [], [], {}
    for start in range(0, len(days.end_clock), length):
        window = jax.tree.map(lambda x: x[start : start + length], days)
        args = (site, s, params, window, p, norm)
        sig = (restrict, flux_run.signature(args))
        if sig not in cache:
            cache[sig], builds[str(len(window.end_clock))] = compile_checked(partial(block, restrict=restrict), *args)
        (s, d), t = execute(cache[sig], *args)
        h, rows = jax.device_get((s, d))
        flux_run.finite(h, "intermediate state")
        flux_run.finite(rows, "daily fields")
        packets.append(rows)
        times.append(t)
    daily = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *packets)
    return (
        h,
        package.flatten(daily),
        dict(samples=[{k: sum(t[k] for t in times) for k in ("cpu_s", "wall_s")}], builds=builds, segments=len(times)),
    )


def audit(fields, initial, end, site, days, restrict):
    result = ledger_run.audit(fields, initial, end, site, days)
    n = len(fields["clock"])
    for key in ("dry_steps", "blocked_steps", "negative_steps"):
        v = fields[key]
        verify(v.shape == (n,) and v.dtype.kind in "iu" and np.all((v >= 0) & (v <= 48)), key)
    for key in ("min_step_mm", "max_step_mm", "step_balance"):
        verify(fields[key].shape == (n,) and np.isfinite(fields[key]).all(), key)
    z = fields["soil_mm"]
    lo, hi = fields["min_step_mm"], fields["max_step_mm"]
    verify(
        np.all((0.0 <= lo) & (lo <= z) & (z <= hi) & (hi <= result["mineral"]["capacity_mm"] + 1e-8))
        and np.all(fields["negative_steps"] == 0),
        "half-hour soil domain",
    )
    verify(np.all((fields["step_balance"] >= 0.0) & (fields["step_balance"] < 1e-8)), "half-hour soil balance")
    verify(restrict or not np.any(fields["blocked_steps"]), "control disabled")
    result["closure"]["soil_step_mm"] = float(fields["step_balance"].max())
    result["mineral"].update(
        min_step_mm=float(lo.min()),
        max_step_mm=float(hi.max()),
        dry_steps=int(fields["dry_steps"].sum()),
        blocked_steps=int(fields["blocked_steps"].sum()),
        restrict=restrict,
    )
    return result


class Dry:
    name = "dry_limit"
    sources = tuple(dict.fromkeys(shared_assess.SOURCES + ledger_run.SOURCES + dry_fit.SOURCES + ("dry_assess",)))
    initial = None

    def __init__(self, folder, ck):
        from . import dry_model, ledger_decoder

        raw = (folder / "run.json").read_bytes()
        verify(sha(raw) == ck["report"], "training changed")
        if self.initial is None:
            self.p, self.norm, key = dry_fit.load_fit(folder, ck["step"])
            self.restrict = json.loads(raw)["experiment"]["restrict"]
        else:
            p, self.norm, key = ledger_decoder.load_fit(folder, ck["step"])
            self.p = dry_model.extend(p)
            self.restrict = self.initial
        verify(key == ck, "weight receipt")
        self.cache = {}

    def __call__(self, case, params):
        import jax

        from . import dry_model

        initial = dry_model.begin(case.site, self.p, case.state)
        values = jax.block_until_ready(jax.device_put((case.site, initial, params, case.days, self.p, self.norm)))
        end, fields, times = simulate(values, self.cache, restrict=self.restrict)
        try:
            checks = audit(fields, jax.device_get(initial), end, case.site, case.days, self.restrict)
        except (ValueError, AssertionError) as exc:
            raise FloatingPointError(f"dry model audit: {exc}") from exc
        return end, fields, dict(**checks, **times)


class InitialOpen(Dry):
    name = "initial_open"
    initial = False


class InitialRestricted(Dry):
    name = "initial_restricted"
    initial = True


def run(backend=Dry):
    args = shared_assess.options()
    verify(args.group == "train", "dry experiments are training-only")
    shared_assess.run(args, backend)


if __name__ == "__main__":
    run()

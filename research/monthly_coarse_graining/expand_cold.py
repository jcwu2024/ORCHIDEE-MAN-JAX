"""D6: locate the first rejected interval of the dry USDA 3 sample. Never issue a teacher."""

import json
from datetime import date, timedelta
from functools import partial

import numpy as np

from . import compact_run as run
from . import expand_plan as plan
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_physical as physical
from . import teacher50_store as store
from .delivery_capture import sha, verify

SITE = "249.0-113.0"
ERROR = "new heat profile is outside warm branch"
FAILURE = "dd9613cfc6c0f5f3cf32644d2d4ed2bd9f0c22935d6790e7cbeb98eda53e7e3a"
SOURCES = (*physical.SOURCES, "expand_cold")


def first(temperatures, threshold):
    for i, v in enumerate(temperatures):
        verify(np.isfinite(v), "nonfinite state before heat rejection")
        if v <= threshold:
            return i
    raise ValueError("missing heat rejection")


def interval(n, profiles, entry, threshold):
    verify(profiles.shape == (48, 1, 32, 2) and 0 <= n < 365, "thermal trace or day")
    i = first(np.min(profiles, axis=(1, 2, 3)), threshold)
    prior = profiles[i - 1] if i else entry
    verify(np.min(prior) > threshold and (n or i), "previous profile or unobserved annual reset")
    profile = profiles[i, 0]
    return dict(
        date=(date(1962, 1, 1) + timedelta(days=n)).isoformat(),
        day_of_year=n + 1,
        interval=i + 1,
        clock=(365 + n) * 48 + i + 1,
        previous_min_K=float(np.min(prior)),
        threshold_K=float(threshold),
        minimum_K=float(profile.min()),
        affected=[
            dict(level=int(layer + 1), pft=(1, 14)[slot], K=float(profile[layer, slot]))
            for layer, slot in np.argwhere(profile <= threshold)
        ],
    )


def rejected(fn, *args):
    import jax
    from jax.experimental.checkify import JaxRuntimeError

    exe, _ = run.compile_checked(fn, *args)
    error, result = jax.block_until_ready(exe(*args))
    try:
        error.throw()
    except JaxRuntimeError as e:
        verify(ERROR in str(e), "replay rejection changed")
        return result
    raise ValueError("matched failure was required")


def diagnose(args, report):
    import jax

    from jax_orchidee.sechiba import thermosoil as th

    from . import compact_model as model

    verify(common.CAMPAIGN == plan.NAME and args.site == SITE, "only the rejected D6 station")
    parent = args.output.parent
    prior = parent / "physical-01"
    raw = (prior / "failure.json").read_bytes()
    bad = json.loads(raw)
    verify(
        sha(raw) == FAILURE
        and not (prior / "complete.json").exists()
        and ERROR in bad["reason"]
        and bad["active"] == 1962
        and list(bad["years"]) == ["1961"]
        and bad["source"] == common.scripts(physical.SOURCES)
        and all(bad[k] == report[k] for k in ("plan", "campaign", "runtime", "physics", "site", "njsc")),
        "unchanged prior failed attempt",
    )
    weather, pin = common.verified(parent / "input-01", SITE, "input", bad["inputs"])
    start, days, _, _ = inputs.load(parent / "input-01", SITE, last=1965, digest=pin)
    verify(weather["paper"] == bad["paper"] == common.paper(args.root, SITE)[0], "retained paper deck")
    state = store.pkg.rebuild(store.pkg.read_npz(prior / "1961.npz", bad["files"]["1961"]))["column"]
    verify(int(state.clock) == 17520 and bad["years"]["1961"]["last_clock"] == 17520, "1961 end clock")
    physical.check_texture(start["site"], 3)
    site, entry, params, year = jax.device_put(
        (start["site"], state, start["params"], jax.tree.map(lambda x: x[365:730], days))
    )
    threshold = th.ZERO_CELSIUS + th.FR_DT / 2
    _, diag = rejected(model.integrate, site, entry, params, year)
    n = first(np.asarray(diag.ledger.heat_min), threshold)
    prior_day = entry
    control = {}
    if n:
        prefix = jax.tree.map(lambda x: x[:n], year)
        inputs_prefix = site, entry, params, prefix
        exe, _ = run.compile_checked(model.integrate, *inputs_prefix)
        (prior_day, days_ok), _ = run.execute(exe, *inputs_prefix)
        a = store.pkg.flatten(jax.device_get(days_ok))
        store.equal(a, store.pkg.flatten(jax.device_get(jax.tree.map(lambda x: x[:n], diag))))
        check = run.audit(a, state, jax.device_get(prior_day), 0, 1962)
        control = dict(
            checked_days=n,
            fields=len(a),
            last_clock=check["last_clock"],
            min_K=check["min_soil_K"],
            closure=check["closure"],
        )
    day = jax.tree.map(lambda x: x[n], year)
    _, (_, trace) = rejected(partial(model.advance, trace=True), site, prior_day, params, day)
    event = interval(n, np.asarray(trace[4].next_state.ptn), np.asarray(prior_day.fast.thermal.ptn), threshold)
    i = event["interval"] - 1
    event.update(air_K=float(day.air.temp_air[i]), surface_K=float(trace[2].temp_sol[i]))
    # Preserve the exact rejection, separately from any successful simulation.
    evidence = args.output / "rejected"
    evidence.mkdir()
    files = {}
    for name in ("failure.json", "inputs.json", "1961.npz", "day1.npz", "step1.npz"):
        data = (prior / name).read_bytes()
        if name.endswith(".npz"):
            verify(sha(data) == bad["files"][name[:-4]], "prior snapshot digest")
        (evidence / name).write_bytes(data)
        files[name] = sha((evidence / name).read_bytes())
        verify(files[name] == sha(data), "diagnostic evidence copy")
    report.update(
        inputs=pin,
        paper=bad["paper"],
        event=event,
        prefix=control,
        diagnostic_only=True,
        training_usable=False,
        files=files,
        failure=FAILURE,
    )
    print(SITE, event, control, flush=True)


if __name__ == "__main__":
    common.job(common.parser(__doc__).parse_args(), "cold", SOURCES, diagnose)

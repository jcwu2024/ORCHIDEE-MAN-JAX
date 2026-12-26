"""Replay the registered endpoint once on 323, using D7's unmodified signed-mode LAI recorder."""

import numpy as np

from . import compact_run
from . import joint_canopy as canopy
from . import joint_common as jc
from . import joint_plan as plan
from . import net5_common as study
from . import net5_eval as ev
from . import teacher50_store as store
from .delivery_capture import sha, verify

SOURCES = tuple(dict.fromkeys((*ev.SOURCES, *canopy.SOURCES, "net5_canopy")))


def run(args, report):
    import jax

    site = plan.HARD
    folder = args.root / study.OUT / f"forecast-{args.forecast_attempt:02}"
    forecast, pin = study.receipt(folder, "forecast", ev.SOURCES, args.forecast_pin)
    item = forecast["sites"][site]
    verify(not item["training"] and item["d4"] is None and site not in study.TRAIN, "internal only")
    info = forecast["model"]
    old = args.root / jc.OUT / "canopy-02"
    ref, previous = jc.receipt(old, "canopy", study.register()["canopy"][old.name])
    verify(
        ref["site"] == site
        and ref["use"] == item["use"]
        and ref["models"]["C"]["release"] == forecast["control"]["prior"]
        and ref["source"] == study.common.scripts(canopy.SOURCES),
        "D7 canopy pairing",
    )
    report.update(site=site, use=item["use"], forecast=pin, prior=previous, model=info, mode="signed")
    token = item["modes"]["signed"]["digest"]
    if not token:
        report.update(skipped=item["modes"]["signed"]["call"])
        return
    ev.old.capacity(args.root, 2 * 2**30)
    runner, link, _ = ev.endpoint(args.root, info["attempt"], info["release"])
    verify(link == info, "terminal G")
    source, _ = jc.use(args.root, site, pin=item["use"])
    ex = jc.example(args.root, site, source)
    levels = np.asarray(ex.case.site.exchange.parameters["lai_light"].laitab)[:-1]
    np.testing.assert_array_equal(levels, ref["levels"])
    daily = store.pkg.read_npz(folder / site / "signed.npz", token)
    values = jax.device_put((ex.case, *runner._weights))
    exe, report["build"] = compact_run.compile_checked(canopy.trajectory, *values)
    (lai, obs, clock), report["compute"] = compact_run.execute(exe, *values)
    verify(int(clock) == 876000, "final source clock")
    delta = abs(np.asarray(obs) - daily["obs"])
    np.testing.assert_allclose(obs, daily["obs"], atol=1e-8, rtol=0)
    rows = list(canopy.years("G", np.asarray(lai), levels, daily["annual"]))
    data = canopy.joint_results.tsv(rows)
    with (args.output / "NET5_CANOPY.tsv").open("xb") as stream:
        stream.write(data)
    report.update(
        levels=levels.tolist(),
        max_abs=delta.max(0).tolist(),
        different=int((delta != 0).sum()),
        series=store.saved(args.output / "dawn.npz", {"G": np.asarray(lai)}),
        annual=sha(data),
    )
    print(site, rows[3], report["max_abs"], flush=True)


def audit(root, forecast):
    """Recompute the annual LAI table from the recovered daily trace and original predictions."""
    folder = root / study.OUT / "canopy-01"
    r, token = study.receipt(folder, "canopy", SOURCES)
    path = root / study.OUT / "forecast-01"
    previous, _ = study.receipt(path, "forecast", ev.SOURCES, forecast)
    mode = previous["sites"][plan.HARD]["modes"]["signed"]
    verify(
        r["site"] == plan.HARD
        and r["mode"] == "signed"
        and r["forecast"] == forecast
        and r["prior"] == study.register()["canopy"]["canopy-02"]
        and r["model"] == previous["model"],
        "323 correspondence",
    )
    if mode["digest"] is None:
        verify(r["skipped"] == mode["call"], "failed 323 call")
    else:
        lai = store.pkg.read_npz(folder / "dawn.npz", r["series"])["G"]
        daily = store.pkg.read_npz(path / plan.HARD / "signed.npz", mode["digest"])
        rows = list(canopy.years("G", lai, r["levels"], daily["annual"]))
        raw = canopy.joint_results.tsv(rows)
        verify(
            max(r["max_abs"]) <= 1e-8 and raw == (folder / "NET5_CANOPY.tsv").read_bytes() and sha(raw) == r["annual"],
            "323 day-to-year aggregation",
        )
    return token


if __name__ == "__main__":
    cli = jc.parser(__doc__)
    cli.add_argument("--forecast-attempt", type=int, choices=range(1, 10), default=1)
    cli.add_argument("--forecast-pin", required=True)
    study.job(cli.parse_args(), "canopy", SOURCES, run)

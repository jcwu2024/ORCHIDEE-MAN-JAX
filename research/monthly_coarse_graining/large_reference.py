"""Read D3 physical evaluation targets outside the training interface. Never correct a live simulation."""

import json

import numpy as np

from . import bridge_origin_eval as origin_eval
from . import bridge_origin_teacher as origin
from . import compact_package as pkg
from . import compact_run, daily_labels
from . import teacher50_accept as pilot
from . import teacher50_store as store
from . import teacher_bulk as bulk
from . import teacher_bulk_accept as accept
from . import teacher_bulk_inputs as inputs
from . import teacher_bulk_run as production
from .bridge_origin_data import Case
from .delivery_capture import verify

SITES = origin.native.SITES
DAYS = 50 * 365
PROBE_DAYS = 6 * 365
ARMS = ("base", *origin.PROBES)
SOURCES = tuple(dict.fromkeys((*origin_eval.SOURCES, *accept.SOURCES, "large_reference")))


def physical(root, site, spec):
    """Require the selected release's external input pin and successful original parameter arm."""
    bulk.scope(site)
    digest = spec["groups"]["base"]
    verify(len(digest) == len(spec["inputs"]) == 64, "input and acceptance pins")
    start, days, _, receipt = inputs.load(inputs.inputs(root, site), site, digest=spec["inputs"])
    verify(receipt == spec["inputs"] and len(days.end_clock) == DAYS, "cold physical forcing")
    if site in store.SITES:
        verify(digest == bulk.pilot()["sites"][site]["accept"], "unmatched pilot")
        archive = root / bulk.D2 / site
        r, _ = store.receipt(archive / "accept01", "accept", site, pilot.SOURCES, digest)
        args = (archive / "labels01", site)
        read = pilot.read_arm
    else:
        folder = inputs.successful(root, site, "accept")
        r, _ = bulk.receipt(folder, "accept", site, accept.SOURCES, digest)
        verify(r["group"] == "base", "original parameter group")
        args = (production.archive(root, site, "base"), site, "base")
        read = accept.read_arm
    verify(r["inputs"] == receipt and tuple(r["arms"]) == bulk.BASE, "original arm linkage")
    arm = r["arms"]["base"]
    z, link, _, _ = read(*args, "base", start, receipt, arm["blocks"], 2010, accepted_link=arm["link"])
    np.testing.assert_array_equal(link["scales"], np.ones(4))
    np.testing.assert_array_equal(link["params"], start["params"])
    np.testing.assert_array_equal(z["clock"], days.end_clock)
    verify(z["obs"].shape == (DAYS, 6) and len(z) == 54, "50-year baseline")
    return Case(**start, days=days), z


def check_origin(case, start, days):
    """D1 and D3 input equality includes all initial fields and the six-year weather clock."""
    fields = pkg.flatten(dict(site=case.site, column=case.column, params=case.params, seed=case.seed))
    store.equal(fields, pkg.flatten(start))
    a = pkg.flatten(compact_run.interval(case.days, 0, 0, PROBE_DAYS))
    store.equal(a, pkg.flatten(compact_run.interval(days, 0, 0, PROBE_DAYS)))
    return dict(initial_fields=len(fields), weather_fields=len(a), weather_days=PROBE_DAYS)


def probes(root, site, case, z):
    """Earlier two mixed directions are available only at three named fitting sites."""
    verify(site in SITES, "outside D1 response set")
    manifest = json.loads(origin.verified(bulk.HERE / "BRIDGE_ORIGIN_MANIFEST.json", pilot.D1))
    pin = manifest["teachers"][site]["response"]
    folder = root / origin.OUT / site[:3] / "response01"
    report, _ = store.sealed(folder, pin)
    verify(
        report["site"] == site
        and report["physics"] == store.native.PHYSICS
        and tuple(report["parameter_axes"]) == compact_run.PARAMS
        and report["inputs"] == origin.locked(site)["inputs"]
        and report["last_clock"] == PROBE_DAYS * 48,
        "response physical model or clock",
    )
    np.testing.assert_array_equal(report["params"], case.params)
    np.testing.assert_array_equal(report["arjv"], case.site.arjv)
    start, days, proof = origin.origin(root, site)
    audit = check_origin(case, start, days)
    del start, days
    previous = origin.physical(root, site)
    comparison = pilot.compare(z, {k: v[:PROBE_DAYS] for k, v in previous.items()}, PROBE_DAYS)
    targets, digest = origin_eval.probe_data(root, site, previous)
    verify(digest == pin and tuple(targets) == ARMS and proof == report["inputs"], "mixed labels")
    verify(
        all(v.shape == (PROBE_DAYS, 6) and np.isfinite(v).all() for v in targets.values()), "mixed observation shapes"
    )
    audit.update(receipt=pin, inputs=proof, nominal=origin.locked(site)["physical50"], comparison=comparison)
    return targets, audit


def intervention(case, arm):
    verify(arm in ARMS, "unregistered response arm")
    days = compact_run.interval(case.days, 0, 0, PROBE_DAYS)
    return case._replace(days=days, params=case.params * np.asarray(daily_labels.ARMS[arm]))

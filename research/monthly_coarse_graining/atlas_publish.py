"""Seal original-parameter D9 stations after instrument controls, replay and dataset readback."""

import numpy as np

from . import atlas_data as data
from . import atlas_plan as plan
from . import atlas_weather, expand_ledger
from . import multisoil_cache as cache
from . import multisoil_common as common
from . import multisoil_control as control
from . import multisoil_input as inputs
from . import multisoil_labels as labels
from . import multisoil_physical as physical
from .delivery_capture import verify

SOURCES = tuple(dict.fromkeys((*data.SOURCES, *atlas_weather.SOURCES, "atlas_publish")))


def input_version(w):
    if w["path"] == "D9-annual-vector":
        verify(
            w["source"] == common.scripts(atlas_weather.SOURCES) and w["checked_days"] == list(atlas_weather.DAYS),
            "DIM2 batch",
        )
    else:
        verify(w["path"] == "fresh" and w["source"] == common.scripts(inputs.SOURCES), "standard DIM2")


def publish(a, r):
    data.active(a.root)
    site = a.site
    home = a.output.parent
    verify(site in plan.TRAIN and site not in data.candidates(a.root), "new training station")
    record, token = common.verified(home / "cache-01", site, "cache")
    verify(record["source"] == common.scripts(cache.SOURCES) and set(record["arms"]) == {"base"}, "original only")
    ctrl, cp = common.verified(home / "control-01", site, "control", record["control"])
    w, pin = common.verified(home / "input-01", site, "input", record["inputs"])
    lab = home / "labels-01"
    t, lp = common.verified(lab, site, "labels", record["labels"])
    phys, pp = common.verified(home / "physical-01", site, "physical", ctrl["physical"])
    input_version(w)
    verify(
        t["inputs"] == ctrl["inputs"] == record["inputs"] == phys["inputs"] == pin
        and t["source"] == record["label_sources"] == common.scripts(labels.SOURCES)
        and ctrl["source"] == common.scripts(control.SOURCES)
        and phys["source"] == common.scripts(physical.SOURCES)
        and ctrl["labels"] == lp
        and ctrl["passed"]
        and ctrl["trace"]["bits_different"] == 0
        and w["materials"] == record["materials"] == t["materials"]
        and w["paper"] == t["paper"] == record["paper"] == phys["paper"]
        and all(v["runtime"] == r["runtime"] for v in (t, w, record, ctrl, phys)),
        "controlled nominal chain",
    )
    origin = data.original(a.root, site, w, r["runtime"], inputs.checked_files(a.root)[0])
    start, days, _, _ = inputs.load(home / "input-01", site, digest=pin)
    audit = expand_ledger.check_arm(lab, t, start, days, "base")
    verify(record["arms"]["base"]["checks"]["2010"]["joint"]["fields"] == 158, "raw to cache control")
    del start, days
    ex, _ = cache.read_data(home / "cache-01", site, record, "base", last=2010)
    np.testing.assert_array_equal(ex.obs[364::365, 2:4], np.asarray(audit["annual"])[:, :2])
    r.update(
        phase="index",
        protocol=plan.PROTOCOL,
        split=plan.SPLIT_SHA,
        role="train",
        provider=plan.NAME,
        cache_dir="cache-01",
        origin=origin,
        pins=dict(inputs=pin, labels=lp, physical=pp, control=cp, cache=token),
        strict=None,
        category="new_exploratory",
        signed=audit["signed"],
        closure=audit["closure"],
        batch=data.batch(ex),
        control=ctrl["trace"]["bits_different"],
    )
    data.finalize(a.root, r, ex)
    print(site, r["batch"], r["signed"]["counts"], flush=True)


if __name__ == "__main__":
    a = common.parser(__doc__).parse_args()
    common.job(a, "index", SOURCES, publish)

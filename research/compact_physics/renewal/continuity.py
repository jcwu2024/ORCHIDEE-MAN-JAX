"""Separate same-platform regression, native accuracy and the old platform rejection."""

import argparse
import io
import json
import re
import tarfile

import numpy as np

from research.monthly_coarse_graining import bridge_cold_audit as audit
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining.delivery_capture import sha, verify

from ..winter import paired
from ..winter import records as winter
from . import cohort, confirm, confirm_read, judge, qualification, records

GRACE = "bc626a859b93f0627665be9c9e37fbeaadc0c29927b291d3c6834d5cce4a10f0"
OLDER = "286e7e39600f8276e5392dd46325dbe44fda7b3b"
WINTER = "e6a3cd2c3a18158cfd6b92e546327f14839e2a58"


def original_141(source, z, x):
    data = (paired.ROOT / "20261228-compact-grace/rebind-01/readback.tar").read_bytes()
    verify(sha(data) == GRACE, "old Linux packet")
    prefix = "outputs/research/compact-supply-9b78e2782f6e/sites/141.0-075.0/attempt-52fb5b1bc53c4558b7f248219c0f8060/"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as arc:

        def read(name):
            file = arc.getmember(prefix + name)
            verify(file.isfile() and file.size <= len(data), "unbounded member")
            return arc.extractfile(file).read()

        raw = read("run.json")
        verify(json.loads(read("complete.json"))["report"] == sha(raw), "old receipt")
        m = json.loads(raw)
        verify(
            m["identity"]["code"] == OLDER
            and m["site"] == source["site"] == cohort.WARM
            and m["arm"] == "base"
            and not m["training_ready"]
            and not m["reader"]["registered"]
            and not m["pair"]["release"]
            and m["diagnostic"]
            and m["control"]["bits_different"] == 0,
            "old trial",
        )
        verify(not m["windows"]["passed"] and m["windows"]["targets"]["beyond"] == 2, "original cross-platform result")
        verify(
            m["params"] == source["parameters"]
            and m["arjv"] == source["arjv"]
            and m["flags"] == source["flags"]
            and m["identity"]["input"]["usda"] == source["njsc"]
            and m["met"]["weather"] == [r["original_sha"] for r in source["weather"][:2]],
            "unmatched case",
        )
        for k, value in m["material"].items():
            verify(value == source["materials"][k + "_mineral" if k in ("mcf", "mcs", "mcw") else k], "material " + k)

        def load(name):
            with np.load(io.BytesIO(read("result/" + name + ".npz")), allow_pickle=False) as arrays:
                return dict(arrays)

        old = load("labels/labels-1962")
        flux = winter.join([load("supply/flux-" + str(year)) for year in (1961, 1962)])
    verify(
        len(old) == 54
        and set(flux) == {"area", "rootsink", "transpot"}
        and m["first_clock"] == 1
        and m["last_clock"] == 35040,
        "two-year packet",
    )
    np.testing.assert_array_equal(old["clock"], 48 * np.arange(1, 731))

    def targets(obj):
        return {k: obj[k] for k in cache.TARGETS}

    side = {k: x[k] for k in flux}
    original = m["windows"]
    return dict(
        code=OLDER,
        tar=GRACE,
        receipt=sha(raw),
        host=m["host"],
        training_ready=False,
        prior_cross_platform=dict(
            accepted=original["passed"],
            supervision=original["targets"]["beyond"],
            fields={k: v["beyond"] for k, v in original["all_labels"]["metrics"].items() if v["beyond"]},
        ),
        mother=audit.fields_match(old, z),
        control=control.delta(old, z),
        supervision=audit.fields_match(targets(old), targets(z)),
        flux=audit.fields_match(flux, side),
    )


def direct(a, b, original):
    """No nearest-neighbor time matching, including the annual transition."""
    np.testing.assert_array_equal(a["clock"], np.arange(17377, 18913))
    k = a["clock"] - 1
    np.testing.assert_array_equal(b["clock"][k], a["clock"])
    np.testing.assert_array_equal(original["clock"][k], a["clock"])
    names = sorted(a.keys() & b.keys())
    delta = control.delta({key: a[key] for key in names}, {key: b[key][k] for key in names})
    verify(delta["fields"] == 69 and "soilflx" in names, "missing common field")
    pair = {}
    for i in (18791, 18792):
        value = float(original["soilflx"][i - 1])
        tol = 1e-8 + 1e-10 * abs(value)
        d0 = float(a["soilflx"][i - a["clock"][0]]) - value
        d1 = float(b["soilflx"][i - 1]) - value
        pair[str(i)] = dict(
            native=value,
            limit=tol,
            prior_minus_native=d0,
            trial_minus_native=d1,
            previous=abs(d0) > tol,
            current=abs(d1) > tol,
        )
    return dict(common=names, delta=delta, events=pair, step_start=int(k[0] + 1), step_end=int(k[-1] + 1))


def check(output=None):
    archive = winter.Records(paired.ROOT)
    prior = qualification.sources(archive)
    new = dict(judge.receipts("probes-01", confirm_read.PROBES))
    report = {}
    for site in (cohort.WARM, cohort.NATURAL):
        folder, m, pin, _ = new[site]
        verify(
            m["code"] == confirm.OLD
            and m["status"] == "complete"
            and m["input"]["role"] == "train"
            and m["job"] == "17784817"
            and m["witness"]["unchanged"],
            "probes",
        )
        base = prior[qualification.BASE[site]]
        verify(base.meta["code"] == WINTER and base.meta["ctrl_exact"], "winter")
        qualification.identity(m["input"], base.meta["input"])
        _, trace, _, source = qualification.paired_source(site, prior)
        old = base.read("daily")["days"]
        mother, side, history = [records.load(folder, m, name) for name in ("mother", "side", "history")]
        actual = qualification.half(mother, side)
        verify(len(old) == 421, "duration")
        z = report[site] = direct(base.read("window"), actual, trace)
        z.update(
            trial=pin, old=WINTER, native=source, days=control.delta(dict(days=old), dict(days=history["days"][:421]))
        )
        if site == cohort.WARM:
            z["grace"] = original_141(m["input"], mother, side)
        print(site, z["days"]["bits_different"], z["delta"]["bits_different"], z["events"])
    result = dict(source=archive.pins, results=report, release=False)
    if output:
        verify(re.fullmatch("control-[0-9]{2}", output), "folder")
        out = judge.ROOT / output
        out.mkdir()
        print("control", records.write(out / "report.json", records.encode(result)))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write")
    check(cli.parse_args().write)

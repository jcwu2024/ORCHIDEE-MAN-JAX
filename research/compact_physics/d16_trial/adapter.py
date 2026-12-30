"""Isolated df0319fd provider for the fixed two-window D16 B read-only test.

Keep D16's original Reader and frozen index intact. Only Reader.sample's
numerical checks are shared. This format has its own pinned source chain.
"""

import hashlib
import io
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path

import jax
import numpy as np
from research.monthly_coarse_graining.d16 import exchange, model, objective, restart, windows

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import forge_bench, forge_pool, forge_steps
from research.monthly_coarse_graining.delivery_capture import sha, verify

D16 = "fa2231ed1c584db0edca6d62fd53370de46f311b"
PHYSICAL = "df0319fd1d2b5c2aee024cb2524e61e17925d4d5"
COLLECTOR = "91d5806ecc15b7e206aa85057defcc6a39e9a23b"
LEGACY = "621ae07d33dc388c25cdac98477627979c2716045ccba8e04b3525339f92edc3"
INITIAL = "7770436d734fe3bfef56c04d011e1f55ff1b679a22cd37e05a2245d79493df38"
SOURCE = {
    ("005.0-069.0", 1961): (
        "23ec7f1fe6fab8b0e392d3f5fa74931b1c27de028c144bb0f8618d32c1b1ee8f",
        "27a6e577c3f3a2dd16e88072eb068ea99037207885aa9ce00f89288519cea2d6",
    ),
    ("305.0-097.0", 1966): (
        "aa076ee4db7f1716de406c324d5b8a31620ef4c86a3ce9fd1709bf0dcde32176",
        "e8ca417f065f02229f3a7d20e5421b9494d4950ff624a1f0bb49a86f6f4696b8",
    ),
}
NAMES = {"start", "origin", "optics", "weather", "labels", "annual", "cut"}


def unpack(content):
    with np.load(io.BytesIO(content), allow_pickle=False) as f:
        verify(len(set(f.files)) == len(f.files), "duplicate array")
        return dict(f)


def pack(fields):
    buf = io.BytesIO()
    np.savez(buf, **fields)
    return buf.getvalue()


def fingerprint(fields):
    h = hashlib.sha256()
    for name, v in sorted(fields.items()):
        verify(v.dtype.kind in "biuf" and np.isfinite(v).all(), name)
        h.update(repr((name, v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def checked(base, site, first):
    verify((site, first) in SOURCE, "training probe only")
    receipt, pin = SOURCE[site, first]
    folder = base / (site + "-01")
    verify(folder.resolve(strict=True) == folder, "archive path")

    def take(name):
        p = folder / name
        verify(p.resolve(strict=True) == p, "alias")
        return p.read_bytes()

    raw = take("run.json")
    verify(sha(raw) == receipt == take("receipt").decode().strip(), "collector receipt")
    m = json.loads(raw)
    verify(
        m["key"] == site
        and m["role"] == "train"
        and m["first"] == first
        and m["last"] == first + 4
        and (m["before"], m["after"]) == ((first - 1961) * 17520, (first - 1956) * 17520)
        and m["physical"] == PHYSICAL
        and m["code"] == COLLECTOR
        and m["panel"] == pin
        and m["scope"] == "two-window-test"
        and m["status"] == "probe"
        and not any(m[k] for k in ("release", "teacher", "gradient", "assimilation"))
        and set(m["files"]) == NAMES,
        "window identity",
    )
    verify(
        [r["year"] for r in m["witness"]] == [r["year"] for r in m["plain"]] == list(range(first, first + 5)), "years"
    )
    for i, r in enumerate(m["witness"]):
        fields = ["ordinary", "january", "december", "history"] + (
            ["restored"] if i == 0 else ["continued"] if i == 1 else []
        )
        verify(all(r[t]["passed"] and r[t]["bits_different"] == 0 for t in fields), "not an unchanged sample")
    blobs = {}
    for name, meta in m["files"].items():
        content = take(name + ".npz")
        verify(len(content) == meta["bytes"] and sha(content) == meta["sha"], name)
        arrays = unpack(content)
        verify(len(arrays) == meta["fields"] and fingerprint(arrays) == meta["arrays"], "values " + name)
        blobs[name] = content
    return blobs, m


def project(fields):
    view = {k: v for k, v in fields.items() if k.startswith("column.")}
    verify(len(fields) == 70 and len(view) == 45, "column projection")
    return view


class TwoWindow:
    # Reuse all weather, clock, domain, daily labels, last-state and water tests.
    sample = windows.Reader.sample

    def __init__(self, base, original):
        self.base = base
        self.original = original
        self.catalog = original.catalog
        self.sources = {}

    def records(self, site, first):
        raw, m = checked(self.base, site, first)
        # The pinned D10 catalog remains the authority for enrollment, soil
        # class and the *old* reference. Never return its states as new data.
        _, old_years, old_header, _ = self.original.resolve(site, first)
        x = m["input"]
        verify(
            x["role"] == "train"
            and x["site"] == site
            and x["njsc"] == self.catalog["rows"][site]["soil"]
            and x["parameters"] == old_header["link"]["params"]
            and x["effective"] == x["executed"],
            "reference parameters",
        )
        for y, legacy in zip(m["years"], old_years, strict=True):
            verify(
                all(y[k] == legacy[k] for k in ("year", "days", "first", "last", "forcing_sha256", "co2")),
                "raw weather",
            )
        s = unpack(raw["start"])
        e = unpack(raw["annual"])
        o = unpack(raw["origin"])
        np.testing.assert_array_equal(o["params"], x["parameters"])
        np.testing.assert_array_equal(o["site.arjv"], x["arjv"])
        unpack_cut = unpack(raw["cut"])
        for k, v in e.items():
            verify(
                v.shape == (5, *s[k].shape) and v.dtype == s[k].dtype and np.array_equal(v[0], unpack_cut[k]),
                "restart " + k,
            )
        np.testing.assert_array_equal(e["column.clock"], m["before"] + 17520 * np.arange(1, 6))
        verify(int(s["column.clock"]) == m["before"], "start clock")
        parts = {k: raw[k] for k in ("origin", "weather", "labels")}
        if first == 1961:
            for k, value in project(s).items():
                np.testing.assert_array_equal(value, o[k])
        else:
            parts["restart"] = pack(project(s))
        parts["last"] = pack(project({k: np.asarray(v[-1]) for k, v in e.items()}))
        header = {
            k: m[k]
            for k in ("first", "last", "before", "after", "physical", "code", "panel", "panel_journal", "start_from")
        }
        header["trial_receipt"] = SOURCE[site, first][0]
        header["link"] = dict(params=x["parameters"], site=site, provider="compact_unified_df0319fd", njsc=x["njsc"])
        self.sources[site] = header
        return parts, m["years"], header, "compact_unified_probe_only"


def difference(x, y):
    a, b = np.asarray(x), np.asarray(y)
    verify(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(), "schema")
    d = np.abs(b.astype(float) - a.astype(float))
    return dict(
        n=int(d.size),
        changed=int((d > 0).sum()),
        maximum=float(d.max()),
        above=int((d > 1e-8).sum()),
        discrete=int((a != b).sum()) if a.dtype.kind != "f" else 0,
        at=list(map(int, np.unravel_index(np.argmax(d), d.shape))),
    )


def compare(left, right):
    verify(set(left) == set(right), "layout")
    return {k: difference(left[k], right[k]) for k in left}


def compare_examples(a, b):
    left, right = (pkg.flatten(x) for x in (a, b))
    ack = compare(left, right)
    verify(len(pkg.flatten(a.initial)) == 21 and len(b.target) == 14, "projected states and targets")
    detail = {}
    for i, k in enumerate(("GPP", "NPP", "AGB", "BGB", "maint", "growth_resp")):
        detail[k] = difference(a.target.obs[:, i], b.target.obs[:, i])
    for i, k in enumerate(("wet", "bare", "transpir")):
        detail[k] = difference(a.target.flux[:, :, i], b.target.flux[:, :, i])
    for i, k in enumerate(("runoff", "drainage")):
        detail[k] = difference(a.target.routes[:, i], b.target.routes[:, i])
    masks = {}
    for key, condition in (
        ("supply", lambda x: x.supply > 1e-8),
        ("wetness", lambda x: x.wetness > 0),
        ("roots", lambda x: x.roots != 0),
        ("zero_gpp", lambda x: x.obs[:, 0] == 0),
        ("sign_gpp", lambda x: x.obs[:, 0] > 0),
        ("wet_store", lambda x: x.store < -1e-8),
    ):
        masks[key] = int(np.count_nonzero(condition(a.target) != condition(b.target)))
    return dict(arrays=ack, parts=detail, masks=masks)


def read(base, sample):
    verify(forge_pool.digest(sample) == LEGACY and windows.SAMPLE == tuple(SOURCE), "pinned D16 attestation")
    denial = {}
    try:
        windows.Reader(base / "005.0-069.0-01")
    except FileNotFoundError as err:
        verify(Path(err.filename).name == "complete.json", "unrelated error")
        denial["standalone"] = [type(err).__name__, Path(err.filename).relative_to(base).as_posix()]
    verify("standalone" in denial, "unregistered data should not be an Atlas catalog")
    with zipfile.ZipFile(sample) as source:
        old = windows.Reader(source)
        # Probe the original provider gate with the actual, distinct identity.
        try:
            old._origin(dict(provider="compact_unified_df0319fd", site=windows.SAMPLE[0][0], pins={}))
        except ValueError as err:
            verify(str(err) == "unknown teacher", "unexpected provider response")
            denial["provider"] = str(err)
        verify("provider" in denial, "provider unexpectedly registered")
        seed, groups = windows.shuffle(windows.SAMPLE, 0, 2)
        verify(len(groups) == 1 and tuple(groups[0]) == tuple(SOURCE), "two authorized windows only")
        trial = TwoWindow(base, old)
        pairs = []
        fields = {}
        for site, first in groups[0]:
            a, old_meta = old.sample(site, first)
            b, new_meta = trial.sample(site, first)
            a, b = (x._replace(initial=model.begin(x.initial)) for x in (a, b))
            fields[site] = dict(
                before=old_meta["header"]["before"],
                after=old_meta["header"]["after"],
                old_signed_water=old_meta["signed_water_residual_mm"],
                new_signed_water=new_meta["signed_water_residual_mm"],
                **compare_examples(a, b),
            )
            pairs.append((a, b))
        verify(set(source.namelist()) == old.pins.keys() and len(source.namelist()) == len(old.pins), "unused member")
        both = tuple(forge_steps.stack(*v) for v in zip(*pairs, strict=True))
        verify(
            all(x.target.obs.shape == (2, 1825, 6) and x.target.supply.shape == (2, 1825, 48) for x in both), "batch"
        )
        norm = forge_pool.norm(old.catalog)
        report = dict(
            d16=D16,
            producer=PHYSICAL,
            collector=COLLECTOR,
            old=LEGACY,
            order=groups[0],
            seed=seed,
            pins=old.pins,
            receipts=trial.sources,
            comparison=fields,
            rejection=denial,
            batch=[fingerprint(pkg.flatten(x)) for x in both],
            norm=fingerprint(pkg.flatten(norm)),
            release=False,
            train=False,
            gradient=False,
        )
        return report, both, norm


def encode(doc):
    return (json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def forward(both, norm):
    verify(jax.config.x64_enabled and jax.default_backend() == "cpu" and not jax.config.jax_disable_jit, "CPU x64")
    params = exchange.initialize()
    identity = restart.fingerprint(forge_bench.snapshot(params))
    verify(identity == INITIAL, "different initial draw")
    weights = np.array(objective.WEIGHT, dtype=np.float64)
    run = jax.jit(objective.objective)
    result = dict(weights=identity, names=objective.NAMES, coefficients=weights.tolist())
    for name, batch in zip(("atlas", "unified"), both, strict=True):
        args = jax.device_put((params, norm, batch, weights))
        tick = time.perf_counter()
        value, (error, terms, aux) = jax.block_until_ready(run(*args))
        error.throw()
        end, stocks, targets, budget, events = jax.device_get(aux)
        np.testing.assert_array_equal(end.clock, batch.days.end_clock[:, -1])
        np.testing.assert_array_equal(targets, batch.target.obs[:, 364::365, 2:4])
        verify(np.isfinite(terms).all() and np.isfinite(value) and np.isfinite(stocks).all(), "objective")
        result[name] = dict(
            loss=float(value),
            terms=np.asarray(terms).tolist(),
            prediction=stocks.tolist(),
            target=targets.tolist(),
            budget=budget.tolist(),
            events=events.tolist(),
            clock=end.clock.tolist(),
            seconds=time.perf_counter() - tick,
        )
    verify(restart.fingerprint(forge_bench.snapshot(params)) == identity, "changed weights")
    return result


def main():
    base, sample, dest = map(Path, sys.argv[1:4])
    verify(base.resolve(strict=True) == base and dest.resolve() == dest and not dest.exists(), "new destination")
    run = sys.argv[4] == "loss"
    if run:
        import resource

        verify(
            platform.node().split(".")[0] in {"ibtest01", "ibtest02", "ibtest03", "ibtest04"}
            and not os.getenv("SLURM_JOB_ID")
            and len(os.sched_getaffinity(0)) == 1
            and dest.parent == base
            and str(base) == "/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/compact-d16b-a9ecbc05",
            "free test only",
        )
    else:
        verify(sys.argv[4] == "inspect", "read mode")
    begin = time.perf_counter()
    cpu = time.process_time()
    doc, both, norm = read(base, sample)
    print("batch", doc["batch"], "norm", doc["norm"], flush=True)
    if run:
        doc = dict(
            verification=sha(encode(doc)),
            readback=doc,
            objective=forward(both, norm),
            batch=doc["batch"],
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            wall_s=time.perf_counter() - begin,
            cpu_s=time.process_time() - cpu,
            d16=D16,
            physical=PHYSICAL,
            release=False,
            training=False,
        )
        doc["modules"] = {
            name: sha(Path(mod.__file__).read_bytes())
            for name, mod in sys.modules.copy().items()
            if name.startswith("research.monthly_coarse_graining.") and getattr(mod, "__file__", None)
        }
    content = encode(doc)
    with dest.open("xb") as f:
        f.write(content)
    verify(dest.read_bytes() == content, "disk")
    print("verified", dest.name, sha(content), flush=True)


if __name__ == "__main__":
    main()

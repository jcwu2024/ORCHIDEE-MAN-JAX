"""D13. Add only the five missing prescribed P channels to the original D11 shards."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from . import canopy_data as data
from . import canopy_inputs as inputs
from . import forge_pool as pool
from . import succession_plan as prior
from .delivery_capture import sha, verify

PLANT = ("lai", "veget", "vcmax", "temp_growth", "inundation")
ENDS = ("1995", "2010")
SUPPLEMENT = "prescribed.zip"


def prefix(fields):
    """Keep the only platform-sensitive channel separate from exact array checks."""
    rain = fields["sample.weather"][:, :, 7].copy()
    fields["sample.weather"][:, :, 7] = 0
    return {k: sha(x.tobytes()) for k, x in fields.items()}, rain


def export(root, dest):
    """File-only on the sender. Hash signed inputs. No JAX, simulation, or model evaluation."""
    dataset = data.manifest()["pins"]["data"]
    rows = data.sealed(root / pool.OUT / "data", dataset)["rows"]
    verify({s: r["batch"] for s, r in rows.items()} == pool.pool(), "wrong D10 roster")
    _, groups = pool.groups("P")
    tests = set(groups[0] + groups[-1])
    providers, legacy, controls = set(), {}, {}
    with zipfile.ZipFile(dest, "x") as z:
        for s, q in sorted(rows.items()):
            r = data.sealed(root / data.ATLAS / "sites" / s / q["index"], q["pin"])
            verify(
                r["site"] == s
                and r["eligible"]
                and r["role"] == "train"
                and r["batch"] == q["batch"]
                and r["end_clock"] == 876000
                and r["physics"] == pool.PHYSICS
                and r["signed"]["passed"],
                "training scope",
            )
            provider = r["provider"]
            if provider not in providers:
                tests.add(s)
                providers.add(provider)
            if provider in (data.meta.D2, data.meta.D3):
                _, labels = data.legacy(root, s, r)
                pins = r["pins"]["labels"]
                verify(set(pins) == set(data.DATES), "incomplete teacher")
                parts = [data.numbers(labels / k / "labels.npz", pins[k], PLANT) for k in data.DATES]
                values = {k: np.concatenate([v[k] for v in parts]) for k in PLANT}
                verify(
                    all(
                        x.shape == (18250,) and x.dtype == np.float64 and np.isfinite(x).all() for x in values.values()
                    ),
                    "legacy canopy",
                )
                payload = data.pack_arrays(values)
                z.writestr(data.member(s + ".npz"), payload)
                legacy[s] = dict(index=q["pin"], labels=pins, payload=sha(payload))
            if s in tests:
                path = data.checked(root / pool.OUT / "prefix" / (s + ".npz"), q["prefix"])
                with np.load(path, allow_pickle=False) as old:
                    fields = {k: old[k] for k in old.files if k.startswith("sample.")}
                digests, rain = prefix(fields)
                z.writestr(data.member(s + "-rain.npz"), data.pack_arrays({"rain": rain}))
                controls[s] = dict(prefix=q["prefix"], values=digests)
    # Reopen only after closing the Zip central directory, without rewriting the evidence.
    verify(len(legacy) == 73 and controls.keys() == tests, "wrong eligibility or probe set")
    info = dict(dataset=dataset, shards=prior.d11.SHARDS, fields=list(PLANT), legacy=legacy, controls=controls)
    with zipfile.ZipFile(dest, "a") as z:
        z.writestr(data.member("index.json", zipfile.ZIP_DEFLATED), data.encoded(info))
    with zipfile.ZipFile(dest) as z:
        verify(z.testzip() is None and json.loads(z.read("index.json")) == info, "sidecar readback")
    print(pool.digest(dest), dest.stat().st_size, len(legacy), len(controls), sorted(controls))


def modern(home, z, s, rec):
    """Read the five selected columns from the exact two D11 members, in original order."""
    parts = []
    for end in ENDS:
        key = "base-" + end + ".npz"
        raw = (
            data.checked(home / (s + "-" + key), rec["loose"][end]).read_bytes()
            if s == data.LOOSE
            else z.read(s + "/" + key)
        )
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            parts.append(data.codec.unpack({k: f[k] for k in f.files if k.removeprefix(data.codec.PREFIX) in PLANT}))
    return {k: np.concatenate([v[k] for v in parts]) for k in PLANT}


def check_sample(fields, z, s, check):
    values, rain = prefix(fields)
    verify(
        values == check["values"],
        "conditional prefix drift " + s + " " + str([k for k in values if values[k] != check["values"].get(k)]),
    )
    expect = data.codec.unpack(inputs.from_npz(z.read(s + "-rain.npz")))["rain"]
    np.testing.assert_allclose(rain, expect, atol=2e-15, rtol=1e-15)
    return float(np.max(np.abs(rain - expect)))


def conditional(row, plant):
    """Same D10 conditional arguments. The joint reader never opens this sidecar."""
    from . import daily_boundary as boundary
    from . import daily_fit
    from . import forge_steps as steps
    from .bridge_origin_data import Case
    from .teacher50_data import Example

    site, column, params, seed, days, target = row
    verify(
        all(x.shape == (18250,) and x.dtype == np.float64 and np.isfinite(x).all() for x in plant.values())
        and set(plant) == set(PLANT),
        "plant columns",
    )
    canopy = boundary.canopy(
        plant["lai"],
        plant["veget"],
        plant["vcmax"],
        plant["temp_growth"],
        site.arjv,
        site.salt,
        plant["inundation"],
        days.new_year,
    )
    sample = daily_fit.Sample(
        boundary.initial_vector(column),
        boundary.atmosphere(days),
        days.air.qair,
        canopy,
        target[1],
        target[2],
        target[3],
    )
    case = Case(site=site, column=column, params=params, seed=seed, days=days)
    return steps.item(Example(case, params, sample, target[0]), "P")


def sample_fields(sample):
    fields = {
        "sample." + k: np.array(x if k == "initial" else x[:730], copy=True)
        for k, x in sample._asdict().items()
        if k != "target"
    }
    fields.update({"sample.target." + k: x[:730] for k, x in sample.target._asdict().items()})
    return fields


class Reader(prior.Reader):
    def __init__(self, home, index, catalog, supplement, pin):
        super().__init__(home, index, catalog)
        self.supplement = data.checked(supplement, pin)
        with zipfile.ZipFile(self.supplement) as z:
            self.extra = json.loads(z.read("index.json"))
        verify(
            self.extra["fields"] == list(PLANT)
            and self.extra["dataset"] == index["dataset"]
            and self.extra["shards"] == prior.d11.SHARDS
            and len(self.extra["legacy"]) == 73
            and set(self.extra["legacy"]) | set(self.extra["controls"]) <= set(self.lookup),
            "supplement identity",
        )
        self.validated = {}

    def prescribed(self, sites):
        # Decode and authenticate every ordinary D10 joint argument first, one station at a time.
        result, hashes = [], {}
        with zipfile.ZipFile(self.supplement) as extra:
            for s in sites:
                (row,), token = self.read([s])
                hashes.update(token)
                q = self.catalog["rows"][s]
                if s in self.extra["legacy"]:
                    item = self.extra["legacy"][s]
                    content = extra.read(s + ".npz")
                    verify(item["index"] == q["pin"] and sha(content) == item["payload"], "legacy link")
                    plant = data.codec.unpack(inputs.from_npz(content))
                else:
                    with zipfile.ZipFile(self.home / (self.lookup[s] + ".zip")) as z:
                        rec = json.loads(z.read("origins.json"))[s]
                        verify("cache" in rec and rec["index"] == q["pin"], "modern index")
                        plant = modern(self.home, z, s, rec)
                batch = conditional(row, plant)
                if s in self.extra["controls"]:
                    check = self.extra["controls"][s]
                    verify(check["prefix"] == q["prefix"], "D10 prefix identity")
                    self.validated[s] = check_sample(sample_fields(batch[0]), extra, s, check)
                result.append(batch)
                del row
        return result, hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    export(a.root, a.dest / SUPPLEMENT)

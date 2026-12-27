"""Pinned access to two training cases only. No D9 weights, labels or rollout."""

import csv
from pathlib import Path
from typing import NamedTuple

import jax
import numpy as np

from research.monthly_coarse_graining import (
    compact_carbon,
    compact_run,
    expand_baseline,
    large_checkpoint,
    large_model,
    teacher50_source,
)
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import eco_case, experiment

WARM, DRY = SITES = ("141.0-075.0", "319.0-073.0")
N = 390
HERE = Path(__file__).resolve().parent
BASE = "7cf94add5d0ef3e478e096fde1983eae8d5ba490"
D7 = "a57d8bd60cfe58de9bbf12ae61cec483d5275987"
D9 = "304a3968b210ffd6c865c9163c5ce5b4a2b06f88"
PINS = {
    "joint_ac0e292d/fit/C-01": "0043e0a31b528b079b923674039fcc38d3191889bce62e329fb3a8e8ffd00704",
    "joint_ac0e292d/eval/prior-C-01": "806d6726ea938d4e33a929a048910fb56c68a450b514b715097cd2903b51bbfd",
    "atlas_f5e254c1/ecology/D7C-01": "b1e4b2f0a5045e3c50cab0b05ca9eace728a7dd53df1fc07ba034b08621c12b3",
    "atlas_f5e254c1/fit/epoch-001-01": "1ac6fe4fb84baf01e25f64cca08d86fbb7219acc593e0fcd11bc17d1016d32d2",
}
KERNEL = """
large_check large_loss large_model large_boundary rooted_model rooted_boundary root_replay
daily_boundary daily_reduced daily_canopy negative_gpp carbon_pilot compact_carbon feedback
multisoil_net bridge_cold_model projection_fit daily_joint compact_driver compact_package shared_fit
large_checkpoint
""".split()


class Case(NamedTuple):
    site: object
    column: object
    params: object
    seed: object
    days: object


def sources():
    return {f.name: sha(f.read_bytes()) for f in sorted(HERE.glob("*.py"))}


def select(table, site):
    verify(site in SITES, "outside two D7 + D9 training sites")
    raw = table.read_bytes().replace(b"\r\n", b"\n")
    verify(sha(raw) == "bd97bc132c81c426f0461ef556fc9fcf438dc96c32d3c02505615fcd75bdffa8", "D7 roster")
    (row,) = [r for r in csv.DictReader(raw.decode().splitlines(), delimiter="\t") if r["site"] == site]
    verify(row["d7_nominal"] == "1" and row["provider"] == "expand_837c9fb5", "D7 training")
    return row


class Frozen:
    def __init__(self, root, record):
        self.home = root / "outputs/research/monthly_coarse_graining"
        self.fit_path, self.eval_path, self.eco_path, epoch_path = [self.home / k for k in PINS]
        self.fit, self.ev, self.eco, self.epoch = [store.sealed(self.home / k, v)[0] for k, v in PINS.items()]
        spec, _ = eco_case.spec(WARM)
        verify(self.eco["site"] == WARM and self.eco["h"] == spec["original_h"], "D7C ECO_CASES")
        verify(self.epoch["updates"] == self.epoch["completed"] == 92, "D9 epoch metadata")
        shared = {k: sha((Path(large_model.__file__).with_name(k + ".py")).read_bytes()) for k in KERNEL}
        for receipt in (self.fit, self.eco, self.epoch):
            verify(
                receipt["physics"] == spec["physics"] == record["physics"]
                and receipt["runtime"] == spec["runtime"] == record["runtime"]
                and all(receipt["source"][k] == v for k, v in shared.items()),
                "m96_soil / physics / runtime drift",
            )
        record.update(
            diagnostic=True,
            registered=False,
            builds={},
            calls=[],
            inputs={},
            pins=PINS,
            case_base=BASE,
            inspected=[D7, D9],
            trained=[self.fit["git"], self.epoch["git"]],
            shared=shared,
            switches=sources(),
            params=list(compact_run.PARAMS),
            obs=list(compact_run.OBS),
        )
        self.record = record

    def weights(self):
        runners, pack = expand_baseline.frozen(self.home.parents[2])
        _, norm = runners["transfer"]._weights
        release = self.eco["model"]["release"]
        key = self.fit["checkpoints"]["280"]
        verify(release["checkpoint"] == key == self.fit["last"]["digest"], "D7 checkpoint")
        p, stamp = large_checkpoint.load(self.fit_path, key, self.fit["signature"], 280, "m96_soil", norm)
        verify("soil" in p and stamp["network"] == release["network"] == self.fit["last"]["network"], "D7 weights")
        self.record.update(network=stamp["network"], norm_package=pack["package"], checkpoint=key)
        return p, norm

    def binding(self, s):
        row = select(experiment.HERE / "D7_FORWARD.tsv", s)
        use = store.sealed(self.home / f"joint_ac0e292d/use/{s}-01", row["use_sha"])[0]
        ev = self.ev["sites"][s]
        verify(
            use["train"]
            and ev["joint_fit"]
            and ev["use"] == self.fit["binding"]["panels"][s] == row["use_sha"]
            and self.epoch["binding"]["sites"][s]["batch"] == row["batch_sha"]
            and use["pins"]["input"] == row["input_sha"]
            and use["pins"]["labels"] == row["labels_sha"],
            "training membership and providers",
        )
        return row, self.home / row["provider"] / "sites" / s, use

    def case(self, s):
        row, folder, use = self.binding(s)
        ip = folder / use["stages"]["input"]
        r = store.sealed(ip, row["input_sha"])[0]
        start = pkg.rebuild(pkg.read_npz(ip / "initial.npz", r["initial"]))
        half = r["blocks"]["1965"]["half"]
        data = pkg.read_npz(ip / "half-1965.npz", half)
        days = teacher50_source.check_weather(data, r["years"][:5], start)
        verify(
            r["site"] == s
            and r["njsc"] == int(row["usda"])
            and r["initial_clock"] == int(start["column"].clock) == 0
            and r["physics"] == self.record["physics"]
            and start["params"].shape == (4,),
            "training input",
        )
        if s == WARM:
            _, ref = eco_case.spec(s)
            verify(
                ref["files"]["input"]["sha256"] == row["input_sha"] and r["paper"]["arjv"] == ref["fixed_arjv"],
                "ECO input",
            )
            np.testing.assert_array_equal(start["params"], ref["params"])
        self.record["inputs"][s] = dict(
            input=row["input_sha"],
            initial=r["initial"],
            half=half,
            use=row["use_sha"],
            batch=row["batch_sha"],
            params=start["params"].tolist(),
            arjv=r["paper"]["arjv"],
            usda=r["njsc"],
        )
        return Case(**start, days=compact_run.interval(days, 0, 0, N))

    def physical(self, s):
        """Only D7 trained, original-arm physical diagnostics, never D9 targets."""
        row, folder, use = self.binding(s)
        path = folder / use["stages"]["labels"]
        info = store.sealed(path, row["labels_sha"])[0]
        path = path / "base/1965"
        block = store.sealed(path, info["arms"]["base"]["1965"]["report"])[0]
        f = path / "labels.npz"
        verify(sha(f.read_bytes()) == block["labels"], "D7 base")
        self.record["inputs"][s].update(physical_labels=row["labels_sha"], block=block["labels"])
        with np.load(f, allow_pickle=False) as data:
            return {k: data[k][:N] for k in ("roots", "shumdiag", "humrel", "next_humrel", "gpp", "active")}

    def forecast(self, s):
        self.binding(s)
        digest = self.ev["sites"][s]["modes"]["signed"]["digest"]
        f = self.eval_path / s / "signed.npz"
        verify(sha(f.read_bytes()) == digest, "D7C signed")
        self.record["inputs"][s]["forecast"] = digest
        with np.load(f, allow_pickle=False) as data:
            return data["obs"][:N]

    def early(self):
        return pkg.read_npz(self.eco_path / "daily.npz", self.eco["daily"])

    def finish(self):
        verify(self.record["switches"] == sources(), "source drift")


def portion(tree, index):
    return jax.tree.map(lambda v: v[index], tree)


def write(folder, record, name, fields):
    arrays = pkg.flatten(fields)
    digest = pkg.save_npz(folder / (name + ".npz"), arrays)
    read = pkg.read_npz(folder / (name + ".npz"), digest)
    verify(
        arrays.keys() == read.keys()
        and all(
            a.dtype == read[k].dtype and a.shape == read[k].shape and a.tobytes() == read[k].tobytes()
            for k, a in arrays.items()
        ),
        "archive readback",
    )
    record.setdefault("files", {})[name] = digest


def restore(data, day):
    """End of this source day, one-based. All recurrence fields are from the same forecast."""
    day = np.asarray(day)
    verify(
        day.dtype.kind in "iu"
        and day.size
        and np.all((day >= 1) & (day <= len(data["state.clock"])))
        and np.array_equal(data["state.clock"][day - 1], day * 48),
        "state clock",
    )

    def recover(cls, prefix):
        return cls(
            **{k: data[prefix + k][day - 1] for k in cls._fields if k != "plant"},
            **(
                {"plant": recover(compact_carbon.CompactCarbonState, "state.plant.")}
                if cls == large_model.State
                else {}
            ),
        )

    return recover(large_model.State, "state.")


def load(args, record, s):
    name, pin = args.candidate
    verify(s in SITES and Path(name).name == name and name not in ("", ".", ".."), "pinned prefix")
    path = args.output.parent / name
    receipt = store.sealed(path, pin)[0]
    verify(
        receipt["inputs"][s]["initial"] == record["inputs"][s]["initial"]
        and receipt["network"] == record["network"]
        and receipt["shared"] == record["shared"]
        and receipt["pins"] == PINS,
        "restart identity",
    )
    record["prefix"] = [name, pin]
    return pkg.read_npz(path / (s + ".npz"), receipt["files"][s])

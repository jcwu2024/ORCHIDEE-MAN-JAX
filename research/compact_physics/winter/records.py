"""Only authenticated numeric experiment records, no simulation or teacher data."""

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from jax_orchidee.parameters.vertical_soil import vertical_soil_init

from ..global_validation.domain_readback import BOUNDARY, SNOW, A, Records, U, require
from . import windows

WINTER = Path("20261229-winter-carry")
KIT = Path("20261228-compact-669/deploy/kit-01")
PLAN = "9c68b146f25098467cf26ef66726a2aa912821688b23a645061be6605ef4b4b4"
CYCLE = {
    "141.0-075.0": "0679feaf84587d444f84121b2cbdb71e52127cde579c31fe793ce884538c2706",
    "249.0-113.0": "60add7cd77ffc2a2f6d3b94f16cbcb4a6fe0a2704764268e607e95ff2d975e8c",
}
EDGE = "f7639f28312fb52a37aee69908934dd55add760da7f86385f41a36bd36800bd0"
RESPONSE = "8662de3d3cc73695389755fbe808df819cec3224d9e17af9b8db0619eeb87e60"
JAN = "6b669b29845d39f67916f90a5ae8e7e31c514b7dab33b16b8d1b5dafc73b89b5"
DEPLOY = b"/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/data/"
DESKTOP = b"E:/ORCHIDEE-MAN-JAX/data/"
LEGACY = b"C:/Users/admin/.codex/worktrees/monthly-coarse-graining/ORCHIDEE-MAN-JAX/data/"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def join(parts):
    require(len(parts) and all(p.keys() == parts[0].keys() for p in parts), "inconsistent record")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def checked_deck(data, meta):
    """Bind the issued deck, the Windows path substitution and intervention."""
    plan = json.loads(data.read(KIT / "population.json", PLAN))
    m = meta["input"]
    site = m["site"]
    item = plan["sites"][site]
    p = item["paper"]
    require(item["isolation"] == "train" and m["plan"] == PLAN and p["deck"] == m["deck"], "station")
    with zipfile.ZipFile(io.BytesIO(data.read(KIT / "decks.zip", plan["decks"]))) as z:
        raw = z.read(site + ".def")
    require(digest(raw) == m["deck"] and raw.count(DEPLOY) == 1 and b"IMPOSE_VEG = y\n" in raw, "paper deck")
    require(digest(raw.replace(DEPLOY, DESKTOP)) == p["local"], "path substitution")
    params = p["parameter_readback"].copy()
    if m["name"] == "plus":
        params[0] *= 1.1
        raw, changed = re.subn(
            rb"(?m)^VCMAX25__00014 = [^\r\n]+", b"VCMAX25__00014 = " + format(params[0], ".17g").encode(), raw
        )
        require(changed == 1, "VCMAX25")
    require(params == m["parameters"] and p["arjv"] == m["arjv"], "effective parameter vector")
    require(m["reset_steps"] == list(range(48, 96)) and m["flags"]["OK_EXPLICITSNOW"], "calendar or snow")
    if "executed" in m:
        require(m["executed"] == dict(m["effective"], VCMAX25=params[0]), "executed parameters")
    grid = vertical_soil_init(dict(line.split(" = ", 1) for line in raw.decode().splitlines()))
    require(grid.nslm == 11 and grid.ngrnd == 32, "grid")
    if "dz_mm" in m:
        np.testing.assert_array_equal(grid.dnh * 1000.0, m["dz_mm"])
    return (digest(raw.replace(DEPLOY, DESKTOP)), digest(raw.replace(DEPLOY, LEGACY))), grid


class FileSet:
    def __init__(self, archive: Records, entry, *, incomplete=False):
        label, pin = entry
        require(bool(re.fullmatch("[a-z][a-z0-9-]+", label)), "run name")
        self.archive = archive
        self.home = WINTER / "results" / label
        self.label = label
        self.meta = m = json.loads(archive.read(self.home / "run.json", pin))
        require(not m["release"] and m["folder"].endswith("/" + label), "research only")
        require(bool(m["finished"]) != incomplete, "completion")
        receipt = archive.folder / self.home / "receipt"
        if incomplete:
            require(not receipt.exists() and "failure" in m, "incomplete receipt")
        else:
            require(receipt.read_text().strip() == pin, "mismatched receipt")
        self.decks, self.grid = checked_deck(archive, m)
        if "restart" in m:
            archive.read(self.home / "restart.npz", m["restart"]["file"])
        self.arm = m["arm"]
        self.site = m["input"]["site"]
        tag = {
            "full-probe": "cross",
            "resume": "natural",
            "matched": "warm",
            "legacy-warm": "warm",
            "grain": "snow319",
            "sun-check": "natural",
            "sun-warm": "warm",
            "sun-natural": "natural",
            "sun-plus": "plus",
            "sun-cross": "cross",
        }.get(self.arm, self.arm.removeprefix("full-").removeprefix("tail-"))
        require(m["input"]["name"] == tag, "driver")
        for k, code in m["files"].items():
            require(re.fullmatch("[a-z][a-z0-9-]*", k), "unexpected path")
            archive.read(self.home / (k + ".npz"), code)

    def read(self, key):
        return self.archive.packet(self.home / (key + ".npz"), self.meta["files"][key])

    def match(self, other):
        keys = (
            "name site plan columns deck flags controls date0 parameters arjv effective materials "
            "salinity tide initial templates weather intervention reset_steps"
        )
        for key in keys.split():
            require(self.meta["input"][key] == other.meta["input"][key], "changed input " + key)
        for key in ("executed", "optics", "dz_mm", "znh_m", "unaltered_raw", "january_raw"):
            if key in self.meta["input"] and key in other.meta["input"]:
                require(self.meta["input"][key] == other.meta["input"][key], "changed binding " + key)

    def windows(self):
        """Previous independent full JAX. No root or snow diagnostic is substituted."""
        archive = self.archive
        if self.arm in ("warm", "natural", "sun-warm", "sun-check", "sun-natural"):
            path = U / ("cycle-" + self.site + "-01")
            j = archive.run(path, CYCLE[self.site])
            require(j["site"] == self.site and j["passed"] and j["deck"]["local"] == self.decks[0], "cycle")
            rows = join([archive.packet(path / f"observe-{y}.npz", j["observe"][str(y)]["file"]) for y in (1961, 1962)])
            return rows.pop("days"), rows, 1
        if self.arm == "neighbor":
            path = A / "edge_native-01"
            j = archive.run(path, EDGE)
            require(j["site"] == self.site and j["checked"]["deck_sha256"] == self.decks[1], "neighbor")
            require(j["met"]["forcing_sha256"] == self.meta["input"]["weather"][1]["original_sha"], "neighbor weather")
            rows = archive.packet(path / "window.npz", j["observed"])
            return rows.pop("days"), rows, 1
        if self.arm in ("plus", "sun-plus"):
            path = U / "response-249.0-113.0-vcmax25_plus-02"
            j = archive.run(path, RESPONSE)
            b = archive.run(BOUNDARY, JAN)
            require(j["site"] == b["site"] == self.site and b["deck"] == j["deck"] == self.decks[1], "plus")
            require(
                j["parameters"] == self.meta["input"]["parameters"] and j["arjv"] == self.meta["input"]["arjv"], "plus"
            )
            require(j["events"] == [b["rejection"]] and not b["admitted"], "prior rejection")
            days = windows.selected(archive, j, self.decks[1], self.meta["input"]["weather"])
            return days, archive.packet(BOUNDARY / "native.npz", b["files"]["native"]), 1
        if self.arm in ("snow319", "snow329"):
            path = A / ("snow-" + self.site + "-01")
            j = archive.run(path, SNOW[self.site])
            require(j["site"] == self.site and j["checks"]["deck_sha256"] == self.decks[0], "snow")
            require(
                j["effective"] == self.meta["input"]["effective"] and not j["delta"]["bits_different"], "snow controls"
            )
            require(j["plain"]["digests"] == j["observed"]["digests"], "snow state")
            x = archive.packet(path / "trace.npz", j["trace"])
            # Label the separately audited 319 diagnostic explicitly, never a restart.
            if self.site == "319.0-057.0":
                j = archive.run(
                    A / "snow_review-02", "123ec4243d3a5c90e9836ec65d9074fd901fd662d18903a47f1fc2791ca64c7b"
                )
                old, pin = j["rejected"]
                require(old == "snow_budget-319.0-057.0-01" and not j["usable_for_restart"], "diagnostic scope")
                f = json.loads(archive.read(A / old / "failure.json", pin))
                extra = archive.packet(A / old / "trace.npz", f["trace"])
                require(
                    all(np.array_equal(v, extra[k]) and v.tobytes() == extra[k].tobytes() for k, v in x.items()), "319"
                )
                x.update({k: extra[k] for k in ("rain", "vevapsno", "soil_sink", "old_snow")})
            return x.pop("days"), x, 2
        raise ValueError(self.arm)

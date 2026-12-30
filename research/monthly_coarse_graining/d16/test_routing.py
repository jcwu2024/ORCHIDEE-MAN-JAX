"""Small synthetic public manifests. Tests never open a physical station or run a model."""

import tempfile
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from . import access, epoch, packets, routing, windows


def publish(folder, data):
    folder.mkdir(exist_ok=True, parents=True)
    raw = epoch.encode(data)
    digest = sha256(raw).hexdigest()
    (folder / "index.json").write_bytes(raw)
    (folder / "index.sha256").write_text(digest, encoding="ascii")
    (folder / "SHA256SUMS").write_text(digest + "  index.json\n", encoding="ascii")
    return digest


class Delivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="d16-public-")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.rows = {
            k: dict(role=role, usda="2", reference_seal="panel")
            for k, role in (("a", "train"), ("b", "dev"), ("c", "train"))
        }
        common = dict(
            **access.IDENTITY,
            production_sha256=routing.SUPPLY,
            plan=routing.PLAN,
            root=access.REMOTE.as_posix(),
            kind="production",
            independent_certified=False,
            fit_authorized=False,
        )
        self.parts = []
        for i, (label, s, missing) in enumerate(zip(routing.LABELS, ("a", "b"), (["b", "c"], ["c"]), strict=True)):
            job, code = str(i + 1), str(i + 1) * 40
            role = self.rows[s]["role"]
            ws = [
                dict(
                    first=y,
                    last=y + 4,
                    before=j * 87600,
                    after=(j + 1) * 87600,
                    prefix=f"{y}/",
                    role=role,
                    njsc=2,
                    technical=True,
                    eligible=True,
                    fit_authorized=False,
                    flags=dict.fromkeys(packets.FLAGS, False),
                    params=[1] * 4,
                    start=str(j),
                    end=str(j + 1),
                )
                for j, y in enumerate(windows.YEARS)
            ]
            row = dict(
                **common,
                key=s,
                job=job,
                code=code,
                role=role,
                njsc=2,
                panel="panel",
                status="complete",
                technical=True,
                path=f"{label}/shards/{s}.zip",
                windows=ws,
            )
            self.parts.append(
                dict(
                    **common,
                    label=label,
                    job=job,
                    code=code,
                    sites={s: row},
                    expected=1 + len(missing),
                    missing=missing,
                    errors=missing,
                    failed_ranks=[],
                )
            )
        self.index = dict(
            **common,
            sites=deepcopy(self.parts[0]["sites"] | self.parts[1]["sites"]),
            expected=3,
            missing=["c"],
            assembly_code=self.parts[1]["code"],
        )
        self.path = self.folder / "index.json"
        self.seal()

    def seal(self):
        refs = []
        for part in self.parts:
            pin = publish(self.folder / "batches" / part["label"], part)
            refs.append(
                dict(
                    code=part["code"],
                    job=part["job"],
                    label=part["label"],
                    index_sha256=pin,
                    accepted=len(part["sites"]),
                    missing=len(part["missing"]),
                    rank_alerts=0,
                )
            )
        self.index["attempts"] = refs
        self.digest = publish(self.folder, self.index)
        self.first = refs[0]["index_sha256"]

    def load(self):
        with patch.object(routing, "FIRST", self.first):
            return routing.joint(self.path, self.digest, self.rows)

    def test_route_one_immutable_collector_per_site(self):
        index, _, route = self.load()
        self.assertEqual(route, {"a": "batch-01", "b": "batch-02"})
        report = routing.coverage(index, self.digest, self.rows)
        self.assertEqual(report["historical"]["train"]["missing"], 1)
        self.assertEqual(report["historical"]["dev"]["within_flag_domain"], 10)
        with patch.object(routing, "FIRST", self.first), patch.object(packets, "Store", autospec=True) as build:
            usage = {"a": "evaluate", "b": "train", "c": "train"}
            db = routing.JointStore(self.path, self.digest, self.rows, usage)
            self.assertEqual([call.args[3] for call in build.call_args_list], [{"a": "evaluate"}, {"b": "train"}])
            self.assertEqual([call.args[1]["code"] for call in build.call_args_list], ["1" * 40, "2" * 40])
            db.read("b", 1966, use="train")
            build.return_value.read.assert_called_once_with("b", 1966, use="train")
            for s, use in (("a", "train"), ("b", "evaluate"), ("c", "train"), ("other", "train")):
                with self.assertRaisesRegex(ValueError, "permission"):
                    db.read(s, 1961, use=use)
            self.assertEqual(build.return_value.read.call_count, 1)

    def test_no_implicit_single_part_override(self):
        with self.assertRaisesRegex(ValueError, "joint release"):
            routing.joint(self.folder / "batches" / "batch-01" / "index.json", self.first, self.rows)
        self.index["attempts"][1]["label"] = "../unrelated"
        self.digest = publish(self.folder, self.index)
        with self.assertRaisesRegex(ValueError, "joint release"):
            self.load()

    def test_altered_seals_and_physics(self):
        with self.assertRaisesRegex(ValueError, "publication seal"):
            routing.joint(self.path, "a" * 64, self.rows)
        (self.folder / "batches" / "batch-02" / "index.sha256").write_text("b" * 64, encoding="ascii")
        with self.assertRaisesRegex(ValueError, "index seal"):
            self.load()
        self.parts[1]["physical"] = "other"
        self.seal()
        with self.assertRaisesRegex(ValueError, "source"):
            self.load()

    def test_cannot_relabel_reorder_or_splice(self):
        before = deepcopy(self.index)
        for change in ("role", "job", "code", "path"):
            self.index = deepcopy(before)
            self.index["sites"]["a"][change] = "replacement"
            self.seal()
            with self.assertRaisesRegex(ValueError, "original"):
                self.load()
        self.index = before
        self.parts[1]["sites"]["a"] = deepcopy(self.parts[0]["sites"]["a"])
        self.seal()
        with self.assertRaisesRegex(ValueError, "scope"):
            self.load()

    def test_collector_or_temporal_gaps(self):
        before = deepcopy(self.parts)
        for change in ("code", "job", "windows", "path", "restart"):
            self.parts = deepcopy(before)
            row = self.parts[1]["sites"]["b"]
            if change == "windows":
                row["windows"].pop()
            elif change == "restart":
                row["windows"][3]["start"] = "discontinuous"
            else:
                row[change] = "../bad"
            self.index["sites"]["b"] = row
            self.seal()
            with self.assertRaises(ValueError):
                self.load()

    def test_residual_denominator(self):
        self.index["missing"] = []
        self.seal()
        with self.assertRaisesRegex(ValueError, "membership"):
            self.load()

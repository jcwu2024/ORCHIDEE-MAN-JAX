"""The compact release must verify with only the checkout, without reading the original outputs."""

import json

import pytest

from research.monthly_coarse_graining import forge_release as release


def test_portable_check_rejects_edited_file_and_wrong_counts(tmp_path):
    spec = release.spec
    tables = {}
    for alias in release.TABLES.values():
        path = tmp_path / ("FORGE_" + alias + ".tsv")
        path.write_bytes(b"x\n")
        tables[path.name] = spec.digest(path)
    manifest = dict(
        campaign=spec.NAME,
        physics=spec.PHYSICS,
        protocol=spec.PROTOCOL,
        teacher=spec.HISTORY,
        split=spec.history()["split"],
        tables=tables,
        sources={p.name: spec.digest(p) for p in spec.HERE.glob("forge_*.py")},
        archive=dict(
            entries=3, raw_bytes=14, zip_bytes=12, shards=dict(example=dict(entries=3, raw_bytes=14, bytes=12))
        ),
    )
    receipt = tmp_path / "FORGE_MANIFEST.json"
    receipt.write_text(json.dumps(manifest), encoding="utf8")
    release.check(tmp_path)
    manifest["archive"]["entries"] += 1
    receipt.write_text(json.dumps(manifest), encoding="utf8")
    with pytest.raises(ValueError, match="archive totals"):
        release.check(tmp_path)
    path.write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="changed table"):
        release.check(tmp_path)

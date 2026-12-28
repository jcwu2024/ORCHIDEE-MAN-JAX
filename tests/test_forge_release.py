"""The compact release must verify with only the checkout, without reading the original outputs."""

import json

import pytest

from research.monthly_coarse_graining import forge_release as release


def test_empty_final_cells_keep_column_count_and_raw_source(tmp_path):
    src, dst = tmp_path / "sealed.tsv", tmp_path / "portable.tsv"
    before = b"arm\ttried\tclosure\nP\t50\t\nJ\t1\t0.0\nF\t\t\n"
    src.write_bytes(before)
    pin = release.spec.digest(src)
    with pytest.raises(ValueError, match="table input"):
        release.portable_copy(src, dst, "invalid")
    assert not dst.exists()
    assert release.portable_copy(src, dst, pin) == release.spec.digest(dst)
    assert dst.read_bytes() == b'arm\ttried\tclosure\nP\t50\t""\nJ\t1\t0.0\nF\t\t""\n'
    assert src.read_bytes() == before
    with pytest.raises(FileExistsError):
        release.portable_copy(src, dst, pin)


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

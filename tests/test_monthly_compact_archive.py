import io
import json
import tarfile

import pytest

from research.monthly_coarse_graining.compact_archive import archive_records, block, split
from research.monthly_coarse_graining.compact_sites import file_sha
from research.monthly_coarse_graining.delivery_capture import sha


def test_spatial_split_reproducible_and_one_site_per_block():
    sites = [f"{x:03d}.0-{y:03d}.0" for x in (1, 3, 11, 13, 21, 23) for y in (71, 73, 81, 83)]
    counts = {"train": 3, "validation": 1, "test": 2}
    groups = split(sites, seed=20261219, counts=counts)
    assert groups == split(list(reversed(sites)), seed=20261219, counts=counts)
    assert {g: len(s) for g, s in groups.items()} == counts
    all_sites = [s for group in groups.values() for s in group]
    assert len(set(all_sites)) == 6
    assert len({block(s) for s in all_sites}) == 6
    with pytest.raises(ValueError, match="blocks available"):
        split(sites[:2], seed=0, counts=counts)


def test_archive_readback_checks_member_hashes_without_extracting_other_sites(tmp_path):
    site = "099.0-097.0"
    other = "099.0-099.0"
    prefix = "batch-011/"
    state = f"results/{site}/compiled_checkpoints/paper_driver_1962_year_end_state.pkl"
    journal = f"results/{site}/compiled_checkpoints/multiyear_partial_through_1962.json"
    deck = f"cache/shard-0/{site}/used_run.fixed.def"
    unrelated = f"results/{other}/compiled_checkpoints/paper_driver_1962_year_end_state.pkl"
    stage = [{"id": site, "member": "run.def"}]
    contents = {
        state: b"trusted state bytes",
        journal: b"{}",
        deck: b"deck",
        unrelated: b"unused",
        "site-staging.json": json.dumps(stage).encode(),
    }
    manifest = dict(batch=11, members={k: dict(bytes=len(v), sha256=sha(v)) for k, v in contents.items()})
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    path = tmp_path / "evidence.tar.gz"

    def make_archive():
        with tarfile.open(path, "w:gz") as t:
            for name, data in (contents | {"archive-manifest.json": json.dumps(manifest).encode()}).items():
                entry = tarfile.TarInfo(prefix + name)
                entry.size = len(data)
                t.addfile(entry, io.BytesIO(data))
        return dict(
            archive=path.name,
            archive_sha256=file_sha(path),
            archive_bytes=path.stat().st_size,
            receipt=receipt.name,
            receipt_sha256=file_sha(receipt),
            batch=11,
        )

    origin = make_archive()
    selected, staging, manifest_hash = archive_records(tmp_path, origin, [site])
    assert selected == {site: {k: contents[k] for k in (state, journal, deck)}}
    assert staging == stage and manifest_hash == sha(json.dumps(manifest).encode())
    manifest["members"][state]["sha256"] = "invalid"
    origin = make_archive()
    with pytest.raises(ValueError, match="member digest"):
        archive_records(tmp_path, origin, [site])
    origin["archive_sha256"] = "invalid"
    with pytest.raises(ValueError, match="archive changed"):
        archive_records(tmp_path, origin, [site])

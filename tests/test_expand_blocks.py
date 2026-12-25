import csv
from collections import Counter

import pytest

from research.monthly_coarse_graining import expand_blocks as audit


def test_periodic_eight_neighbors():
    assert (179, 1) in audit.neighbors(-179, 1)
    assert (-179, 1) in audit.neighbors(179, 1)
    assert len(audit.neighbors(-179, 1)) == 8


def test_static_proposal_and_saved_block_audit():
    rows = audit.load()
    blocks = audit.summarize(rows)
    assert Counter(r["candidate_split"] for r in rows) == {"train": 451, "dev": 68, "test": 150}
    assert len(blocks) == 107
    assert sum(b["sites"] for b in blocks if b["split"] == "train" and b["old_pure_train"]) == 219
    assert sum(b["adjacent_train"] for b in blocks if b["split"] == "test") == 61
    with (audit.HERE / "EXPAND_BLOCKS.tsv").open(encoding="utf-8", newline="") as f:
        saved = list(csv.DictReader(f, delimiter="\t"))
    assert saved == [{key: str(value) for key, value in b.items()} for b in blocks]


def test_changed_block_index_is_rejected():
    rows = audit.load()
    rows[0]["block_lon_index"] = "0"
    with pytest.raises(ValueError, match="block index"):
        audit.summarize(rows)

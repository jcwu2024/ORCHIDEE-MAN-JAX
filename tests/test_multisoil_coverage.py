from research.monthly_coarse_graining import multisoil_coverage as c
from research.monthly_coarse_graining import multisoil_roster as r


def test_across_antimeridian_are_neighbors_but_grid_point_is_not_its_own_neighbor():
    assert (179, -9) in c.neighbors(-179, -9)
    assert (-179, 11) in c.neighbors(179, 9)
    assert (-179, -9) not in c.neighbors(-179, -9)
    assert len(c.neighbors(-179, -9)) == 8


def test_unallocated_western_sector_is_not_independently_represented():
    rows = r.load_roster()
    blocks, details = c.geography(rows)
    assert len(blocks) == 107 and len(details) == 669
    assert sum(b["old_reserve20"] for b in blocks) == 20
    assert sum(b["western_gap"] for b in blocks if b["old_reserve20"]) == 0
    assert sum(b["western_gap"] for b in blocks) == 16
    assert sum(b["western_gap"] for b in blocks if b["candidate_split"] == "test") == 0
    for b in blocks:
        assert b["sites"] >= b["adjacent_other_train"] >= b["adjacent_same_usda"]
        assert sum(b[f"USDA{i}"] for i in r.TEXTURES) == b["sites"]

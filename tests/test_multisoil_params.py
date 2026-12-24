from research.monthly_coarse_graining.multisoil_params import (
    read_roster,
    write_compact_roster,
)


def _rows(n=669):
    rows = []
    for index in range(n):
        rows.append(
            {
                "site": f"{index % 360:03d}.0-{index % 180:03d}.0",
                "longitude": str(-179 + (index % 360)),
                "latitude": str(-89 + (index % 180)),
                "block_lon_index": "0",
                "block_lat_index": "0",
                "block_roles": "",
                "historical_role": "",
                "reference_njsc": "2",
                "njsc": str((index % 4) + 1),
                "candidate_split": "train" if index < 60 else "dev",
                "static": "pass",
                "base": "untested",
                "perturb": "untested",
                "full50": "untested",
            }
        )
    # Distinct valid site IDs are mandatory; replace synthetic repeats.
    for index, row in enumerate(rows):
        row["site"] = f"{index:03d}.0-{(index // 360):03d}.0"
    return rows


def test_roster_rejects_wrong_shape(tmp_path):
    path = tmp_path / "roster.tsv"
    path.write_text("site\n001.0-071.0\n", encoding="utf-8")
    try:
        read_roster(path)
    except ValueError as error:
        assert "roster columns differ" in str(error)
    else:
        raise AssertionError("wrong roster shape was accepted")


def test_compact_roster_keeps_only_declared_columns(tmp_path):
    rows = _rows()
    path = tmp_path / "roster.tsv"
    write_compact_roster(path, rows)
    reread = read_roster(path)
    assert len(reread) == 669
    assert reread[0]["site"] == rows[0]["site"]

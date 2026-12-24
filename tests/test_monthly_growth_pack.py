from zipfile import ZipFile

import pytest

from research.monthly_coarse_graining import growth_pack as pack


def test_archive_has_reproducible_contents_and_no_overwrite(tmp_path):
    files = {"example.tsv": b"a\tb\n", "README.md": "地上和地下".encode()}
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    count, size, sha = pack.write(a, files)
    assert count == 3 and pack.write(b, dict(reversed(list(files.items())))) == (count, size, sha)
    with ZipFile(a) as archive:
        assert archive.read("README.md") == files["README.md"]
        assert pack.digest(files["example.tsv"]) in archive.read("SHA256SUMS.txt").decode()
    with pytest.raises(FileExistsError):
        pack.write(a, files)
    assert pack.checked(b, sha) == a.read_bytes()
    b.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="unexpected"):
        pack.checked(b, sha)

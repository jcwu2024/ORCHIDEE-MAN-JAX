"""Check time-window isolation and selective recovery with synthetic bundles."""

from pathlib import Path

import pytest

from research.monthly_coarse_graining import multisoil_archive as tree
from research.monthly_coarse_graining import multisoil_bundle as bundle
from research.monthly_coarse_graining import multisoil_stage_cache as view


def test_masks():
    short = view.selection(["base"], 1995)
    assert short == {"initial.npz", "run.json", "complete.json", "forcing-1995.npz", "base-1995.npz"}
    assert len(view.selection(["base", "vcmax25_minus"], 2010)) == 9
    for arms, end in [([], 1995), (["base", "base"], 2010), (["../base"], 2010), (["base"], 2000)]:
        with pytest.raises(ValueError):
            view.selection(arms, end)


def test_selected_bytes_only(tmp_path):
    root = tmp_path / "raw"
    batch = tmp_path / "batch"
    key = "221.0-087.0/cache-03"
    src = root / key
    src.mkdir(parents=True)
    names = view.selection(["base", "vcmax25_minus"], 2010)
    for f in names - view.META:
        (src / f).write_bytes((f * 30).encode())
    tree.write(src / "run.json", dict(site="221.0-087.0", stage="cache"))
    tree.write(src / "complete.json", dict(report=tree.stream_file(src / "run.json")[1]))
    pin, _ = bundle.pack(root, batch, ["221.0-087.0"], ["cache-03"], 0)
    entries = bundle.inspect(batch, pin)
    short = view.selection(["base"], 1995)
    # A corrupt unrequested suffix must not be read by the short-window view.
    data = (batch / bundle.PAYLOAD).read_bytes()
    (batch / bundle.PAYLOAD).write_bytes(data.replace(b"base-2010", b"dead-2010"))
    output = tmp_path / "prefix"
    size = view.copy_view(batch, entries, key, short, output, 0)
    assert size == sum((src / k).stat().st_size for k in short)
    assert not (output / "complete.json").exists()
    assert {p.name for p in output.rglob("*") if p.is_file()} == short
    for p in output.rglob("*"):
        if p.is_file():
            assert p.read_bytes() == (src / p.name).read_bytes()
    with pytest.raises(FileExistsError):
        view.copy_view(batch, entries, key, short, output, 0)
    with pytest.raises(ValueError, match="base-2010"):
        view.copy_view(batch, entries, key, names, tmp_path / "bad", 0)
    assert not (tmp_path / "bad" / "view.json").exists()


def test_no_mixed_window(tmp_path):
    path = Path(tmp_path) / "view.json"
    tree.write(path, dict(site="221.0-087.0", last=1995, arms=["base"]))
    pin = tree.stream_file(path)[1]
    with pytest.raises(ValueError, match="wrong training view"):
        view.load(tmp_path, "221.0-087.0", "base", 2010, pin)
    with pytest.raises(ValueError, match="changed training view"):
        view.load(tmp_path, "221.0-087.0", "base", 1995, "0" * 64)
    with pytest.raises(ValueError, match="outside D5 pilot"):
        view.load(tmp_path, "000.0-000.0", "base", 1995, pin)

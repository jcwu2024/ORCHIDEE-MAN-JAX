"""Exercise the public bundle CLI on synthetic sealed stages only."""

import hashlib
import json
import sys

import pytest

from research.monthly_coarse_graining import multisoil_archive as archive
from research.monthly_coarse_graining import multisoil_bundle as bundle


@pytest.fixture
def sample(tmp_path, monkeypatch, capsys):
    def run(mode, *args):
        monkeypatch.setattr(sys, "argv", ["bundle", mode, "--batch", str(batch), *map(str, args)])
        bundle.main()
        return json.loads(capsys.readouterr().out)

    root = tmp_path / "source"
    batch = tmp_path / "batch"
    sites = ("000.0-000.0", "001.0-001.0")
    stages = ("input-01", "physical-01")
    for site in sites:
        for stage in stages:
            folder = root / site / stage
            (folder / "empty").mkdir(parents=True)
            (folder / "empty.dat").write_bytes(b"")
            (folder / "data").write_bytes(b"\xff\x00")
            record = json.dumps(dict(site=site, stage=stage.split("-")[0])).encode()
            (folder / "run.json").write_bytes(record)
            archive.write(folder / "complete.json", dict(report=hashlib.sha256(record).hexdigest()))
    pack = ("--sites-root", root, "--site", sites[0], "--site", sites[1], "--stage", stages[0], "--stage", stages[1])
    return run, batch, pack, sites, stages


def test_roundtrip(sample):
    run, batch, pack, sites, stages = sample
    info = run("pack", *pack, "--reserve-gib", 0)
    assert info["files"] == 16 and len(list(batch.iterdir())) == 3
    assert run("verify", "--pin", info["pin"]) == info
    with pytest.raises(FileExistsError):
        run("pack", *pack, "--reserve-gib", 0)
    output = batch.parent / "restored"
    subset = run(
        "restore",
        "--pin",
        info["pin"],
        "--output",
        output,
        "--reserve-gib",
        0,
        "--site",
        sites[1],
        "--stage",
        stages[1],
    )
    assert subset["files"] == 4 and subset["stages"] == [sites[1] + "/" + stages[1]]
    assert archive.verify(output, subset["pin"]).keys() == set(subset["stages"])
    assert (output / "sites" / sites[1] / stages[1] / "data").read_bytes() == b"\xff\x00"
    assert not (output / "sites" / sites[0]).exists()


def test_integrity(sample):
    run, batch, pack, _, _ = sample
    with pytest.raises(ValueError):
        run("pack", *pack, "--reserve-gib", 1e10)
    assert not batch.exists()
    pin = run("pack", *pack, "--reserve-gib", 0)["pin"]
    with pytest.raises(ValueError):
        run("verify", "--pin", "0" * 64)
    path = batch / bundle.PAYLOAD
    raw = path.read_bytes()
    for altered in (b"X" + raw[1:], raw[:-1], raw + b"X"):
        path.write_bytes(altered)
        with pytest.raises(ValueError):
            run("verify", "--pin", pin)


@pytest.mark.parametrize("unsafe", ["../escape", "c:/escape", "a\\x", "/absolute", "aux", "D:stream", "Input", "data"])
def test_index(sample, unsafe):
    run, batch, pack, _, _ = sample
    pin = run("pack", *pack, "--reserve-gib", 0)["pin"]
    entries = bundle.inspect(batch, pin)
    entry = next(iter(entries.values()))
    entry["dirs"].append(unsafe)
    entry["dirs"].extend(["input", "x"])
    entry["dirs"].sort()
    with pytest.raises(ValueError):
        bundle.validate(entries)

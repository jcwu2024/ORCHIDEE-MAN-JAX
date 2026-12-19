"""Portable delivery contains one numeric case and the selected real weight packet."""

import json
import stat
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from research.monthly_coarse_graining import daily_boundary, rooted_boundary
from research.monthly_coarse_graining import daily_bundle as bundle
from research.monthly_coarse_graining.delivery_capture import sha

PHYSICS = "a" * 40
NETWORK = {"seed": 17, "width": 4, "memory": 8}
HEX = "b" * 64


def write(path, value):
    path.write_bytes(bundle.json_bytes(value))


def case(tmp_path):
    folder = tmp_path / "input-case"
    (folder / "weather").mkdir(parents=True)
    np.savez(folder / "initial.npz", **{k: np.asarray(0.0) for k in bundle.initial_fields()})
    np.savez(folder / "weather/atmosphere.npz", **{k: np.asarray(0.0) for k in bundle.WEATHER_FIELDS})
    start = dict(
        site="test-site",
        year=1963,
        parameter_readback=[65.0, 0.03, 0.2, 80.0],
        initial_clock=0,
        checkpoint_sha256=HEX,
        forcing_sha256=HEX,
    )
    origin = dict(
        format=1,
        site_code="test-site",
        start=start,
        package=HEX,
        physics=PHYSICS,
        deck=HEX,
        config=HEX,
        mode="control",
        name="control",
        history={"original_deck_path": "private/path"},
    )
    weather = dict(
        format=1,
        inputs={k: origin[k] for k in ("physics", "deck", "config", "start")},
        counts=[2],
        years=[dict(year=1963, days=2, first=1, last=96, co2=318.57, forcing_path="private/forcing.nc")],
        forcing=sha((folder / "weather/atmosphere.npz").read_bytes()),
        command=["private/path"],
    )
    write(folder / "weather/run.json", weather)
    write(
        folder / "case.json",
        dict(
            format=1,
            initial=sha((folder / "initial.npz").read_bytes()),
            weather=sha((folder / "weather/run.json").read_bytes()),
            bundle=origin,
            command=["private/path"],
        ),
    )
    (folder / "used_run.def").write_text("original exporter metadata")
    write(folder / "export.json", {"original_case": "private/path"})
    return folder


def fit(tmp_path, backend):
    folder = tmp_path / "input-fit"
    folder.mkdir()
    _, _, sources, _ = bundle.backend_spec(backend)
    p = (daily_boundary.initialize if backend == "daily" else rooted_boundary.initialize)(**NETWORK)

    def scale(n):
        return daily_boundary.Scale(np.zeros(n), np.ones(n))

    norm = daily_boundary.Norm(scale(13), scale(()), scale(11))
    checkpoint = folder / "weights-00007.npz"
    np.savez(checkpoint, **{f"leaf{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves((p, norm)))})
    row = dict(file=checkpoint.name, sha=sha(checkpoint.read_bytes()), optimizer="private-optimizer.npz")
    report = dict(
        completed=7,
        network=NETWORK,
        physics=PHYSICS,
        roster={"group": "train", "selection": bundle.shared_data.SELECTION},
        source=bundle.scripts(sources),
        checkpoints={"7": row},
        history=[{"label_path": "private/training-labels"}],
    )
    write(folder / "run.json", report)
    write(folder / "complete.json", dict(run=sha((folder / "run.json").read_bytes()), updates=7))
    return folder


def stub_case_load(folder, *args):
    """Synthetic case for portable packaging tests. The real CLI checks the native schema."""
    metadata = json.loads((folder / "case.json").read_bytes())
    weather = json.loads((folder / "weather/run.json").read_bytes())
    assert metadata["initial"] == sha((folder / "initial.npz").read_bytes())
    assert metadata["weather"] == sha((folder / "weather/run.json").read_bytes())
    assert weather["forcing"] == sha((folder / "weather/atmosphere.npz").read_bytes())
    return (None, None, None, SimpleNamespace(end_clock=np.array([48, 96]))), {}, weather


@pytest.mark.parametrize("backend", ["daily", "rooted"])
def test_pack_minimal_and_reopen_with_actual_weight_loader(tmp_path, monkeypatch, backend):
    with jax.enable_x64():
        source_case, source_fit = case(tmp_path), fit(tmp_path, backend)
        monkeypatch.setattr(bundle.package, "load", stub_case_load)
        dest = tmp_path / "delivery"
        args = SimpleNamespace(case=source_case, fit=source_fit, output=dest, backend=backend, freeze=None, cpu=0)
        manifest, checksum = bundle.pack(args, {}, PHYSICS)
        assert manifest["authorization"] == {"status": "development-unfrozen"}
        assert set(manifest["files"]) == set(bundle.PAYLOAD)
        assert manifest["days"] == 2 and manifest["backend"] == backend
        assert checksum == sha((dest / "manifest.json").read_bytes())
        original, derived = manifest["fit"]["original"], manifest["fit"]["derived"]
        assert original["weights"] == derived["weights"] == sha((dest / "fit/weights.npz").read_bytes())
        assert original["report"] == sha((source_fit / "run.json").read_bytes())
        assert derived["report"] == sha((dest / "fit/run.json").read_bytes()) != original["report"]
        assert set(json.loads((dest / "fit/run.json").read_bytes())) == {
            "completed",
            "network",
            "source",
            "checkpoints",
        }
        for name in ("case/case.json", "case/weather/run.json", "fit/run.json", "manifest.json", "RUN.txt"):
            assert b"private/" not in (dest / name).read_bytes()
        assert not (dest / "fit/complete.json").exists()
        assert (dest / "fit/weights.npz").read_bytes() == (source_fit / "weights-00007.npz").read_bytes()
        check, check_sha = bundle.validate(dest, {}, PHYSICS)
        assert check == manifest and check_sha == checksum
        with pytest.raises(ValueError, match="separate from inputs"):
            bundle.pack(args, {}, PHYSICS)
        (dest / "fit/weights.npz").write_bytes(b"changed")
        with pytest.raises(ValueError, match="bundle payload checksum"):
            bundle.validate(dest, {}, PHYSICS)


def test_frozen_candidate_requires_exact_backend_weight_and_registration(tmp_path, monkeypatch):
    with jax.enable_x64():
        source_case, source_fit = case(tmp_path), fit(tmp_path, "daily")
        monkeypatch.setattr(bundle.package, "load", stub_case_load)
        _, _, candidate, _ = bundle.fit_description(source_fit, "daily", PHYSICS)
        freeze = tmp_path / "frozen.json"
        plan = dict(
            selection=bundle.shared_data.SELECTION,
            protocol=bundle.assess.protocol(),
            decision={"winner": "joint"},
            names=["joint"],
            authorized=[candidate],
            script=bundle.scripts(("shared_selection",)),
            validation={"joint": {"candidate": candidate, "sha": HEX}},
        )
        write(freeze, plan)
        dest = tmp_path / "delivery"
        args = SimpleNamespace(case=source_case, fit=source_fit, output=dest, backend="daily", freeze=freeze, cpu=0)
        manifest, _ = bundle.pack(args, {}, PHYSICS)
        assert manifest["authorization"]["name"] == "joint" and manifest["authorization"]["status"] == "frozen"
        assert bundle.validate(dest, {}, PHYSICS, freeze)[0] == manifest
        with pytest.raises(ValueError, match="unregistered candidate"):
            bundle.authorization(freeze, dict(candidate, backend="rooted"))
        with pytest.raises(ValueError, match="unregistered candidate"):
            bundle.authorization(freeze, dict(candidate, fit=dict(candidate["fit"], weights="c" * 64)))
        write(freeze, dict(plan, validation={"joint": {"candidate": candidate, "sha": "d" * 64}}))
        with pytest.raises(ValueError, match="frozen authorization mismatch"):
            bundle.validate(dest, {}, PHYSICS, freeze)


def test_case_attached_labels_and_npz_extra_members_rejected(tmp_path):
    with jax.enable_x64():
        source = case(tmp_path)
        attached = source / "labels.npz"
        np.savez(attached, obs=np.zeros(1))
        with pytest.raises(ValueError, match="unexpected or missing package entries"):
            bundle.case_metadata(source)
        attached.unlink()
        path = source / "weather/atmosphere.npz"
        np.savez(path, **{k: np.asarray(0.0) for k in bundle.WEATHER_FIELDS}, obs=np.zeros(1))
        with pytest.raises(ValueError, match="unexpected numeric fields"):
            bundle.case_metadata(source)
        path = source / "initial.npz"
        np.savez(path, **{k: np.asarray(0.0) for k in bundle.initial_fields()}, **{"site.snow.labels": np.zeros(1)})
        with pytest.raises(ValueError, match="unexpected numeric fields"):
            bundle.case_metadata(source)


def test_reject_checkpoint_traversal(tmp_path):
    with jax.enable_x64():
        folder = fit(tmp_path, "daily")
        raw = json.loads((folder / "run.json").read_bytes())
        raw["checkpoints"]["7"]["file"] = "../weights.npz"
        write(folder / "run.json", raw)
        write(folder / "complete.json", dict(run=sha((folder / "run.json").read_bytes()), updates=7))
        with pytest.raises(ValueError, match="path traversal"):
            bundle.fit_description(folder, "daily", PHYSICS)
        with pytest.raises(ValueError, match="path traversal"):
            bundle.local(folder / ".." / "input-fit")


def test_reject_symbolic_links(tmp_path):
    folder = tmp_path / "input-fit"
    folder.mkdir()
    write(folder / "run.json", {})
    link = tmp_path / "fit-link"
    try:
        link.symlink_to(folder, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links unavailable on this test host")
    with pytest.raises(ValueError, match="symbolic link or reparse point"):
        bundle.read_json(link / "run.json")


@pytest.mark.parametrize("mode,attrs", [(stat.S_IFLNK, 0), (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT)])
def test_link_and_windows_reparse_metadata_rejected(tmp_path, monkeypatch, mode, attrs):
    link = tmp_path / "linked-directory"
    link.mkdir()
    original = Path.lstat

    def lstat(path):
        if path == link:
            return SimpleNamespace(st_mode=mode, st_file_attributes=attrs)
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="symbolic link or reparse point"):
        bundle.local(link / "run.json")

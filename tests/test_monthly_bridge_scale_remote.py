"""Synthetic portable-package authentication and original optimizer replay checks."""

from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import bridge_scale_remote as remote

bundle, expand = remote.bundle, remote.expand
H = "a" * 64


def reference_row(step, task, years):
    epoch, keys = task
    return dict(
        step=step,
        epoch=epoch,
        loss=0.0,
        norm=0.0,
        update=0.0,
        cpu_s=0.0,
        wall_s=0.0,
        examples=[dict(key=list(k), years=years[k[0]], loss=0.0, parts=[0.0] * 15, stats=[0.0] * 9) for k in keys],
    )


def initial_files(folder):
    folder.mkdir(parents=True, exist_ok=True)
    weights, optimizer = expand.window_fit.ck_files(0)
    files = {
        weights: bundle.save_archive(folder, weights, {"arr_0": np.array([1.0])}),
        optimizer: bundle.save_archive(folder, optimizer, {"leaf0": np.array([0.0])}),
    }
    initial = dict(file=weights, optimizer=optimizer, sha=files[weights]["sha"], optimizer_sha=files[optimizer]["sha"])
    return initial, files


def package(folder, monkeypatch):
    """Exercise the real inventory/plan validation with tiny artificial numeric files."""
    monkeypatch.setattr(remote, "scripts", lambda names: dict.fromkeys(names, H))
    weights, files = initial_files(folder)
    initial = {k: weights[k] for k in ("sha", "optimizer_sha")}
    years = {f"site-{i:02d}": 24 if i < 20 else 6 for i in range(58)}
    tasks = bundle.expected_schedule(years)
    sites = {}
    for index, (site, duration) in enumerate(years.items()):
        base = bundle.site_directory(index)
        shared = bundle.save_archive(folder, f"{base}/shared.npz", {"days.met": np.array([float(index)])})
        samples = {
            arm: bundle.save_archive(folder, f"{base}/{arm}.npz", {"params": np.array([float(i)])})
            for i, arm in enumerate(bundle.ARMS)
        }
        sites[site] = dict(
            years=duration,
            shared=shared,
            arms=samples,
            raw_bytes=48,
            origin=dict(case=H, report=H, arms=dict.fromkeys(bundle.ARMS, H)),
        )
    binding = dict(
        protocol=expand.study.PROTOCOL,
        physics=remote.replay.PHYSICS,
        fit=bundle.B15_RELEASE,
        seed=bundle.SEED,
        network=bundle.NETWORK,
        parameters=bundle.PARAMETERS,
        rate=bundle.RATE,
        epochs=bundle.EPOCHS,
        batch=2,
        updates=bundle.UPDATES,
        total_years=35400,
        normalization_years=6,
        arms=list(bundle.ARMS),
        components=["a"] * 15,
        summary=["b"] * 9,
        starting=dict(step=2900, weights=initial["sha"], report=H, network=bundle.NETWORK),
        initial=initial,
        schedule=expand.parents.digest(tasks),
        original_fit=H,
        selection=H,
        expansion=H,
        zero_control=H,
        pilot=H,
    )
    ident = dict(source_sha256=H, backend="cpu", x64=True, disable_jit=False)
    info = dict(
        format=bundle.FORMAT,
        purpose=bundle.PURPOSE,
        binding=binding,
        source=remote.scripts(bundle.SOURCES),
        producer_runtime=ident,
        years=years,
        tasks=tasks,
        sites=sites,
        initial=weights,
        initial_files=files,
        inventory=bundle.archive_inventory(sites, files),
        reference=dict(
            rows={str(i): reference_row(i, tasks[i - 1], years) for i in bundle.REFERENCE_STEPS},
            checkpoints={str(i): initial for i in bundle.CHECKPOINT_STEPS},
            times=dict(cpu_s=0, wall_s=0, peak_mib=1),
        ),
    )
    return info, seal(folder, info), ident


def seal(folder, info):
    remote.write(folder / "run.json", info)
    stamp = remote.replay.file_sha(folder / "run.json")
    remote.write(folder / "complete.json", dict(run=stamp))
    return stamp


def test_package_authentication_and_changed_input(tmp_path, monkeypatch):
    info, mark, ident = package(tmp_path, monkeypatch)
    loaded, tasks, stamps = remote.authenticate(tmp_path, mark, ident)
    assert loaded["binding"] == info["binding"]
    assert len(tasks) == 1450 and len(stamps) == 58 * 6 + 4
    # Undeclared data cannot be silently accepted into the offline trainer.
    other = tmp_path / "unregistered.npz"
    other.write_bytes(b"future data")
    with pytest.raises(ValueError, match="undeclared files"):
        remote.authenticate(tmp_path, mark, ident)
    other.unlink()
    with pytest.raises(ValueError, match="package seal mismatch"):
        remote.authenticate(tmp_path, "b" * 64, ident)
    with pytest.raises(ValueError, match="different B15"):
        remote.authenticate(tmp_path, mark, dict(ident, source_sha256="b" * 64))
    first, second = info["tasks"][:2]
    info["tasks"][:2] = [second, first]
    new_mark = seal(tmp_path, info)
    with pytest.raises(ValueError, match="changed exported schedule"):
        remote.authenticate(tmp_path, new_mark, ident)
    info["tasks"][:2] = [first, second]
    mark = seal(tmp_path, info)
    path = tmp_path / "cases/00/base.npz"
    with path.open("r+b") as stream:
        stream.seek(10)
        data = stream.read(1)
        stream.seek(10)
        stream.write(bytes([data[0] ^ 1]))
    with pytest.raises(ValueError, match="archive hash changed"):
        remote.authenticate(tmp_path, mark, ident)


def test_reader_caches_one_shared_site_and_checks_package(tmp_path, monkeypatch):
    _, mark, ident = package(tmp_path, monkeypatch)
    info, _, stamps = remote.authenticate(tmp_path, mark, ident)
    calls = []
    read = bundle.read_archive

    def counted(*args, **kwargs):
        calls.append(args[2])
        return read(*args, **kwargs)

    monkeypatch.setattr(bundle, "read_archive", counted)
    monkeypatch.setattr(
        bundle, "split_fields", lambda fields, years: ({"days.met": fields["days.met"]}, {"params": fields["params"]})
    )
    monkeypatch.setattr(remote.training_data, "unpack", lambda fields, years: fields)
    reader = remote.Reader(tmp_path, info, stamps)
    assert reader.get("site-00", "base")["days.met"].item() == 0
    assert reader.get("site-00", "vc90")["params"].item() == 1
    assert calls.count("cases/00/shared.npz") == 1
    assert reader.get("site-01", "base")["days.met"].item() == 1
    reader.get("site-00", "base")
    assert calls.count("cases/00/shared.npz") == 2
    reader.recheck()
    with pytest.raises(ValueError, match="outside sealed training roster"):
        reader.get("unknown", "base")


def test_comparison_keeps_discrete_and_continuous_failures_separate():
    row = reference_row(1, (1, [("a", "base"), ("b", "base")]), dict(a=6, b=24))
    import copy

    observed = copy.deepcopy(row)
    observed["norm"] = 1e-9
    assert remote.compare_row(row, observed)["pass_all"]
    observed["examples"][0]["stats"][4] = 1
    result = remote.compare_row(row, observed)
    assert not result["pass_all"] and result["max_abs"] == 1.0
    assert result["examples"][0]["fields"]["counts"]["mismatch"] == 1


def test_probe_uses_real_ordered_adam_and_creates_checkpoints(tmp_path, monkeypatch):
    """Replay five tiny synthetic gradients using the actual B15 update and checkpoint cadence."""
    import jax
    import psutil

    from jax_orchidee.runners.run_identity import runtime_identity

    input_path, dest = tmp_path / "input", tmp_path / "output"
    input_path.mkdir()
    p, norm = jax.device_put(np.array([0.1, 0.2])), jax.device_put(np.array([1.0]))
    init, _ = expand.shared_fit.optimizer(bundle.RATE)
    moments = init(p)
    weights, optimizer = expand.window_fit.ck_files(0)
    sha = expand.shared_fit.fit.save(input_path / weights, p, norm)
    optimizer_sha = expand.shared_fit.save_tree(input_path / optimizer, moments)
    checkpoint = dict(file=weights, optimizer=optimizer, sha=sha, optimizer_sha=optimizer_sha)
    receipts = {name: bundle.file_receipt(input_path, name) for name in (weights, optimizer)}
    tasks = [(1, [("a", "base"), ("b", "vc90")])] * 5
    years = dict(a=6, b=24)
    references = {str(i): reference_row(i, task, years) for i, task in enumerate(tasks, 1)}
    expected_digests = {str(i): dict(sha=sha, optimizer_sha=optimizer_sha) for i in (0, 1, 5, 1450)}
    original = dict(rows=references, checkpoints=expected_digests)
    info = dict(initial=checkpoint, initial_files=receipts, reference=original, producer_versions={}, producer_git=H)
    code = remote.scripts(bundle.SOURCES)

    def restore(folder, record, step):
        ck = record["checkpoints"][str(step)]
        weights_, norm_ = expand.shared_fit.load_tree(folder / ck["file"], ck["sha"], (p, norm))
        adam = expand.shared_fit.load_tree(folder / ck["optimizer"], ck["optimizer_sha"], init(weights_))
        return weights_, norm_, adam

    monkeypatch.setattr(expand.parents, "restore", restore)
    seen = []

    class Worker:
        def __init__(self, factory, arguments):
            self.cpu, self.wall = process_time(), perf_counter()
            reader = SimpleNamespace(stamps={}, recheck=lambda: None)
            record = dict(
                checkpoints={}, history=[], completed=0, source=code, contract=dict(mode="extended", years=years)
            )
            self.source = SimpleNamespace(
                record=record, info=info, tasks=tasks, reader=reader, runtime=runtime_identity()
            )

        def prepare_windows(self, p, norm):
            pass

        def compute(self, p, norm, key):
            seen.append(key)
            return dict(key=list(key), years=years[key[0]], loss=0.0, parts=[0.0] * 15, stats=[0.0] * 9), np.array(
                [0.2, 0.3]
            )

        def finish(self):
            return dict(
                cpu_s=process_time() - self.cpu, wall_s=perf_counter() - self.wall, **remote.memory(psutil.Process())
            )

    monkeypatch.setattr(remote, "Worker", Worker)
    args = SimpleNamespace(input=input_path, output=dest, cache=tmp_path / "cache", cpu=21, phase="probe", seal=H)
    result = remote.run(args)
    assert result["completed"] == 5 and set(result["checkpoints"]) == {"0", "1", "5"}
    assert seen == [key for _, keys in tasks for key in keys]
    assert not result["comparison"]["prefix"]["pass_all"]
    assert result["comparison"]["prefix"]["max_abs"] > 0.0
    final_p, _, final_adam = restore(dest, result, 5)
    assert int(final_adam[1][0].count) == 5 and not np.array_equal(final_p, p)
    assert (dest / "complete.json").exists()
    assert result["history_file"]["sha"] == remote.replay.file_sha(dest / "history.jsonl")
    assert all(r["rss_mib"] > 0 and r["elapsed_cpu_s"] >= r["cpu_s"] for r in result["history"])
    with pytest.raises(ValueError, match="fresh separate output"):
        remote.run(args)

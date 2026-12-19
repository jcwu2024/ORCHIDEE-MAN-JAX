from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import shared_inverse as shared


def test_cache_reuses_only_executables_and_passes_current_values(monkeypatch):
    calls = []

    def compile_fake(fn, *values):
        calls.append(values)
        return fn, {"compiled": True}

    monkeypatch.setattr(shared, "compile_checked", compile_fake)
    pool = shared.Executables()
    function = lambda x: x * 2  # noqa: E731
    executable, first = pool.get("model", function, np.array([1.0]))
    again, second = pool.get("model", function, np.array([7.0]))
    pool.get("model", function, np.array([1.0, 2.0]))
    assert not first["reused"] and second["reused"] and len(calls) == 2
    np.testing.assert_array_equal(executable(np.array([1.0])), [2.0])
    np.testing.assert_array_equal(again(np.array([7.0])), [14.0])


def test_orphan_replay_can_resume_only_if_identical(tmp_path):
    path = tmp_path / "replay.npz"
    fields = {"obs": np.arange(6.0), "clock": np.array([48])}
    digest = shared.save_replay(path, fields)
    assert shared.save_replay(path, fields) == digest
    with pytest.raises(AssertionError):
        shared.save_replay(path, {**fields, "obs": np.zeros(6)})
    assert shared.sha(path.read_bytes()) == digest


def test_development_never_reads_panel_and_keeps_failure_denominators(monkeypatch, tmp_path):
    proc = SimpleNamespace(memory_info=lambda: SimpleNamespace(peak_wset=10))
    monkeypatch.setattr(shared, "available_virtual", lambda: 10 * 2**30)
    monkeypatch.setattr(shared, "runtime", lambda args: (proc, {}))
    monkeypatch.setattr(shared, "identity", lambda args: {"physics": "tree"})
    monkeypatch.setattr(shared, "memory_watch", lambda *args: None)
    monkeypatch.setattr(shared, "scripts", lambda names: {name: "source" for name in names})
    monkeypatch.setattr(shared.fit, "load_fit", lambda *args: (None, None, {"step": 200}))
    monkeypatch.setattr(shared.data, "roster", lambda *args: pytest.fail("development read panel"))

    def failed_case(*args):
        raise ValueError("synthetic case failure")

    monkeypatch.setattr(shared, "development_case", failed_case)
    for name in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")

    class Backend:
        name = "fake"
        sources = ("fake",)

        @staticmethod
        def provenance(folder, step):
            return {"step": step}

        def __init__(self, folder, ck):
            pass

    args = SimpleNamespace(
        root=tmp_path,
        cache=tmp_path,
        fit=tmp_path,
        output=tmp_path / "out",
        development=True,
        group=None,
        panel=None,
        freeze=None,
        site=["109", "359"],
        step=200,
        arms=list(shared.inverse.HOLDOUTS),
        noise=[0.0, 1.0],
        limit=40,
        seed=20261219,
        cpu=18,
        resume=False,
        retry_failures=False,
    )
    record = shared.run(args, Backend)
    assert record["summary"]["scheduled"] == 2
    assert record["summary"]["expected_experiments"] == 8
    assert record["summary"]["attempted_experiments"] == 8
    assert record["summary"]["successful_experiments"] == 0
    assert "synthetic case failure" in record["sites"]["109"]["results"]["mixed_hi-noise1"]["reason"]
    args.resume = True
    args.root = tmp_path / "different-root"
    with pytest.raises(ValueError, match="resume contract changed"):
        shared.run(args, Backend)


def test_test_guard_runs_before_test_roster(monkeypatch, tmp_path):
    monkeypatch.setattr(shared, "available_virtual", lambda: 10 * 2**30)
    monkeypatch.setattr(shared, "runtime", lambda args: (None, {}))
    monkeypatch.setattr(shared, "identity", lambda args: {"physics": "tree"})
    monkeypatch.setattr(shared, "scripts", lambda names: {name: "source" for name in names})
    monkeypatch.setattr(shared.assess, "provenance", lambda *args: {"step": 400})
    seen = []

    def roster(folder, group):
        seen.append(group)
        assert group == "train"
        return {"group": "train"}

    monkeypatch.setattr(shared.data, "roster", roster)
    for name in ("PJRT_NPROC", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    args = SimpleNamespace(
        root=tmp_path,
        cache=tmp_path,
        fit=tmp_path,
        output=tmp_path / "out",
        development=False,
        group="test",
        panel=tmp_path,
        freeze=None,
        site=None,
        step=400,
        arms=list(shared.inverse.HOLDOUTS),
        noise=[0.0, 1.0],
        limit=40,
        seed=20261219,
        cpu=18,
        resume=False,
        retry_failures=False,
    )
    with pytest.raises(ValueError, match="test requires a frozen choice"):
        shared.run(args)
    assert seen == ["train"] and not args.output.exists()

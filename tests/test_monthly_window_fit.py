"""Lightweight tests of the paired training and replay guards."""

import copy
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from research.monthly_coarse_graining import window_fit as w


def example(site="test", years=6):
    return dict(key=[site, "base"], years=years, loss=2.0, parts=[1.0] * 15, stats=[0.0] * 9)


def history(n=2):
    examples = [example(f"site{i}") for i in range(n)]
    r = dict(step=1, epoch=1, loss=2.0, norm=3.0, update=0.5, examples=examples)
    task = 1, [tuple(v["key"]) for v in examples]
    ref = copy.deepcopy(r)
    for ref_example in ref["examples"]:
        ref_example["parts"].extend([7.0, 9.0])
        ref_example["stats"].append(12.0)
    return r, task, dict(mode="short", years={v["key"][0]: 6 for v in examples}), ref


def test_order_is_independent_of_window_length():
    sites = [str(i) for i in range(29)]
    tasks = list(w.shared_fit.steps(SimpleNamespace(rows=sites), 10, 17, 2))
    assert len(tasks) == 730 and sum(len(keys) == 1 for _, keys in tasks) == 10
    for mode, total in (("short", 8700), ("extended", 15900)):
        years = w.lengths(mode, sites, sites[:8])
        seen = Counter((s, k) for _, keys in tasks for s, k in keys)
        assert len(seen) == 145 and set(seen.values()) == {10}
        assert sum(years[s] * count for (s, k), count in seen.items()) == total
    with pytest.raises(ValueError):
        w.lengths("extended", sites, ["99"])
    with pytest.raises(ValueError):
        w.lengths("extended", sites, ["0", "0"])


@pytest.mark.parametrize("n", [1, 2])
def test_replay_only_uses_common_fields(n):
    row, task, contract, ref = history(n)
    assert w.check_row(row, 1, task, contract, ref) == dict(count=3 + 25 * n, max_abs=0)
    ref["examples"][0]["stats"][8] = 1e-14
    with pytest.raises(ValueError, match="discrete"):
        w.check_row(row, 1, task, contract, ref)


@pytest.mark.parametrize("invalid", ["order", "year", "residual", "nan", "norm", "empty", "loss", "count", "source"])
def test_bad_sample_or_control_is_rejected(invalid):
    row, task, contract, ref = history()
    first = row["examples"][0]
    if invalid == "order":
        row["examples"].reverse()
    elif invalid == "year":
        first["years"] = 24
    elif invalid == "residual":
        first["stats"][7] = 1e-8
    elif invalid == "nan":
        first["stats"][0] = np.nan
    elif invalid == "norm":
        row["norm"] = np.inf
    elif invalid == "empty":
        row["examples"].clear()
    elif invalid == "loss":
        first["parts"][14] = 0.0
    elif invalid == "count":
        first["stats"][6] = 2191.0
    elif invalid == "source":
        ref["examples"][0]["stats"][0] = 0.01
    with pytest.raises(ValueError):
        w.check_row(row, 1, task, contract, ref)


def test_extended_same_batch_allows_new_loss():
    row, task, contract, ref = history()
    contract.update(mode="extended")
    contract["years"]["site0"] = 24
    row["examples"][0].update(years=24, parts=[2.0] * 15, loss=4.0)
    row["loss"] = 3.0
    assert w.check_row(row, 1, task, contract, ref) is None


def test_verify_final_before_loading_data(tmp_path):
    raw = json.dumps(dict(completed=10)).encode()
    (tmp_path / "run.json").write_bytes(raw)
    (tmp_path / "complete.json").write_text(json.dumps(dict(run=w.sha(raw), updates=10)))
    with pytest.raises(ValueError, match="unfinished"):
        w.verify_fit(tmp_path, tmp_path)


def test_restore_is_numeric_when_zip_metadata_changes(tmp_path):
    path, ref = tmp_path / "z.npz", tmp_path / "r.npz"
    np.savez_compressed(ref, weight=np.ones(5), count=np.array(2))
    np.savez(path, weight=np.ones(5), count=np.array(2))
    assert w.compare_archive(path, ref)["max_abs"] == 0
    np.savez(path, weight=np.ones(5), count=np.array(3))
    with pytest.raises(ValueError):
        w.compare_archive(path, ref)


def test_worker_uses_right_horizon(monkeypatch):
    worker = w.Worker.__new__(w.Worker)
    worker.source = SimpleNamespace(
        years={"a": 6, "b": 24},
        record={"builds": {}},
        tasks=[(1, [("a", "base"), ("b", "base")]), (2, [("a", "base")])],
    )

    def prepare(self, p, norm, key):
        self.executable = self.source.years[key[0]]
        return self.executable

    def compute(self, p, norm, key):
        return example(key[0]), self.executable

    monkeypatch.setattr(w.parallel.Worker, "prepare", prepare)
    monkeypatch.setattr(w.parallel.Worker, "compute", compute)
    worker.prepare_windows(None, None)
    assert [worker.compute(None, None, (key, "base"))[1] for key in "aba"] == [6, 24, 6]

"""Validate a small end-to-end optimizer archive, including mismatched evidence."""

import jax
import jax.numpy as jnp
import pytest
import test_monthly_large_fit as sample

from research.monthly_coarse_graining import large_training_report as report


def objective(kind):
    def fn(p, norm, values):
        loss, (terms, stats) = sample.fake_objective(kind)(p, norm, values)
        parts = terms / 2 if kind == "joint" else terms
        return loss, (parts, stats)

    return fn


@pytest.mark.parametrize("phase", ["conditional", "joint"])
def test_check_real_archive_and_history_exposure(tmp_path, monkeypatch, phase):
    monkeypatch.setattr(sample.fit.large_check, "objective", objective)
    monkeypatch.setattr(sample.archive.large_boundary, "initialize", sample.initialize)
    with jax.enable_x64():
        p = sample.initialize("m48", 43)
        norm = jnp.ones(1)
        args, r = sample.config(tmp_path, "01", phase)
        ds = sample.Set()
        sample.fit.train(args, r, ds, p, norm)
        path = args.output
        rows = report.ck.history(path, r["completed"], r["last"]["history"])
        report.validate(rows, ds.roster, phase)
        report.check_files(path, r, rows)
        report.first_step(path, r, norm, p)
        out = report.curve(rows, 2, phase)
        assert len(out) == report.plan.PASSES[phase] and out[0]["years"] == 41
        assert out[0]["loss"] == pytest.approx(out[0]["water"] + (out[0]["carbon"] or 0))
        wrong = [dict(rows[0], days=1), *rows[1:]]
        with pytest.raises(ValueError):
            report.validate(wrong, ds.roster, phase)
        changed = [dict(rows[0], loss=0.0), *rows[1:]]
        with pytest.raises(AssertionError):
            report.validate(changed, ds.roster, phase)
        with pytest.raises(ValueError):
            report.check_files(path, r, changed)
        with pytest.raises(AssertionError):
            report.first_step(path, r, norm, {"weights": p["weights"] + 1})

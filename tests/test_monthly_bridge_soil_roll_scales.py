from types import SimpleNamespace

import pytest

from research.monthly_coarse_graining import bridge_soil_roll_scales as b9


def test_b9_roster_job_readback(tmp_path, monkeypatch):
    ident = {"backend": "cpu"}
    physical = {"runtime": ident, "sites": [str(i) for i in range(58)]}
    digest = "a" * 64
    args = SimpleNamespace(root=tmp_path, archive=tmp_path / "test-archive")
    jobs = {(m, s): (str(m), {}, str(s)) for m in b9.roll_eval.MODES for s in b9.common.e.SEEDS}
    monkeypatch.setattr(b9.archive, "sealed", lambda path: (physical, digest))
    monkeypatch.setattr(b9.archive, "arrays", lambda path, record: {})

    def read(options, record, proof):
        assert options.root == tmp_path and options.input == tmp_path / b9.archive.BASE / "roll/eval"
        assert record == physical and proof == digest
        return jobs

    monkeypatch.setattr(b9.roll_report, "read_jobs", read)
    assert b9.read_jobs(args, ident) == (physical, digest, jobs)
    jobs.pop(("daily", 43))
    with pytest.raises(ValueError, match="grid"):
        b9.read_jobs(args, ident)

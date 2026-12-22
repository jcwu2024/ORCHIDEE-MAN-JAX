"""Exercise B15b's real dispatch to both independent window audits."""

from unittest.mock import Mock

import pytest

from research.monthly_coarse_graining import bridge_expand_readback as reader
from research.monthly_coarse_graining import window_review


@pytest.mark.parametrize("kind", ["long", "validation"])
def test_development_and_long_reach_public_audits(tmp_path, monkeypatch, kind):
    assess = reader.assess
    seed = 71
    path = assess.forecast_path(tmp_path, kind, seed)
    row = {"kind": kind, "seed": seed, "protocol": "example"}
    ident = {"backend": "cpu"}
    monkeypatch.setattr(assess, "ROOT", tmp_path)
    monkeypatch.setattr(reader.weak_directions, "complete_report", lambda p: (row, "digest"))
    monkeypatch.setattr(assess, "verified_fit", lambda *a: (tmp_path, {}, set(), {}, {}, {}))
    monkeypatch.setattr(assess, "source_ids", lambda: {})
    monkeypatch.setattr(reader, "verify_receipt", Mock())
    monkeypatch.setattr(reader, "read_json", lambda p: {"run": "digest"})
    monkeypatch.setattr(reader, "sha", lambda p: "digest")
    monkeypatch.setattr(assess.capacity, "seal", lambda *a: {"run": "digest"})
    monkeypatch.setattr(assess.capacity, "original_roster", Mock())
    monkeypatch.setattr(assess.original, "development_roster", Mock())
    monkeypatch.setattr(assess.evaluator, "verify_development", Mock())
    monkeypatch.setattr(assess.evaluator, "verify_long", Mock())
    monkeypatch.setattr(assess, "check_unchanged", Mock())
    audit = Mock(return_value=17)
    monkeypatch.setattr(window_review, "check_" + kind, audit)
    assert reader.readback(tmp_path, path, ident) == (row, "digest", 17)
    audit.assert_called_once_with(tmp_path, path, row, ident, *([{}] if kind == "validation" else []))

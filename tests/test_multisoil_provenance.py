import pytest

from research.monthly_coarse_graining import multisoil_provenance as prov


def test_preserve_bytes_and_windows_checkout_only():
    raw = b"float64\n"
    win = b"float64\r\n"
    assert prov.identify(raw, prov.sha(raw)) == "as_committed"
    assert prov.identify(raw, prov.sha(win)) == "lf_to_crlf"
    assert prov.identify(raw, prov.sha(b"float32\n")) is None
    assert prov.identify(win, prov.sha(raw)) is None


def test_supervisor_excluded_from_original_manifest_is_also_bound(monkeypatch):
    monkeypatch.setattr(prov, "committed", lambda name, digest: {"source": name, "observed_sha256": digest})
    data = {"s/b": {"source": {"engine": "k"}, "supervisor": "s"}, "s/a": {"source": {"engine": "k"}}}
    assert prov.match(data) == [
        {"source": "engine", "observed_sha256": "k", "runs": "s/a|s/b"},
        {"source": "multisoil_restart", "observed_sha256": "s", "runs": "s/b"},
    ]


def test_no_path_from_report():
    with pytest.raises(ValueError, match="module name"):
        prov.committed("../other", "bad")

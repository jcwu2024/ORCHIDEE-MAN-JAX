import pytest

from research.monthly_coarse_graining import atlas_prefix as prefix


def test_only_contiguous_stopped_years_are_recoverable(tmp_path):
    for years in ([], [1962], [1961, 1963], list(range(1961, 2011))):
        with pytest.raises(ValueError, match="not a continuous prefix"):
            prefix.annual(tmp_path, {}, {}, years)


def test_hash_only_recovery_refuses_unlisted_or_damaged_files(tmp_path):
    state = tmp_path / "1961" / "final.pkl"
    state.parent.mkdir()
    state.write_bytes(b"opaque-checkpoint")
    lines = (prefix.sha(state.read_bytes()) + "  1961/final.pkl\n").encode()
    manifest = tmp_path / "transport.sha256"
    manifest.write_bytes(lines)
    pin = prefix.sha(lines)
    prefix.transport(tmp_path, pin)
    state.write_bytes(b"different")
    with pytest.raises(ValueError, match="damaged annual file"):
        prefix.transport(tmp_path, pin)
    state.write_bytes(b"opaque-checkpoint")
    (tmp_path / "complete.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="unverified files"):
        prefix.transport(tmp_path, pin)
    manifest.write_bytes(lines + lines)
    with pytest.raises(ValueError, match="transfer receipt changed"):
        prefix.transport(tmp_path, pin)
    with pytest.raises(ValueError, match="duplicate or unknown"):
        prefix.transport(tmp_path, prefix.sha(lines + lines))

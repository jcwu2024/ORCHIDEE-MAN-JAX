from pathlib import Path

from research.monthly_coarse_graining import expand_batch as batch


def test_memory_and_disk(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(batch.restart, "capacity", lambda: (20, 17))
    monkeypatch.setattr(batch.shutil, "disk_usage", lambda path: SimpleNamespace(free=100 * 2**30))
    assert not batch.space(".", "native")["ready"]
    assert batch.space(".", "input")["ready"]
    monkeypatch.setattr(batch.shutil, "disk_usage", lambda path: SimpleNamespace(free=70 * 2**30))
    assert not batch.space(".", "input")["ready"]


def test_immutable_stages_and_order(monkeypatch):
    p = Path("test")
    calls = []
    monkeypatch.setattr(batch.plan, "arms", lambda root, site: calls.append(site) or ("base", "vcmax25_plus"))

    def cmd(stage):
        return batch.stage_command(p, p, 2, "example", stage, p)

    assert "research.monthly_coarse_graining.multisoil_restart" in cmd("native")
    assert "--packed" in cmd("cache")
    assert cmd("labels")[-3:] == ["--arms", "base", "vcmax25_plus"]
    assert calls == ["example"]
    assert batch.PHASES["compact"] == ("input", "physical", "labels", "control", "cache")

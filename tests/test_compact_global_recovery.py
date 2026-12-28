"""Small checks only. No station inputs or model runs."""

from dataclasses import asdict

import pytest

from jax_orchidee.driver import source_clock
from research.compact_physics.global_validation import cached, inventory, recovery
from research.compact_physics.supply import resume
from research.monthly_coarse_graining import archive_panel


def test_origin_ledger_and_held_queue():
    sites = {f"{i:03}": dict(isolation="dev") for i in range(602)}
    held = ["dev/" + s for s in list(sites)[40:]]
    prior = {s: dict(status="completed") for s in list(sites)[:40]}
    for i, status in enumerate(("physical_exit", "interrupted", "task_error", "audit_failed", "forcing_excluded")):
        prior[f"{i:03}"]["status"] = status
    result = recovery.partition(sites, held, prior)
    assert result["recover"] == ["001", "002"]
    assert len(result["queue"]) == 564 and set(result["queue"]).isdisjoint(result["sealed"])
    with pytest.raises(ValueError):
        recovery.partition(sites, held[1:] + ["dev/003"], prior)
    with pytest.raises(ValueError):
        recovery.partition(sites, held[1:] + [held[-1]], prior)
    prior["003"]["status"] = "unknown"
    with pytest.raises(ValueError):
        recovery.partition(sites, held, prior)


def test_cost_and_script_constraints():
    assert recovery.budget(21600, 6480)["cny_ceiling"] == 9
    for seconds, previous in [(21600, 6481), (21600, 0), (24000, 1), (1199, 1)]:
        with pytest.raises(ValueError):
            recovery.budget(seconds, previous)
    src = (inventory.PKG / "global_validation/recovery.sh").read_text()
    assert "#SBATCH --nodes=4" in src and "--ntasks=24" in src and "--ntasks-per-node=6" in src
    assert '--wait="$seconds"' in src and "mmap_max" not in src
    assert "--kill-on-bad-exit=0" in src and "--no-requeue" in src and "sbatch " not in src


def test_no_shared_state_and_input_change_is_fatal(tmp_path, monkeypatch):
    paths = []
    rows = {}
    for i in range(50):
        p = tmp_path / str(1961 + i)
        p.write_text("clock")
        paths.append(p)
        rows[str(1961 + i)] = dict(**archive_panel.signature(p), sha256=str(i))

    def read(p):
        y = int(p.name)
        return source_clock.ForcingClockMetadata(
            "noleap", 715765.0 + (y - 1961) * 365, 21600.0, 1460, "timeplussix", "seconds", (y, 1, 1, 0.0), 21600.0
        )

    monkeypatch.setattr(source_clock, "read_forcing_clock_metadata", read)
    cache = tmp_path / "clock.json"
    pin = cached.pack(rows, cache)
    with cached.clock_reader(rows, cache, pin):
        for p in paths:
            assert asdict(source_clock.read_forcing_clock_metadata(p)) == asdict(read(p))
        paths[-1].write_text("modified source")
        with pytest.raises(ValueError):
            source_clock.read_forcing_clock_metadata(paths[-1])
    assert source_clock.read_forcing_clock_metadata is read
    with pytest.raises(ValueError):
        cached.clock_reader(rows, cache, "0" * 64)
    src = tmp_path / "negative.json"
    with pytest.raises(ValueError):
        cached.clock_reader(rows, src, resume.write(src, dict(plan=inventory.PLAN, axes={})))


def test_two_year_control_uses_the_short_signed_ledger():
    signed = dict(days=730, first_clock=48, last_clock=35040, closed=True, full_demand=True, invalid=dict(days=0))
    r = dict(n=2, first_clock=1, last_clock=35040, control=dict(passed=True, bits_different=0), signed=signed)
    recovery.short_gates(r)
    for mismatch in (
        dict(days=729),
        dict(invalid=dict(days=1)),
        dict(full_demand=False),
        dict(closed=False),
        dict(last_clock=35039),
    ):
        with pytest.raises(ValueError):
            recovery.short_gates(dict(r, signed=dict(signed, **mismatch)))
    with pytest.raises(ValueError):
        recovery.short_gates(dict(r, control=dict(passed=True, bits_different=1)))

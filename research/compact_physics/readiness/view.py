"""Read a signed nominal teaching example. Never modify a teacher, enroll a site or consume a fallback as labels."""

from pathlib import Path

from jax_orchidee.runners.run_identity import runtime_identity
from research.monthly_coarse_graining.delivery_capture import verify

from .. import phase_reader, scope, unified
from ..atlas import consumer, source
from . import panel, pilot, registry


def sample(root: Path, decision: tuple[str, str], site: str, *, last: int):
    """Call in the station's archive context. A 1995 request reads only the earlier target blocks."""
    verify(last in (1995, 2010) and site in source.roster(), "training scope or horizon")
    base = root / registry.HOME
    receipt = panel.link(base, decision, "decision-")
    table = (base / decision[0] / "routing.tsv").read_bytes()
    rows = registry.unique(registry.table(table, receipt["sites"]["sha"]))
    verify(rows.keys() == source.roster().keys(), "different training roster")
    row = rows[site]
    verify(row["action"] == "compact_labels" and row["process_view"] == "1", "site has no qualified Compact labels")
    measured = runtime_identity()
    verify(receipt["runtime"] == measured, "different runtime")
    db = source.Snapshot(root, dict(runtime=measured, physics=source.PHYSICS))
    if site in pilot.TRIALS:
        folder = base / f"pilot-{site}-01"
        pin = panel.TRIAL_PINS[site]
        verify(pin == row["diagnostic"], "wrong trial")
        _, trial = unified._selection(folder, pin)
        case = pilot.Trial(db, site, registry.ledger(root))
        result = phase_reader.example(case, folder / "pair", trial["pair"][1], last=last)[0]
    else:
        verify(site in scope.PANEL, "unknown station")
        folder = root / source.OUT / f"station-{site}-01"
        result = unified.example(root, folder, row["diagnostic"], last=last)
    if last == 2010:
        verify(consumer.reader(db)[1](result) == row["example_batch"], "different training tensors")
    db.finish()
    return result

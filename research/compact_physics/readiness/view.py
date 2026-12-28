"""Read a signed nominal teaching example. Never modify a teacher, enroll a site or consume a fallback as labels."""

from pathlib import Path

from jax_orchidee.runners.run_identity import runtime_identity
from research.monthly_coarse_graining.delivery_capture import verify

from .. import phase_reader, scope, unified
from ..atlas import consumer, source
from . import inventory, panel, pilot, reference, registry


def routes(root, decision):
    """Verify the entire signed allowlist before reading site data."""
    base = root / registry.HOME
    receipt = panel.link(base, decision, "decision-")
    table = (base / decision[0] / "routing.tsv").read_bytes()
    rows = registry.unique(registry.table(table, receipt["sites"]["sha"]))
    verify(rows.keys() == source.roster().keys(), "different training roster")
    return receipt, rows


def reference_days(root: Path, decision: tuple[str, str], site: str):
    """Return (provenance, daily array) only, never a partial view or a training sample."""
    verify(site in source.roster(), "training scope")
    receipt, rows = routes(root, decision)
    row = rows[site]
    verify(
        row["action"] == "full_daily" and row["full_view"] == "0" and row["process_view"] == "0",
        "not an assigned daily fallback",
    )
    base = root / registry.HOME
    group = panel.link(base, receipt["panel"], "panel-")
    name, pin = group["references"]
    refs = panel.link(base, (name, pin), "reference-")
    tab = registry.unique(registry.table((base / name / "daily.tsv").read_bytes(), refs["references"]["sha"]))
    path, proof = reference.origins(root, inventory.before(root)[0])[site]
    verify(
        proof == tab[site]["reference"] == row["full_report"] and tab[site]["source"] == path.as_posix(),
        "daily identity",
    )
    metadata, series = reference.chain(root, site, path, proof, dict(refs["drivers"]))
    verify({k: str(v) for k, v in metadata.items()} == tab[site], "daily chain changed")
    return metadata, series


def sample(root: Path, decision: tuple[str, str], site: str, *, last: int):
    """Call in the station's archive context. A 1995 request reads only the earlier target blocks."""
    verify(last in (1995, 2010) and site in source.roster(), "training scope or horizon")
    base = root / registry.HOME
    receipt, rows = routes(root, decision)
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

"""Single cold-origin reference year for the registered boundary test, with no further years or releases."""

from argparse import Namespace

from research.monthly_coarse_graining import multisoil_native, multisoil_pairs
from research.monthly_coarse_graining.delivery_capture import sha, verify
from research.monthly_coarse_graining.fit_horizon import write

from .. import experiment
from . import edge, native, source


def run(args, record):
    db = source.Snapshot(args.root, record)
    plan = edge.plan(args.root)
    site = plan["full_check"]
    case = source.Input(db, site)
    verify(case.bad and site in db.failed and case.pins["input"] == plan["selection"][site]["input"], "actual failure")
    record.update(native.settings(case))
    record.update(through=1961, diagnostic=True, usable_for_restart=False, plan=edge.PLAN, room=native.budget())
    folder = args.output / "1961"
    with source.registration(site):
        _, pin = multisoil_native.simulate(
            Namespace(root=args.root, site=site), case.weather["paper"], case.deck, folder, None, 1961
        )
    write(folder / "link.json", dict(annual=pin, previous="-", year=1961))
    meta, _, _, _ = multisoil_pairs.native_year(folder, 1961, case.weather, pin, "-", 0.0)
    c = meta["cold"]
    verify(
        c["mode"] == "cold_start_no_restart"
        and c["first_istp"] == 1
        and c["initial_carbon"] == meta["initial"] == 0
        and sha((folder / "step1.pkl").read_bytes()) == c["first_half_hour_sha"],
        "cold start",
    )
    record.update(annual=pin, last_clock=meta["last_clock"], final=meta["final"])
    db.finish()


if __name__ == "__main__":
    experiment.execute(run)

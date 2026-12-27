"""Sealed, unpaired 1961–2010 Compact evidence. No reference predictions or legacy state are used."""

import jax
import numpy as np

from research.monthly_coarse_graining import expand_ledger, expand_signed, hybrid_run
from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, phase_long, phase_reader, unified
from . import source


def metadata(case):
    return dict(
        site=case.site,
        identity=case.identity,
        inputs=case.pins["input"],
        usda=case.weather["njsc"],
        first_clock=1,
        through=2010,
        arm="base",
        fields=list(hybrid_run.FIELDS),
        controls=case.controls,
        flags=case.flags,
        paper=case.weather["paper"],
        campaign_table=source.SPLIT,
        legacy_teacher_replacement_qualified=False,
        subdaily_processes_qualified=False,
    )


def signed(folder, report, start, days):
    """Verify maintenance, credit, root and reserve closure on every day, including establishment."""
    row = report["runs"]["labels"]
    entry = start["seed"]
    params = start["params"]
    blocks = {}
    for i, end in enumerate(store.ENDS):
        part = phase_long.read(folder / "labels", row, "labels-" + str(end))
        sl = slice(i * 1825, (i + 1) * 1825)
        np.testing.assert_array_equal(part["clock"], days.end_clock[sl])
        blocks[str(end)] = expand_signed.audit(
            part,
            entry,
            params[3],
            air=np.asarray(days.air.temp_air[sl]),
            slope=params[1],
            weights=start["site"].geometry.root_weights,
        )
        entry = part["carbon"][-1]
    return expand_ledger.merge(blocks)


def readback(folder, report, start, days, *, last):
    cache.periods(last)
    prefix = jax.tree.map(lambda x: x[: (last - 1960) * 365], days)
    direct, fields = phase_reader._read_targets(folder, report, start, prefix, start["params"], last)
    checks = phase_reader.check_example(direct, fields)
    return dict(fields=len(fields), days=len(fields["obs"]), batch=checks)


def validate(folder, report, start, days):
    sign = signed(folder, report, start, days)
    verify(sign["passed"], "signed ledger")
    checks = {str(y): readback(folder, report, start, days, last=y) for y in (1995, 2010)}
    daily = phase_long.read(folder / "plain", report["runs"]["plain"], "daily")
    obs = daily["obs"]
    n = np.flatnonzero(obs[:, 0] < 0)
    years = report["runs"]["plain"]["years"]
    return dict(
        signed=sign,
        checks=checks,
        min_soil_K=min(y["min_K"] for y in years.values()),
        summary={
            k: sum(y["summary"][k] for y in years.values()) for k in ("hydro_steps", "thermal_steps", "surface_steps")
        },
        negatives=[int(v + 1) for v in n],
        zero_days=int((obs[:, 0] == 0).sum()),
        terminal=obs[-1, 2:4].tolist(),
        growth_1995=(obs[-1, 2:4] - obs[35 * 365 - 1, 2:4]).tolist(),
        endpoints=obs[364::365, 2:4].tolist(),
    )


def run(args, record):
    db = source.Snapshot(args.root, record)
    verify(args.case in db.failed, "only pinned legacy failures")
    case = source.Input(db, args.case)
    record.update(**metadata(case), paired=False)
    (days, record["weather"]), record["load"] = unified.timed(case.forcing, days=True)
    phase_long.produce(args.output, record, case, case.start, days)
    record.update(last_clock=876000)
    verify(record["control"]["bits_different"] == 0, "labels changed physical results")
    result, record["recheck"] = unified.timed(validate, args.output, record, case.start, days)
    record.update(**result)
    db.finish()
    print(case.site, record["terminal"], record["summary"], record["signed"]["counts"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=source.roster())

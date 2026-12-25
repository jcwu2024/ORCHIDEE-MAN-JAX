"""Re-open D6 compact labels. Check continuous budgets and nominal/perturbed annual stocks."""

import numpy as np

from . import expand_plan as plan
from . import expand_reuse, expand_signed
from . import multisoil_cache as cache
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_labels as labels
from . import teacher50_run as blocks
from .delivery_capture import verify

SOURCES = (
    *cache.SOURCES,
    "expand_plan",
    "expand_ledger",
    "expand_signed",
    "expand_reuse",
    "multisoil_control",
    "teacher_bulk",
)


def merge(checks):
    counts = ("negative_gpp", "negative_root", "root_floor", "reserve_floor", "invalid")
    sums = (
        "negative_root_gC",
        "root_credit_gC",
        "reserve_credit_gC",
        "negative_day_reserve_debit_gC",
        "negative_day_credit_gC",
        "negative_half_hours",
    )
    rows = list(checks.values())
    verify(len(rows) == 10 and all(r["full_demand"] for r in rows), "expected ten audited blocks")
    for i, r in enumerate(rows):
        verify((r["first_clock"], r["last_clock"], r["days"]) == (i * 87600 + 48, (i + 1) * 87600, 1825), "block clock")
    return dict(
        passed=all(r["closed"] and not r["invalid"]["days"] for r in rows),
        days=sum(r["days"] for r in rows),
        counts={name: sum(r[name]["days"] for r in rows) for name in counts},
        first={name: next((r[name]["first_clock"] for r in rows if r[name]["days"]), None) for name in counts},
        totals={k: sum(r[k] for r in rows) for k in sums},
        minimum_gpp=min(r["minimum_gpp"] for r in rows),
        minimum_root=min(r["minimum_root_gC"] for r in rows),
        max_abs={
            k: max(r["max_abs"][k] for r in rows if k in r["max_abs"])
            for k in sorted({k for r in rows for k in r["max_abs"]})
        },
    )


def check_arm(folder, teacher, start, days, arm):
    prior = start["column"]
    entry = start["seed"]
    sums, checks, annual = {}, {}, []
    param = np.asarray(start["params"]) * labels.ARMS[arm]
    for end, meta, fields, state, one in labels.read(folder, teacher, start["params"], arm):
        key = str(end)
        np.testing.assert_array_equal(param, meta["link"]["params"])
        before = blocks.check_block(fields, prior, state, one, start["seed"], meta)
        verify(teacher["arms"][arm][key]["checks"] == before, "physical check changed")
        for k, value in before["closure"].items():
            sums[k] = max(value, sums.get(k, 0.0))
        sl = slice(meta["before"] // 48, meta["after"] // 48)
        np.testing.assert_array_equal(fields["clock"], days.end_clock[sl])
        checks[key] = expand_signed.audit(
            fields,
            entry,
            param[3],
            air=np.asarray(days.air.temp_air[sl]),
            slope=param[1],
            weights=start["site"].geometry.root_weights,
        )
        prior, entry = state, state.plant.carbon
        obs = fields["obs"].reshape(5, 365, 6)
        flow = obs[:, :, [0, 1, 4, 5]].sum(1)
        annual.extend(np.column_stack((obs[:, -1, 2:4], flow)).tolist())
    verify(int(prior.clock) == 876000 and len(annual) == 50, "entire arm required")
    return dict(params=param.tolist(), closure=sums, annual=annual, blocks=checks, signed=merge(checks))


def run(args, record):
    site = args.site
    planned = plan.arms(args.root, site)
    parent = args.output.parent
    src = parent / "input-01"
    cached, receipt = common.verified(parent / args.shard, site, "cache")
    ctl, cp = common.verified(parent / args.control, site, "control", cached["control"])
    weather, pin = common.verified(src, site, "input", cached["inputs"])
    lab = parent / args.labels
    teacher, token = common.verified(lab, site, "labels", cached["labels"])
    selected = tuple(teacher["arms"])
    verify(
        selected
        and selected[0] == "base"
        and selected == tuple(a for a in planned if a in selected)
        and set(selected) == set(cached["arms"])
        and ctl["passed"]
        and ctl["trace"]["bits_different"] == 0
        and ctl["labels"] == token
        and ctl["inputs"] == pin == teacher["inputs"]
        and teacher["source"] == cached["label_sources"]
        and teacher["paper"] == weather["paper"] == cached["paper"] == common.paper(args.root, site)[0]
        and teacher["runtime"] == weather["runtime"] == cached["runtime"] == record["runtime"]
        and teacher["materials"] == weather["materials"] == cached["materials"],
        "closed control and cache chain",
    )
    start, days, _, _ = inputs.load(src, site, digest=pin)
    record.update(
        inputs=pin,
        labels=token,
        control=cp,
        cache=receipt,
        physical=ctl["physical"],
        available=selected,
        planned=planned,
        paper=weather["paper"],
        properties=cached["properties"],
        columns=["AGB", "BGB", "GPP", "NPP", "resp_maint", "resp_growth"],
        arms={},
    )
    for arm in selected:
        result = record["arms"][arm] = check_arm(lab, teacher, start, days, arm)
        print(site, arm, result["signed"]["passed"], result["signed"]["counts"], flush=True)
    record["all_closed"] = all(item["signed"]["passed"] for item in record["arms"].values())
    record["complete_panel"] = selected == planned
    if common.scope(site) == 2:
        record["legacy"] = expand_reuse.compare(args.root, site, src, weather, lab, teacher)


if __name__ == "__main__":
    p = common.parser(__doc__)
    for arg, name in (("shard", "cache"), ("labels", "labels"), ("control", "control")):
        p.add_argument("--" + arg, default=name + "-01", choices=[f"{name}-{i:02d}" for i in range(1, 5)])
    common.job(p.parse_args(), "ledger", SOURCES, run)

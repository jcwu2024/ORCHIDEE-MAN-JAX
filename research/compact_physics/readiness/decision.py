"""Research routing, not registration. Report current products separately from unresolved Compact work."""

from collections import Counter

from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment
from ..atlas import source
from . import inventory, panel, registry, residual, windows

ACTIONS = ("compact_labels", "pending", "full_daily", "full_labels", "isolate")


def classify(row, check, ref):
    """Best *demonstrated* artifact first. Always retain the separate engine and risk axes."""
    s = row["site"]
    verify(
        not check
        or (
            ref
            and check["site"] == s == ref["site"]
            and check["reference"] == ref["reference"]
            and check["inputs"] == row["input_pin"]
        ),
        "unbound panel evidence",
    )
    if ref:
        verify(
            ref["site"] == s
            and ref["days"] == "18250"
            and ref["fields"] == "10"
            and ref["continuous_labels"] == "False"
            and len(ref["daily_bytes_sha"]) == 64,
            "full labels require a separate longitudinal protocol",
        )
    if check and check["engine"] == "compact":
        verify(
            check["pair"] == "passed"
            and check["control_bits"] == "0"
            and check["targets"] == "15"
            and check["signs"] == "0"
            and check["daily_failures"] == check["zero_mismatches"] == "0"
            and check["annual_failures"] == check["phase_beyond"] == "0"
            and len(check["batch"]) == 64
            and check["d7_stocks"] == check["d7_processes"] == "True",
            "incomplete original gates",
        )
        return "compact_labels", "paired", "new_version_only"
    if check:
        verify(check["engine"] == "full_jax" and check["fallback_guard"] == "True", "fallback leaked labels")
        phases = {"failed": "pair_failed", "screen_failed": "screen_failed", "not_run": "outside_panel"}
        verify(check["pair"] in phases, "invalid negative decision")
        return "full_daily", phases[check["pair"]], "preserve_refusal"
    exit_code = row["new_exit"]
    if exit_code == "soil_at_or_below_zero":
        state, next_step = "cold_exit", "validate_colder_soils"
    elif exit_code == "leaf_floor" or row["d9"] == "leaf_floor":
        state = "leaf_exit" if exit_code else "legacy_leaf_only"
        next_step = "verify_depletion_and_recovery"
    elif row["d9"] == "snow_input":
        state, next_step = "forcing_refused", "snow_capable_engine"
    elif row["d9"] == "soil_balance":
        state, next_step = "water_hold", "close_soil_ledger"
    elif row["d9"] == "prior":
        state, next_step = "prior_hold", "resolve_prior_quarantine"
    elif row["compact_2010"] == "1":
        state, next_step = "forward_only", "pair_and_collect"
    else:
        verify(not exit_code and row["d9"] in ("included", "warm_profile", "negative_gpp"), "unmapped restriction " + s)
        state, next_step = "untested", "cold_pair_and_reader"
    if ref:
        return "full_daily", state, next_step
    return ("pending" if state in ("forward_only", "untested") else "isolate"), state, next_step


def summaries(rows):
    verify(len(rows) == 451 and len({x["site"] for x in rows}) == 451, "complete roster")
    summary = {}
    for label, count in (("1", 363), ("0", 88), ("all", 451)):
        part = [x for x in rows if label == "all" or x["last_update"] == label]
        verify(len(part) == count, "wrong denominator")
        n = Counter(x["action"] for x in part)
        verify(n.keys() <= set(ACTIONS), "unknown routing")
        summary[label] = dict(
            sites=count,
            actions={k: n[k] for k in ACTIONS},
            unif=dict(Counter(x["compact"] for x in part)),
            daily_available=sum(bool(x["daily_ref"]) for x in part),
            registered=0,
            full_labels=0,
        )
    return summary


def run(args, r):
    db, ledger = registry.check_source(args, r)
    base = args.output.parent
    p = panel.link(base, args.pair, "panel-")
    water = panel.link(base, args.window, "residual-")
    verify(water["sites"].keys() == residual.BALANCES.keys(), "water controls")

    def get(pair, category, table, key):
        rr = panel.link(base, pair, category + "-")
        return registry.unique(registry.table((base / pair[0] / (table + ".tsv")).read_bytes(), rr[key]["sha"]))

    groups = get(args.pair, "panel", "panel", "panel")
    refs = get(p["references"], "reference", "daily", "references")
    inputs = get(p["inventory"], "inventory", "inputs", "training")
    verify(
        set(inputs) == set(db.train)
        and len(groups) == 20
        and len(refs) == 45
        and set(groups) <= refs.keys() <= inputs.keys(),
        "wrong evidence scope",
    )
    audits = {}
    for s, pin in zip(windows.SITES, (args.traces[:2], args.traces[2:]), strict=True):
        w = panel.link(base, pin, "windows-" + s + "-")
        verify(
            w["site"] == s
            and groups[s]["report"] == w["station"][1]
            and groups[s]["batch"] == w["batch"]
            and w["terms"] == windows.FORGE
            and w["prefix_codec"] == windows.PACK
            and w["exact"]
            and not w["native_730"]["limits"]["beyond"],
            "window checks " + s,
        )
        audits[s] = dict(
            report=pin,
            two_year_fields=w["native_730"]["limits"],
            join=w["cross"]["join"],
            control=w["cross"]["control"],
            prefix=w["prefix"],
            packed=w["packed"],
        )
    output = []
    oldruns = base.parent / source.OUT.name
    edge = store.sealed(oldruns / "edge_water-01", "4ec5e439d711a11e3e3cee029ef6dd6919f4e912acc3f4515b5a5da337605556")[
        0
    ]
    for s, x in inputs.items():
        trial = groups.get(s, {})
        if trial:
            verify(x.get("input_pin") or x["old_inputs"], "missing identity")
            x["input_pin"] = x.get("input_pin") or x["old_inputs"]
        ref = refs.get(s, {})
        action, state, next_step = classify(x, trial, ref)
        detail = x["new_exit"] or x["d9"]
        if trial:
            detail = trial["reason"] or "daily_state_and_reader_verified"
        if s in edge["sites"]:
            event = edge["sites"][s]
            verify(int(x["exit_clock"]) == event["clock"] and not event["state"]["beyond"], "cold boundary")
            x["ice_on_exit"] = int(bool(event["after"]["ice_layers"]))
        if s in water["sites"]:
            v = water["sites"][s]
            verify(v["balance"] == x["old_pin"] and v["failure"] == x["d9_detail"], "unbound water hold")
            x["same_december_soil"] = v["candidate"]["largest_soil"]
            x["annual_trace_step"] = v.get("annual_trace", {}).get("first_step", "")
        verify(ledger[s]["last_update"] == x["last_update"], "epoch change")
        output.append(
            dict(
                site=s,
                usda=x["usda"],
                d2_soil=x["d2_soil"],
                default_soil=x["default_soil"],
                prior_assessment=x["evidence"],
                prior_remote=x["remote_review"],
                last_update=x["last_update"],
                action=action,
                compact=state,
                obstacle=detail,
                next_step=next_step,
                strict=trial.get("pair", "unchecked"),
                process_view=int(action == "compact_labels"),
                daily_ref=ref.get("platform", ""),
                full_view=0,
                registered=0,
                assimilation=0,
                d9=x["d9"],
                old_year=x["old_year"],
                old_doy=x["old_doy"],
                old_step=x["old_step"],
                exit_clock=x["exit_clock"],
                ice_on_exit=x.get("ice_on_exit", ""),
                first_snow=x["first_snow_clock"],
                layer=x["snow_layer"],
                same_december_soil=x.get("same_december_soil", ""),
                annual_trace_step=x.get("annual_trace_step", ""),
                diagnostic=trial.get("report", x["early_pin"]),
                screen=trial.get("screen", ""),
                full_report=ref.get("reference", ""),
                example_batch=trial.get("batch", ""),
                old_batch_equal=trial.get("prior_batch_equal", ""),
                prefix_730="verified" if s in audits else "unchecked",
            )
        )
    r.update(
        counts=summaries(output),
        panel=args.pair,
        residual=args.window,
        views=audits,
        sites=inventory.write(args.output / "routing.tsv", output),
    )
    db.finish()
    print(r["counts"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, comparisons=True, traces=True)

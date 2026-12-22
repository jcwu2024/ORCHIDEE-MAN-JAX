"""Verified, final M48 checkpoints shared by autonomous readouts.

A new experiment supplies a dedicated verifier. The source code and protocol for
each training procedure stay bound by its own verifier and output receipt.
"""

from pathlib import Path

from . import bridge_pair_assess as pair
from .compact_audit import read_json, sha
from .delivery_capture import verify

BASE = pair.original.BRIDGE / "trials"
SEEDS = (43, 71)
EXPANSION = "aa14b7678f5e009dfadcc4c819e2c3375d21f5965dc2442ad47b4dc1b9d15a1d"
TRANSFER_PLAN = Path(__file__).with_name("BRIDGE_TRANSFER_PROTOCOL.md")
TRANSFER_SHA = "2f5f8a0b7e6932118287543329db14c6bd68ba2bfab09c6649edaa07cc832b54"


def _parent_history(meta, name, seed):
    """Expose the training balance of the already verified parent, only in memory."""
    from . import bridge_mean_fit as trial

    verify(
        meta["derived"] is True
        and meta["resumable"] is False
        and meta["additional_updates"] == 0
        and "history" not in meta,
        "B26 export has no independent training history",
    )
    proof = meta["parent"]
    parent = read_json(Path(meta["parent_path"]) / "run.json", proof["report"])
    trial.check_parent(parent, proof, name, seed)
    return dict(meta, history_parent=proof["report"], history=parent["history"])


def _resolve(root, name, seed):
    if name == "historical":
        path = pair.original.historical_path(root, "fit", seed)
        return path, *pair.original.verified_fit(root, path, "long", "control")
    if name == "expand":
        from . import bridge_expand_assess

        return bridge_expand_assess.verified_fit(root, seed, "long")[:4]
    if name in ("joint", "grouped"):
        path = root / pair.BASE / "fit" / name / str(seed)
        return path, *pair.verified_fit(root, path, "long")
    if name in ("rotate", "enrich"):
        if name == "rotate":
            from . import bridge_direction_assess as assess
        else:
            from . import bridge_enrich_assess as assess

        return assess.verified_fit(root, seed, "long")[:4]
    if name in ("leaf", "leaf_pair", "joint20", "grouped20", "mean8", "mean20", "high8", "high20", "blend20"):
        if name in ("high8", "high20", "blend20"):
            from . import bridge_coverage_fit as trial
        elif name in ("mean8", "mean20"):
            from . import bridge_mean_fit as trial
        elif name in ("joint20", "grouped20"):
            from . import bridge_combined_fit as trial
        else:
            from . import bridge_leaf_fit as trial

        path = trial.location(root, name, seed)
        meta = trial.verify_fit(root, path)
        if name in ("mean8", "mean20"):
            meta = _parent_history(meta, name, seed)
        active = set(meta["contract"]["years"])
        return path, meta, active, pair.shared_assess.provenance(path, pair.STEPS, meta["roster"])
    raise ValueError("unregistered M48 trial: " + str(name))


def accepted(root, name, seed, ident):
    """Require the actual training run, all exposure windows and its last checkpoint."""
    root = Path(root)
    verify(root.resolve() == pair.ROOT.resolve() and seed in SEEDS, "registered M48 root and seed")
    verify(sha(TRANSFER_PLAN) == TRANSFER_SHA, "changed same-site transfer protocol")
    path, meta, active, ck = _resolve(root, name, seed)
    contract = meta["contract"]
    years = contract["years"]
    nlong = sum(n == 24 for n in years.values())
    step = 1450 if name in ("historical", "expand") else pair.STEPS
    verify(
        meta["runtime"] == ident
        and contract["seed"] == seed
        and meta["variant"] == "m48"
        and meta["task"] == "expanded"
        and meta["mode"] == "extended"
        and meta["control"] is False
        and meta["network"] == ck["network"] == pair.evaluator.network("m48", seed)
        and meta["parameters"] == pair.evaluator.COUNTS["m48"]
        and meta["physics"] == pair.long.long_panel.PHYSICS
        and meta["arms"] == list(pair.weak_directions.FIT_ARMS)
        and meta["roster"]["group"] == "train"
        and len(meta["roster"]["rows"]) == len(active) == 58
        and active == set(years) == {r["site"] for r in meta["roster"]["rows"] if r["status"] == "admitted"}
        and set(years.values()) == {6, 24}
        and all(years.get(s) == 24 for s in pair.long.MAIN)
        and nlong in (8, 20)
        and contract["normalization_years"] == 6
        and contract["updates"] == meta["completed"] == ck["step"] == step
        and contract["total_years"] == sum(years.values()) * 5 * meta["epochs"]
        and ck["report"] == sha(path / "run.json"),
        "M48 trial identity and data exposure",
    )
    final = meta["checkpoints"][str(step)]
    verify(
        sha(path / final["file"]) == ck["weights"] == final["sha"]
        and (nlong == 8 or contract.get("expansion") == EXPANSION),
        "M48 final weights and 20-site physical reference",
    )
    proof = dict(
        name=name,
        seed=seed,
        step=step,
        report=ck["report"],
        seal=sha(path / "complete.json"),
        weights=ck["weights"],
        protocol=contract["protocol"],
        transfer=TRANSFER_SHA,
        schedule=contract["schedule"],
        expansion=contract.get("expansion"),
        nlong=nlong,
    )
    return path, meta, active, ck, proof

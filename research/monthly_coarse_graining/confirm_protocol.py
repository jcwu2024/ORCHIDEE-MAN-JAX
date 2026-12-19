"""Draw a second spatial confirmation cohort without using performance data."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import compact_archive as original
from . import daily_inverse as inverse
from . import error_metric, shared_data
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

SEED = 20261220
COUNT = 16
ARMS = ("base", "mix1", "mix2", "mix3", "mix4")
PROTOCOL = Path(__file__).with_name("CONFIRM_PROTOCOL.md")
FREEZE = "90adee60e6b46fb60fb88f2846846153dadb57942f985449a7404695990b45be"
WEIGHTS = "bccb2231553c8e94b8c54528edd457fe3cc09543677ba8c2cc06262683978065"
MOMENT = "04ceaa4fe94d0aec8ef70aba2e9c6303ed2aae6c160795c033c577fb49318d45"
PHYSICS = "6219279e75803ed1d36847771e56e18689a55001"
SOURCES = ("confirm_protocol", "compact_archive", "compact_sites", "shared_data", "error_metric", "daily_inverse")
MODES = ("main", "metric")


def trial(index):
    """Orthogonal in amplitude-standardized coordinates, signed separately at each site."""
    if not 0 <= index < COUNT:
        raise ValueError("station index")
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 10, index]))
    amplitude = rng.uniform([0.03, 0.06, 0.03, 0.05], [0.09, 0.18, 0.10, 0.12])
    orientation = rng.choice([-1, 1], size=4)
    basis = (np.ones((4, 4)) - 2 * np.eye(4)) * orientation
    scale = 1.0 + basis[rng.permutation(4)] * amplitude
    verify(np.all(scale > inverse.LOWER) and np.all(scale < inverse.UPPER), "perturbation outside solver bounds")
    q = dict(zip(ARMS, [np.ones(4).tolist(), *scale.tolist()], strict=True))
    return dict(
        amplitudes=amplitude.tolist(),
        multipliers=q,
        seeds={arm: 1000 * SEED + len(ARMS) * index + i for i, arm in enumerate(ARMS)},
    )


def draw(eligible, previous, excluded):
    taken = {original.block(code) for code in (*previous, *excluded)}
    remaining = [site for site in eligible if original.block(site) not in taken]
    chosen = original.split(remaining, seed=SEED, counts={"confirm": COUNT})
    return chosen, dict(
        sites=len(remaining),
        blocks=len({original.block(s) for s in remaining}),
        excluded_blocks=[list(x) for x in sorted(taken)],
    )


def static_pool(path):
    raw = path.read_bytes()
    verify(sha(raw) == shared_data.SELECTION, "incorrect previous selection")
    first = json.loads(raw)
    allowed = {r["site"]: r for r in first["screened"] if not r["failures"]}
    previous = [r["site"] for r in first["sites"]]
    verify(
        len(allowed) == first["eligible"] == 280
        and len(previous) == 56
        and first["excluded"] == list(original.EXCLUDED)
        and original.split(allowed) == first["groups"],
        "original split changed",
    )
    groups, info = draw(allowed, previous, first["excluded"])
    return allowed, groups, info


def design(groups, info, allowed):
    ordered = groups["confirm"]
    verify(len(ordered) == len(set(map(original.block, ordered))) == COUNT, "distinct confirmation blocks")
    return dict(
        format=1,
        seed=SEED,
        selection=shared_data.SELECTION,
        freeze=FREEZE,
        weights=WEIGHTS,
        moment=MOMENT,
        physics=PHYSICS,
        protocol=sha(PROTOCOL.read_bytes()),
        source=scripts(SOURCES),
        eligible=info,
        groups=groups,
        sites=[
            dict(
                site=site,
                group="confirm",
                block=list(original.block(site)),
                coordinate=list(original.coordinate(site)),
                static=allowed[site],
            )
            for site in ordered
        ],
        trials={site: trial(i) for i, site in enumerate(ordered)},
        estimators=list(MODES),
        noise=[0, 1],
        budget=40,
        prior=error_metric.PRIOR.tolist(),
        parameters=list(original.PARAMETERS),
        bounds=[inverse.LOWER.tolist(), inverse.UPPER.tolist()],
        years=[1963, 1968],
        calibration_days=1095,
        days=2190,
    )


def read(panel):
    """Bind all draws to the old static pool, the frozen model and the dated procedure."""
    panel = Path(panel)
    raw = (panel / "selection.json").read_bytes()
    check = json.loads((panel / "selection-complete.json").read_bytes())
    verify(check["run"] == sha(raw), "unsealed confirmation draw")
    record = json.loads(raw)
    allowed, groups, info = static_pool(Path(record["parent"]))
    expected = design(groups, info, allowed)
    actual = {k: record[k] for k in expected}
    actual["sites"] = [{k: v for k, v in row.items() if k != "origin"} for row in record["sites"]]
    verify(actual == expected and list(actual["trials"]) == groups["confirm"], "confirmation design changed")
    verify(
        all(list(t["multipliers"]) == list(ARMS) and list(t["seeds"]) == list(ARMS) for t in record["trials"].values()),
        "confirmation arm order",
    )
    origins = original.inventory(Path(record["root"]))
    verify(all(row["origin"] == origins[row["site"]] for row in record["sites"]), "archive ownership changed")
    return record, sha(raw)


def run(args):
    start = process_time()
    proc, _ = runtime(args)
    system = identity(args)
    verify(system["physics"] == PHYSICS, "physical source tree")
    name, key, frozen = error_metric.selected(args.freeze)
    verify(
        frozen == FREEZE
        and name == "roots_joint"
        and key["fit"]["weights"] == WEIGHTS
        and key["physics"] == PHYSICS
        and key["source"] == scripts(tuple(key["source"])),
        "frozen forecast",
    )
    _, moment = error_metric.load(args.metric, key, frozen)
    verify(moment == MOMENT, "frozen training-only second moment")
    prior = args.parent.resolve()
    allowed, groups, info = static_pool(prior)
    plan = design(groups, info, allowed)
    origins = original.inventory(args.root)
    for row in plan["sites"]:
        code = row["site"]
        verify(
            row["static"] == dict(site=code, **original.static_screen(args.root, code)),
            "current static support changed",
        )
        row["origin"] = origins[code]
    plan.update(parent=str(prior), root=str(args.root.resolve()), environment=system)
    args.panel.mkdir(parents=True, exist_ok=False)
    path = args.panel / "selection.json"
    write(path, plan)
    digest = sha(path.read_bytes())
    write(
        args.panel / "selection-complete.json",
        dict(run=digest, cpu_s=process_time() - start, peak_mib=proc.memory_info().peak_wset / 2**20),
    )
    verify(read(args.panel) == (plan, digest), "draw readback")
    print("frozen", digest, info["blocks"], info["sites"], groups, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("root", "panel", "parent", "freeze", "metric", "cache"):
        parser.add_argument("--" + label, type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=18)
    run(parser.parse_args())

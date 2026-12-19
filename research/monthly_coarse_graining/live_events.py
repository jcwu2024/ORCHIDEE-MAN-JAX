"""Root support and daily carbon-branch events in the physical 109 trajectories.

HYDROL hydrol_soil (hydrol.f90 6473–6521) integrates nodal moisture over
layers. Its dynamic root calculation (6585–6601) masks nodes whose incoming
root weight is exactly zero; uptake also depends on water stress (6642–6669).
Here the integral uses final_mc, texture-2 USDA_MCW and the live soil grid.
Root support is the exact positive set at the end of each half hour.

STOMATE npp_calc (stomate_npp.f90 294–387, 447–531) branches at positive
allocatable GPP and calculates NPP = GPP - maintenance - growth respiration.
The three daily groups below account for signed differences between paired
trajectories. These are event coincidences and accounting decompositions;
attribution of carbon differences to root-weight errors requires intervention.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .delivery_capture import verify
from .live_response import read_scaled, run_source
from .live_summary import hash_file, verify_control_source, verify_run
from .paired_cost import pin

CARBON = ("GPP", "resp_maint", "resp_growth", "NPP")
BRANCHES = ("new_positive", "lost_positive", "same_branch")
PERIODS = (("day1", slice(0, 1)), ("first7", slice(0, 7)), ("full", slice(None)))


def layer_margins(f):
    """Compare layer-integrated final MC to the original mineral wilt amount."""
    import numpy as np

    from jax_orchidee.sechiba import hydrol as hy

    dz = f["dz"][0, 0]
    np.testing.assert_array_equal(f["dz"], np.broadcast_to(dz, f["dz"].shape))
    verify(np.all(f["frozen"] == 0), "ice-free moisture integration")
    np.testing.assert_allclose(f["final_mc"], f["liquid"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(f["area"], np.broadcast_to(np.eye(6)[3], f["area"].shape))
    shape = f["final_mc"].shape
    verify(shape[-1] == len(dz) == 11, "11-node hydrology grid")
    wilt = np.asarray(hy.hydrol_layer_moisture_content(np.full(11, hy.USDA_MCW[1]), dz))[0]
    water = np.asarray(hy.hydrol_layer_moisture_content(f["final_mc"].reshape(-1, 11), dz))
    verify(wilt.dtype == water.dtype == np.float64, "x64 layer integration")
    return (water - wilt).reshape(shape), wilt


def root_events(ref, alt, ref_margin, alt_margin):
    """Locate first and terminal uninterrupted root-support disagreements."""
    import numpy as np

    r, a = (f["roots"] > 0 for f in (ref, alt))
    mismatch = r != a
    wrong = mismatch.any(axis=-1)
    flat = wrong.ravel()
    idx = np.flatnonzero(flat)
    equal = np.flatnonzero(~flat)

    def position(i):
        day, step = divmod(int(i), 48)
        return dict(day=day + 1, step=step + 1, istp=int(ref["istp"][day, step]))

    def side(f, margin, day, step, node):
        prev, weight = (float(f[k][day, step, node]) for k in ("inlet_roots", "roots"))
        amount = float(margin[day, step, node])
        return dict(
            inlet_root_weight=prev,
            root_weight=weight,
            wilt_margin_mm=amount,
            uptake_factor=float(f["uptake"][day, step, node]),
            zeroed_this_step=prev > 0 and weight == 0,
            already_zero=prev == 0 and weight == 0,
            zero_with_positive_margin=weight == 0 and amount > 0,
        )

    def event(i, nodes=None):
        p = position(i)
        d, t = p["day"] - 1, p["step"] - 1
        if nodes is None:
            nodes = np.flatnonzero(mismatch[d, t])
        p["nodes"] = [
            dict(node=int(k + 1), ref=side(ref, ref_margin, d, t, k), alt=side(alt, alt_margin, d, t, k)) for k in nodes
        ]
        return p

    by_node = {}
    for k in np.flatnonzero(mismatch.any(axis=(0, 1))):
        wrong_node = mismatch[..., k]
        positions = np.flatnonzero(wrong_node.ravel())
        record = dict(
            mismatched_steps=int(len(positions)),
            first=event(positions[0], [k]),
            last=event(positions[-1], [k]),
        )
        for label, f, margin in (("ref", ref, ref_margin), ("alt", alt, alt_margin)):
            zero = f["roots"][..., k] == 0
            previous_zero = f["inlet_roots"][..., k] == 0
            record[f"{label}_zeroed_here_steps"] = int((wrong_node & zero & ~previous_zero).sum())
            record[f"{label}_already_zero_steps"] = int((wrong_node & zero & previous_zero).sum())
            record[f"{label}_zero_with_positive_margin_steps"] = int((wrong_node & zero & (margin[..., k] > 0)).sum())
            record[f"{label}_already_zero_with_positive_margin_steps"] = int(
                (wrong_node & zero & previous_zero & (margin[..., k] > 0)).sum()
            )
        by_node[str(k + 1)] = record

    sustained = (int(equal[-1]) + 1 if equal.size else 0) if flat[-1] else None
    periods = {}
    for name, window in PERIODS:
        m = wrong[window]
        periods[name] = dict(
            steps=int(m.sum()), mismatch_days=int(m.any(axis=1).sum()), mismatch_day_ends=int(m[:, -1].sum())
        )
    return dict(
        first=event(idx[0]) if idx.size else None,
        last=event(idx[-1]) if idx.size else None,
        last_equal=position(equal[-1]) if equal.size else None,
        sustained_from=event(sustained) if sustained is not None else None,
        sustained_steps=int(flat.size - sustained) if sustained is not None else 0,
        recovered_episodes=int((flat[:-1] & ~flat[1:]).sum()),
        by_node=by_node,
        periods=periods,
    )


def branch_events(ref, alt):
    """Partition daily GPP/respiration/NPP differences by observed branch."""
    import numpy as np

    from .coupled_trial import carbon_branches

    result = {}
    for name, window in PERIODS:
        r, a = ref[window], alt[window]
        gr, ga = (np.array([row["GPP"] for row in rows]) for rows in (r, a))
        verify(np.all(gr >= 0) and np.all(ga >= 0), "true-zero GPP branch decomposition")
        record = carbon_branches(r, a)
        masks = {
            "new_positive": (gr == 0) & (ga > 0),
            "lost_positive": (gr > 0) & (ga == 0),
            "same_branch": (gr > 0) == (ga > 0),
        }
        for key, mask in masks.items():
            days = [row["day"] for row, use in zip(r, mask, strict=True) if use]
            verify(len(days) == record[key]["days"], f"{name} {key} count")
            record[key]["day_indices"] = days

        totals = {k: float(sum(y[k] - x[k] for x, y in zip(r, a, strict=True))) for k in CARBON}
        residual = {k: float(sum(record[b]["gaps"][k] for b in BRANCHES) - totals[k]) for k in CARBON}
        verify(sum(record[b]["days"] for b in BRANCHES) == len(r), f"{name} branch partition")
        verify(max(abs(v) for v in residual.values()) < 1e-8, f"{name} carbon-gap reconciliation")
        record.update(
            total_gap=totals,
            branch_sum_minus_total=residual,
            ref_total={k: float(sum(x[k] for x in r)) for k in CARBON},
            alt_total={k: float(sum(x[k] for x in a)) for k in CARBON},
        )
        result[name] = record
    return result


def run(live, output, proc):
    import jax
    import numpy as np

    import jax_orchidee
    from jax_orchidee.sechiba import hydrol as hy

    verify(jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64")
    root = live / "109-control"
    reference = verify_run(root, "109", "control")
    verify_control_source("109", reference[0], reference[2], {})
    verify(reference[0]["weights"] is None and reference[0]["weights_sha"] is None, "100% original physics")
    deck = (root / "used_run.def").read_bytes()
    margins, wilt = layer_margins(reference[1])
    sources = {"100": run_source(root, reference)}
    sources["100"]["final_mc_liquid_max_difference"] = float(
        np.abs(reference[1]["final_mc"] - reference[1]["liquid"]).max()
    )
    pairs = {}
    for pct in (90, 110):
        path = live / "response" / f"109-control-{pct}"
        candidate = read_scaled(path, pct, reference, "control", deck)
        verify(candidate[0]["weights"] is None and candidate[0]["weights_sha"] is None, f"{pct} original physics")
        np.testing.assert_array_equal(candidate[1]["dz"], reference[1]["dz"])
        alt_margin, alt_wilt = layer_margins(candidate[1])
        np.testing.assert_array_equal(wilt, alt_wilt)
        sources[str(pct)] = run_source(path, candidate)
        sources[str(pct)]["final_mc_liquid_max_difference"] = float(
            np.abs(candidate[1]["final_mc"] - candidate[1]["liquid"]).max()
        )
        pairs[str(pct)] = dict(
            root_support=root_events(reference[1], candidate[1], margins, alt_margin),
            carbon=branch_events(reference[2], candidate[2]),
        )
        verify(proc.memory_info().peak_wset < 2**30, "1 GiB diagnostic memory boundary")
    report = dict(
        site="109.0-103.0",
        year=2002,
        days=101,
        environment=dict(
            python=sys.executable,
            package=jax_orchidee.__file__,
            jax=jax.__version__,
            head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            cpu=proc.cpu_affinity(),
            x64=jax.config.x64_enabled,
            peak_mib=proc.memory_info().peak_wset / 2**20,
        ),
        scripts={
            name: hash_file(Path(__file__).with_name(name + ".py"))
            for name in (
                "live_events",
                "live_summary",
                "live_response",
                "coupled_trial",
            )
        },
        sources=sources,
        soil=dict(
            texture=2,
            mc_wilt_m3_m3=float(hy.USDA_MCW[1]),
            dz_mm=reference[1]["dz"][0, 0].tolist(),
            layer_wilt_mm=wilt.tolist(),
        ),
        pairs=pairs,
        definitions=(
            "Reference 100%, alt 90% or 110% VCMAX25. All gaps alt minus ref. "
            "Root positions use one-based days/half-hours/nodes, absolute source istp. "
            "Sustained_from is the first step of the terminal uninterrupted support-set disagreement; "
            "recovered_episodes counts transitions back to equal sets. Positive wilt margin in mm "
            "on an already-zero root is measured water above wilt with zero root weight, "
            "consistent with the original dynamic support mask. It does not prove actual water uptake. "
            "Carbon contributions are daily signed sums in g C/m²; exact GPP zero versus positive "
            "groups use the native carbon branch. Associations and decompositions, without causal attribution."
        ),
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "events.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=16)
    args = parser.parse_args()
    run(args.live, args.output, pin(args.cpu))

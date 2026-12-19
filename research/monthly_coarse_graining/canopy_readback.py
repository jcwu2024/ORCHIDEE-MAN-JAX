"""Post-hoc same-day C3 substitutions on the seven development sites.

Keep both trajectories fixed. No replaced value enters a later date.
The three groups are fast water / humidity, light-intercepting area and
physiology / inundation. Only the GPP component of A and D is decomposed.
"""

import argparse
import json
from itertools import permutations
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import long_transition as tr
from . import shared_data, shared_score, spatial_evidence
from .compact_run import compile_checked, execute
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import identity, scripts
from .memory_inputs import runtime

REVIEW = "76b312a274739ae40528a8b7286b34c95b4d528e96ae59bd13113cead18bb711"
GROUPS = (("humrel", "qsurf"), ("area",), ("vcmax", "growth_temp", "tide"))
NAMES = ("water_humidity", "area", "physiology_tide")
MODELS = ("roots_joint", "projected")


def mask(bits):
    return tr.mask_of([k for i, group in enumerate(GROUPS) if bits & (1 << i) for k in group])


def decompose(values):
    """Average marginal error reduction over all six orders. Negative values are allowed."""
    v = np.asarray(values, dtype=np.float64)
    verify(v.shape == (8,) and np.isfinite(v).all(), "eight daily combinations required")
    terms = np.zeros(3)
    for order in permutations(range(3)):
        bits = 0
        for i in order:
            nxt = bits | (1 << i)
            terms[i] += (v[bits] - v[nxt]) / 6
            bits = nxt
    np.testing.assert_allclose(terms.sum(), v[0] - v[-1], rtol=0, atol=1e-12)
    return dict(errors=v.tolist(), reduction=dict(zip(NAMES, terms.tolist(), strict=True)))


def trace(site, state, params, days, p, norm):
    import jax

    from . import rooted_model as model

    def step(old, day):
        new, (d, pred, photo) = model.advance(site, old, params, day, p, norm, trace=True)
        f = model.net.inlet(pred.end, old.humrel, old.qsurf)
        inputs = tr.CanopyInputs(
            f.humrel, f.qsurf, old.plant.lai, old.plant.veget, old.plant.vcmax, old.plant.temp_growth, d.inundation
        )
        return new, (d.obs, photo, inputs)

    return jax.lax.scan(step, model.begin(p, state), model.encode(p, norm, days))[1]


def monthly(gpp):
    matrix = np.zeros((len(gpp), 6))
    matrix[:, 0] = gpp
    return shared_score.periods(matrix)[0]


def scores(gaps, score):
    scale = score["scale"]["GPP"]
    verify(set(gaps) == set(score["trajectory"]) and "base" in gaps, "matched arms")
    absolute = np.stack([np.sqrt((a * a).mean(axis=1)) / scale for a in gaps.values()])
    response = np.stack(
        [np.sqrt(((a - gaps["base"]) ** 2).mean(axis=1)) / scale for k, a in gaps.items() if k != "base"]
    )
    for existing, values in (("trajectory", absolute), ("response", response)):
        np.testing.assert_allclose(values[:, 0], [row["GPP"] for row in score[existing].values()], atol=1e-8, rtol=0)
    return {k: decompose(values.mean(0)) for k, values in (("A_GPP", absolute), ("D_GPP", response))}


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    import jax

    from . import rooted_boundary

    review = args.pilot / "review" / "observation"
    raw = (review / "run.json").read_bytes()
    verify(
        sha(raw) == REVIEW == json.loads((review / "complete.json").read_bytes())["run"], "frozen development review"
    )
    old = json.loads(raw)["validation"]
    r = dict(**identity(args), review=REVIEW, groups=GROUPS, models={}, build={})
    src = ("canopy_readback", "long_transition", "shared_score", *old[MODELS[0]]["candidate"]["source"])
    r["source"] = scripts(src)
    roster = shared_data.roster(args.panel, "validation")
    args.output.mkdir(exist_ok=False, parents=True)
    cache = {}

    def call(key, fn, *arrays):
        values = jax.device_put(arrays)
        if key not in cache:
            cache[key], r["build"][key] = compile_checked(fn, *values)
        return jax.device_get(execute(cache[key], *values)[0])

    for name in MODELS:
        folder = args.shared if name == "roots_joint" else args.pilot
        p, norm, ck = rooted_boundary.load_fit(folder / "cohort" / name)
        saved = old[name]
        verify(saved["candidate"]["fit"] == ck and saved["roster"] == roster, "fixed checkpoint and development cohort")
        result = r["models"][name] = dict(fit=ck, sites={})
        for row in roster["rows"]:
            site = row["site"]
            ref = saved["sites"][site]
            if row["status"] != "admitted":
                result["sites"][site] = ref
                continue
            verify(ref["status"] == "ok", "strict development forecast")
            case = shared_data.load_case(args.panel, ident, r["physics"], row)
            table = case.site.exchange.parameters["lai_light"].laitab
            records, gaps = {}, {}
            for arm in row["arms"]:
                params, z = shared_data.reference(args.panel, row, case, arm)
                obs, photo, inputs = call("trace", trace, case.site, case.state, params, case.days, p, norm)
                expected = spatial_evidence.read_arrays(
                    folder / "validation" / name / site / (arm + ".npz"), ref["arms"][arm]["daily"], z["clock"]
                )
                np.testing.assert_allclose(obs, expected, atol=1e-8, rtol=0)
                np.testing.assert_array_equal(obs[:, 0] == 0, expected[:, 0] == 0)
                truth = tr.physical_inputs(z)
                daily, check = [], {}
                for bits in range(8):
                    y = call(
                        "condition", tr.condition, case.site, case.state.plant, case.days.air, inputs, truth, mask(bits)
                    )
                    daily.append(y.gpp.sum(1))
                    if bits in (0, 7):
                        check["physical" if bits else "original"] = dict(
                            gpp=y.gpp, gsmean=y.gsmean, active=y.assimilate
                        )
                control = tr.local_controls(dict(gpp=photo.gpp, gsmean=photo.gsmean, active=photo.assimilate), z, check)
                verify(all(a["gpp_passed"] for a in control.values()), "same-inlet control failed")
                y0 = z["obs"][:, 0]
                daily = np.stack(daily)
                np.testing.assert_allclose(daily[[0, 7]], np.stack([obs[:, 0], y0]), atol=1e-8, rtol=0)
                gaps[arm] = np.stack([monthly(y - y0) for y in daily])
                a = tr.optical_layers(inputs.lai, table)
                b = tr.optical_layers(truth.lai, table)
                mismatch = np.flatnonzero(a != b)
                records[arm] = dict(
                    control=control,
                    strict_max=float(np.abs(obs - expected).max()),
                    true_sum=float(y0.sum()),
                    predicted_sums=daily.sum(1).tolist(),
                    less=int((a < b).sum()),
                    more=int((a > b).sum()),
                    first_mismatch=int(mismatch[0] + 1) if len(mismatch) else None,
                    physical_zero=int((y0 == 0).sum()),
                    predicted_zero=int((obs[:, 0] == 0).sum()),
                )
            parts = scores(gaps, ref["score"])
            result["sites"][site] = dict(status="ok", arms=records, **parts)
            print(name, site, parts["D_GPP"]["reduction"], flush=True)
        valid = [s for s in result["sites"].values() if s["status"] == "ok"]
        verify(len(valid) == 7 and len(result["sites"]) == 8, "development denominator")
        result["mean"] = {
            key: decompose(np.mean([s[key]["errors"] for s in valid], axis=0)) for key in ("A_GPP", "D_GPP")
        }
        write(args.output / "run.json", r)
    verify(scripts(src) == r["source"], "sources changed")
    r.update(cpu_s=process_time() - c, wall_s=perf_counter() - t, peak_mib=proc.memory_info().peak_wset / 2**20)
    write(args.output / "run.json", r)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "panel", "shared", "pilot", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    run(cli.parse_args())

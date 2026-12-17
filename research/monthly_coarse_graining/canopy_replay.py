"""Sensitivity of the original C3 calculation to the pilot canopy on a captured day."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba.diffuco import DiffucoLAILightTable, diffuco_trans_co2_c3_pft_explicit

from .audit_v6 import SITES, digest, require, write_csv
from .feedback import canopy, feedback_day, load_pair


def replay(frames):
    def stack(key):
        return {k: jnp.asarray([r[key][k] for r in frames]) for k in frames[0][key]}

    inputs = stack("c3_inputs")
    table = DiffucoLAILightTable(**stack("lai_light"))
    cover = jnp.asarray([r["veget_cov_max"] for r in frames])

    def step(kwargs, layers, lai, vc):
        args = dict(kwargs, lai=lai[None], vcmax=vc[None])
        result = diffuco_trans_co2_c3_pft_explicit(**args, lai_light=layers)
        return result.output.gpp[0, 0]

    def gpp(pair):
        grid = jax.vmap(step, in_axes=(0, 0, None, None))(inputs, table, *pair)
        return grid / cover

    return gpp


def run(root, archive, output):
    jax.config.update("jax_enable_x64", True)
    require(jax.default_backend() == "cpu", "CPU only")
    path = root / "outputs/reviews/main-physics-20261211/vcmax25-gradients/capture-02/day2-actual.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    frames = record["steps"]
    require(record["site"] == SITES[2] and int(record["year"]) == 1963 and record["pft"] == 14, "case")
    require([r["istp"] for r in frames] == list(range(35089, 35137)), "48 steps")
    _, w, v = load_pair(root, archive, "ordinary")
    # Supply only day 1 initial stocks and drivers, then evaluate day 2 C3.
    first, _ = feedback_day(jnp.asarray(w.states[0]), jnp.asarray(w.forcing[0]), w.params)
    nominal = canopy(first, v)
    for row in frames:
        np.testing.assert_allclose([row["c3_inputs"][k][0] for k in ("lai", "vcmax")], nominal, rtol=0, atol=1e-11)
    gpp = replay(frames)
    calc = jax.jit(gpp)
    base = calc(nominal)
    np.testing.assert_allclose(base, [r["pft14_area_gpp"] for r in frames], rtol=0, atol=1e-12)
    np.testing.assert_allclose(base.sum(), w.forcing[1, 0], rtol=0, atol=1e-11)

    # Variation of canopy state at fixed air, soil, interception, conductance inputs and cover.
    def total(z):
        return gpp(z).sum()

    jac = jax.jit(jax.jacfwd(total))(nominal)
    require(np.isfinite(jac).all(), "GPP derivative")
    rows = []
    for i, name in enumerate(("entry_lai", "effective_vcmax")):
        for h in (0.01, 0.001, 0.0001, 0.00001):
            dx = nominal[i] * h
            plus = calc(nominal.at[i].add(dx)).sum()
            minus = calc(nominal.at[i].add(-dx)).sum()
            fd = (plus - minus) / (2 * dx)
            rows.append(
                dict(
                    field=name,
                    base=nominal[i],
                    relative_step=h,
                    base_gpp=base.sum(),
                    plus=plus,
                    minus=minus,
                    tangent=jac[i],
                    central=fd,
                    error=fd - jac[i],
                    elasticity=jac[i] * nominal[i] / base.sum(),
                )
            )
    # The original C3 kernel selects layers with laitab <= LAI. Isolate the two nearest boundaries.
    levels = np.asarray(frames[0]["lai_light"]["laitab"])
    for frame in frames:
        np.testing.assert_array_equal(levels, frame["lai_light"]["laitab"])
    lower = levels[levels < float(nominal[0])][-1]
    upper = levels[levels > float(nominal[0])][0]
    changes = []
    for lai in (
        lower - 1e-7,
        lower,
        lower + 1e-7,
        float(nominal[0]),
        upper - 1e-7,
        upper,
        upper + 1e-7,
        float(nominal[0]) * 1.05,
    ):
        change = calc(nominal.at[0].set(lai)).sum()
        changes.append(
            dict(lai=lai, relative_lai=lai / nominal[0] - 1, gpp=change, relative_gpp=change / base.sum() - 1)
        )
    # A feasible one-sided transfer at fixed cohort fractions.
    changed = first.at[0].multiply(0.99).at[7].add(first[0] * 0.01)
    np.testing.assert_allclose(changed[:12].sum(), first[:12].sum(), rtol=0, atol=1e-12)
    after = calc(canopy(changed, v)).sum()
    ref = jnp.asarray(w.forcing[1])
    paths = []
    for name, state, amount in [
        ("base", first, base.sum()),
        ("fixed_gpp", changed, base.sum()),
        ("coupled", changed, after),
    ]:
        end, b = feedback_day(state, ref.at[0].set(amount), w.params)
        paths.append(
            dict(
                case=name,
                gpp=amount,
                npp=b.npp,
                maintenance=b.maintenance,
                leaf=end[0],
                next_vcmax=canopy(end, v)[1],
                sha256=digest(raw),
            )
        )
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "gpp.csv", rows)
    write_csv(output / "transfer.csv", paths)
    write_csv(output / "layers.csv", changes)
    print(rows[-1], paths[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "archive", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.archive, args.output)

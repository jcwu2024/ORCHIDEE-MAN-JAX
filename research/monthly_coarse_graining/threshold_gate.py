"""Screen an initial-state rule for paying for six extra physical days at site 109."""

import json
import time
from pathlib import Path

from .delivery_capture import SLOW, sha, verify
from .memory_swap import D, H, weights
from .paired_cost import pin
from .threshold_events import manifest, mask, parser, segment, start
from .threshold_panel import compare, heat_start


def eligible(initial):
    """A partially depleted support can still lose a node."""
    return 1 < int(initial).bit_count() < 10


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import EDGES, SITES, write_csv
    from .canopy_cost import capture, prepare
    from .causal_data import from_v6, prepare_year
    from .causal_water import Soil, Start, column
    from .exchange import advance_month
    from .threshold_energy import calibrate
    from .water_interface import archive_manifest

    heat, cal = calibrate(args)
    raw = (args.panel / "run.json").read_bytes()
    ref = json.loads(raw)
    frames, _, _, _, source = capture(args.root)
    verify(source == ref["template"] and jax.config.x64_enabled and jax.default_backend() == "cpu", "template")
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    rows = archive_manifest(args.root, args.archive)["shards"]
    years = sorted(
        r["year"]
        for r in rows
        if r["landpoint_id"] == SITES[1]
        and r["spatial_split"] == r["temporal_split"] == "train"
        and 1963 <= r["year"] < 2002
    )
    survey = []
    cases = []
    fn = None
    extras = 0
    for year in years:
        x, dz, zz, row, _, d, get = prepare_year(args, 1, year)
        initial = int(mask(d["nroot"][1]))
        prior = year in range(1967, 2002, 5)
        include = eligible(initial) and (prior or extras < 5)
        survey.append(
            dict(
                year=year,
                known=int(prior),
                mask=initial,
                eligible=int(eligible(initial)),
                run=int(include),
                shard=row["shard_sha256"],
            )
        )
        if not include:
            continue
        extras += int(not prior)
        print(year, initial, flush=True)
        _, _, _, s, p, gas, _, mc, entry = from_v6(args, 1, year)
        verify(entry["shard"] == row["shard_sha256"], "shard")
        if fn is None:
            fixed = dz, zz
            fn = jax.jit(advance_month(column(dz, zz, with_tile=True), template, dz, weights(dz), heat_balance=True))
        np.testing.assert_array_equal((dz, zz), fixed)
        for day in (1, 7):

            def field(k):
                return float(get(D + "." + k)[day].ravel()[-1])

            stock = np.concatenate([d[k][day].ravel() for k in ("biomass", "age", "leaf_age", "leaf_frac")])
            soil = Soil(mc[day], d["nroot"][day], get(H + ".us")[day, 0, 1, 3])
            restart = Start(
                soil,
                stock,
                d["moiavail_week"][day],
                get(SLOW + ".t2m_month")[day, 0] - 273.15,
                get(SLOW + ".assim_param")[day, 0, 1, 0],
                field("qsurf"),
            )
            if day == 1:
                for a, b in zip(jax.tree.leaves(s), jax.tree.leaves(restart), strict=True):
                    np.testing.assert_array_equal(a, b)
            state, met = start(restart, field, x, day)
            state, coeff = heat_start(state, field, heat)
            cpu = time.process_time()
            out = []
            for a, b in zip(EDGES[:-1], EDGES[1:], strict=True):
                state, y = segment(fn, state, p, gas, coeff, met, max(day, a), b)
                out.append(y)
            result = compare(
                np.concatenate(out),
                day,
                np.column_stack([d["GPP"], d["NPP"]]),
                (d["AGB"][-1], d["BGB"][-1]),
                mask(d["nroot"][1:]),
                mc[1:] @ weights(dz),
            )
            cases.append(dict(year=year, day=day, known=int(prior), cpu=time.process_time() - cpu, **result))
            print(year, day, round(result["monthly_pct"], 3), result["mask_days"], flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "screen.csv", survey)
    write_csv(args.output / "cases.csv", cases)
    manifest(
        args,
        proc,
        tic,
        panel=sha(raw),
        calibration=cal,
        template=source,
        energy=sha(Path(__file__).with_name("threshold_energy.py").read_bytes()),
    )


if __name__ == "__main__":
    run(parser(__doc__).parse_args())

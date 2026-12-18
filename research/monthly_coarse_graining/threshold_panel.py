"""Common-window comparison of physical prefixes and autonomous exchange schemes."""

import json
import pickle
import time
from pathlib import Path

from .delivery_capture import sha, verify
from .memory_swap import D, weights
from .paired_cost import pin
from .threshold_events import inputs, manifest, mask, packet, parser, segment, start


def compare(y, day, flux, biomass, root, storage):
    """Match the historical D2-365 score. The physical prefix has zero error."""
    import numpy as np

    from .audit_v6 import EDGES

    verify(flux.shape == (365, 2) and y.shape == (365 - day, 23) and 1 <= day < 365, "score window")
    err = np.zeros_like(flux, dtype=float)
    err[day:] = y[:, [0, 5]] - flux[day:]
    monthly = np.add.reduceat(err, EDGES[:-1], axis=0)
    totals = abs(monthly).sum(0)
    wt = np.zeros(365)
    wt[day:] = y[:, 6] - storage[day:]
    return dict(
        monthly_pct=100 * totals[0] / flux[1:, 0].sum(),
        annual_gpp_delta=monthly[:, 0].sum(),
        annual_npp_delta=monthly[:, 1].sum(),
        npp_abs=totals[1],
        mask_days=int((mask(y[:, 12:]) != root[day:]).sum()),
        zero_days=int(((y[:, 0] == 0) != (flux[day:, 0] == 0)).sum()),
        water_mae=abs(wt[EDGES[1:] - 1]).mean(),
        min_store=y[:, 9].min(),
        agb_error=y[-1, 10] - biomass[0],
        bgb_error=y[-1, 11] - biomass[1],
        c_res=abs(y[:, 7]).max(),
        w_res=abs(y[:, 8]).max(),
        mask15=mask(y[14 - day, 12:]) if day < 15 else root[14],
    )


def first_single(masks):
    for day, m in enumerate(masks, 1):
        if int(m).bit_count() == 1:
            return day
    return 0


def heat_start(state, field, heat):
    import numpy as np

    rough = np.array([field(k) for k in ("z0m", "z0h", "roughheight")])
    return (*state[:2], field("temp_sol")), (rough, heat)


def run(args):
    tic = time.perf_counter()
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from .audit_v6 import EDGES, write_csv
    from .canopy_cost import capture, prepare
    from .causal_data import from_v6, prepare_year
    from .causal_water import column
    from .exchange import advance_month
    from .threshold_energy import calibrate

    heat, cal = calibrate(args)
    print(cal, flush=True)
    cases = []

    def forecast(fn, state, day, x, p, gas, c):
        out = []
        cpu = time.process_time()
        for i, j in zip(EDGES[:-1], EDGES[1:], strict=True):
            if j <= day:
                continue
            state, y = segment(fn, state, p, gas, c, x, max(day, i), j)
            out.append(y)
        return np.concatenate(out), time.process_time() - cpu

    def compiler(dz, zz, template, thermal):
        return jax.jit(advance_month(column(dz, zz, with_tile=True), template, dz, weights(dz), heat_balance=thermal))

    if args.archive_panel:
        raw = (args.panel / "run.json").read_bytes()
        ref = json.loads(raw)
        frames, _, _, _, source = capture(args.root)
        verify(source == ref["template"] and jax.config.x64_enabled and jax.default_backend() == "cpu", "template")
        template = jax.tree.map(lambda a: a[0], prepare(frames))
        audit = dict(panel=sha(raw), template=source, entries=[])
        fn = None
        for i in (1, 2):
            for year in reversed(range(1967, 2003, 5)):
                x, dz, zz, s, p, gas, d, mc, entry = from_v6(args, i, year)
                verify(entry in ref["inputs"], "panel")
                audit["entries"].append(entry)
                if fn is None:
                    fn = compiler(dz, zz, template, True)
                    fixed = dz, zz
                np.testing.assert_array_equal((dz, zz), fixed)
                *_, get = prepare_year(args, i, year)

                def field(k):
                    return float(get(D + "." + k)[1].ravel()[-1])

                state, met = start(s, field, x, 1)
                state, coeff = heat_start(state, field, heat)
                y, cpu = forecast(fn, state, 1, met, p, gas, coeff)
                root = mask(d["nroot"][1:])
                result = compare(
                    y,
                    1,
                    np.column_stack([d["GPP"], d["NPP"]]),
                    (d["AGB"][-1], d["BGB"][-1]),
                    root,
                    mc[1:] @ weights(dz),
                )
                cases.append(dict(site=entry["site"], year=year, single=first_single(root), cpu=cpu, **result))
                print(i, year, round(result["monthly_pct"], 3), result["mask_days"], round(cpu, 3), flush=True)
    else:
        (x, dz, zz, p, gas, template, coeff), _, (rows, f, info), audit = inputs(args, 365)
        flux = np.array([[r["GPP"], r["NPP"]] for r in rows])
        biomass = rows[-1]["AGB"], rows[-1]["BGB"]
        root = np.array([r["mask"] for r in rows])
        storage = f["liquid"][:, -1] @ weights(dz)
        dest = args.capture / "recorded"
        meta = info["recorded"]
        with np.load(dest / "frames_15.npz") as early:
            verify(sha((dest / "frames_15.npz").read_bytes()) == meta["frames"]["15"], "early")
            for k in f:
                np.testing.assert_array_equal(early[k], f[k][:15])
        audit.update(
            single=first_single(root),
            ledger=meta["ledger"],
            gpp=float(flux[1:, 0].sum()),
            npp=float(flux[1:, 1].sum()),
            biomass=biomass,
        )
        daily = {}
        for thermal in (False, True):
            fn = compiler(dz, zz, template, thermal)
            for day in (1, 5, 6, 7, 15, 31) if not thermal else (1, 7, 15):
                state, met = packet(dest, day, rows[day - 1], x, meta)
                c = coeff
                if thermal:
                    fields = pickle.loads((dest / f"d{day}.pkl").read_bytes()).fields_by_component[D]

                    def field(k):
                        return float(np.asarray(fields[k]).ravel()[-1])

                    state, c = heat_start(state, field, heat)
                if day == 1:
                    segment(fn, state, p, gas, c, met, 1, 2)
                y, cpu = forecast(fn, state, day, met, p, gas, c)
                result = compare(y, day, flux, biomass, root, storage)
                name = ("heat" if thermal else "exchange") + str(day)
                if name == "exchange1":
                    np.testing.assert_allclose(result["monthly_pct"], 76.23108114608978, atol=1e-5, rtol=0)
                daily[name] = y
                cases.append(dict(mode=name, day=day, cpu=cpu, **result))
                print(name, round(result["monthly_pct"], 4), result["mask_days"], round(cpu, 3), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "cases.csv", cases)
    if not args.archive_panel:
        np.savez_compressed(args.output / "daily.npz", **daily)
    manifest(
        args,
        proc,
        tic,
        calibration=cal,
        energy=sha(Path(__file__).with_name("threshold_energy.py").read_bytes()),
        **audit,
    )


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--archive-panel", action="store_true")
    run(cli.parse_args())

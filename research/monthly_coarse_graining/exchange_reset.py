"""Post-hoc day-15 intervention at the largest error in the 109 panel."""

import argparse
import json
import sys
import time
from pathlib import Path

from .paired_cost import pin


def run(args):
    proc = pin(args.cpu)
    import jax
    import numpy as np

    from jax_orchidee.sechiba import enerbil as en

    from .audit_v6 import EDGES, write_csv
    from .canopy_cost import capture, prepare
    from .causal_compare import read
    from .causal_data import from_v6, prepare_year
    from .causal_water import Soil, column, support
    from .delivery_capture import sha, verify
    from .exchange import Air, advance_month, wind_at_2m
    from .memory_swap import D, H, weights

    tic = time.perf_counter()
    raw = (args.panel / "run.json").read_bytes()
    ref = json.loads(raw)
    coeff = tuple(map(np.array, ref["coeff"]["59"]))
    x, dz, zz, s, p, gas, d, mc, entry = from_v6(args, 1, 2002)
    frames, _, _, _, source = capture(args.root)
    verify(
        jax.default_backend() == "cpu"
        and jax.config.x64_enabled
        and entry in ref["inputs"]
        and source == ref["template"],
        "inputs",
    )
    template = jax.tree.map(lambda a: a[0], prepare(frames))
    w = weights(dz)
    month = jax.jit(advance_month(column(dz, zz, with_tile=True), template, dz, w))
    *_, get = prepare_year(args, 1, 2002)

    def field(k):
        return float(get(D + "." + k)[1].ravel()[-1])

    air = Air(field("qsintveg"), field("rstruct"), field("evap_bare_lim"), s.humidity)
    sat = float(en.qsat_moisture_qsatcalc(np.array([field("temp_sol")]), np.array([x[1, 0, 1]]))[0])
    x[:, :, 5] = wind_at_2m(x[:, :, 5], field("z0m"))
    actual = (d["nroot"][2:] > 0) @ (2 ** np.arange(11))

    def advance(state, a, b):
        buf = np.zeros((31, 48, 14))
        buf[: b - a, :, :9] = x[a:b]
        out, y = jax.device_get(month(state, p, gas, coeff, buf, int(b - a), np.zeros(6)))
        verify(np.isfinite(y).all() and abs(y[:, 7:9]).max() < 1e-8, "within segment")
        return out, y[: b - a]

    state, first = advance((s, air, sat), 1, 15)
    old = state[0].soil
    new = Soil(mc[15], d["nroot"][15], get(H + ".us")[15, 0, 1, 3])
    rows = []
    dates = [15, *EDGES[1:].tolist()]
    for label, soil in (
        ("free", old),
        ("water", support(new.mc, old.roots, dz, False)[0]),
        ("roots", support(old.mc, new.roots, dz, False)[0]),
        ("both", new),
    ):
        current = (state[0]._replace(soil=soil), *state[1:])
        sequence = [first]
        for a, b in zip(dates[:-1], dates[1:], strict=True):
            current, y = advance(current, a, b)
            sequence.append(y)
        y = np.concatenate(sequence)
        diff = y[:, 0] - d["GPP"][1:]
        mask = (y[:, 12:] > 0) @ (2 ** np.arange(11))
        result = dict(
            mode=label,
            gpp=y[:, 0].sum(),
            target=d["GPP"][1:].sum(),
            monthly_pct=100 * abs(np.add.reduceat(diff, np.maximum(EDGES[:-1] - 1, 0))).sum() / d["GPP"][1:].sum(),
            mask_days=int((mask != actual).sum()),
            first=int(np.flatnonzero(mask != actual)[0] + 2),
            zero_days=int(((y[:, 0] == 0) != (d["GPP"][1:] == 0)).sum()),
            mask_before=mask[13],
            mask_after=int((np.array(soil.roots) > 0) @ (2 ** np.arange(11))),
            true_mask=actual[13],
            storage_delta=w @ (soil.mc - old.mc),
            agb_error=y[-1, 10] - d["AGB"][-1],
        )
        if label == "free":
            (match,) = [
                r
                for r in read(args.panel / "cases.csv")
                if r["site"] == entry["site"] and r["year"] == "2002" and r["cal"] == "59"
            ]
            for key in ("monthly_pct", "mask_days", "zero_days", "agb_error"):
                np.testing.assert_allclose(result[key], float(match[key]), atol=1e-9, rtol=0)
        rows.append(result)
        print(label, result["monthly_pct"], result["mask_days"], flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "cases.csv", rows)
    meta = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        panel=sha(raw),
        entry=entry,
        python=sys.executable,
        jax=jax.__version__,
        cpu_s=time.process_time(),
        seconds=time.perf_counter() - tic,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "panel", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())

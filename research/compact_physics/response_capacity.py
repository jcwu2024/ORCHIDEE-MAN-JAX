"""Explain the direct water term of an observed, unfrozen year-end heat-capacity mismatch.

Only re-read the authenticated 249 VCMAX25 minus run. No time stepping,
retuning, counterfactual state injection or admission decision.
"""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from jax_orchidee.sechiba import thermosoil as th
from research.monthly_coarse_graining import bridge_cold_run as cold
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_native as native_model
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, native_check, phase_long, phase_pair, phase_window, transition, unified
from . import native_response as arm
from .evidence import audit

CAPACITY = "column.fast.thermal.pcapa_en"
BAND = th.ZERO_CELSIUS + th.FR_DT / 2


def water_term(first, second):
    """In the warm non-LAIdev branch the identical soil term cancels (thermosoil.f90:2714,2731–2740)."""
    for row in (first, second):
        verify(
            row["capacity"].shape == (32, 2)
            and row["layer"].shape == (32,)
            and row["mc"].shape == (11,)
            and row["temperature"].shape == (32, 2)
            and (row["temperature"] > BAND).all()
            and all(np.isfinite(v).all() for v in row.values()),
            "warm finite terminal state only",
        )
        np.testing.assert_array_equal(row["layer"][11:], row["mc"][-1])
    limit = 1e-8 + 1e-10 * np.abs(first["capacity"])
    gap = second["capacity"] - first["capacity"]
    estimated = th.WATER_CAPA * (second["layer"] - first["layer"])
    return dict(
        peak=float(abs(gap).max()),
        min_K=[float(v["temperature"].min()) for v in (first, second)],
        bottom_delta=float(second["mc"][-1] - first["mc"][-1]),
        water_peak=float(abs(estimated).max()),
        residual=float(abs(gap - estimated[:, None]).max()),
        excess=[
            dict(
                level=int(i + 1),
                slot=(1, 14)[j],
                delta=float(gap[i, j]),
                water=float(estimated[i]),
                limit=float(limit[i, j]),
            )
            for i, j in np.argwhere(abs(gap) > limit)
        ],
    )


def layers(site, fields):
    """Use the same active tile, aggregate and THERMOSOIL vertical interpolation as the port."""
    mc = fields["column.fast.soil.soil.mc"]
    liq = fields["liquid"]
    verify(not fields["frozen"].any() and not np.any(site.snow["snowdz"]), "requires unfrozen, snow-free water")
    np.testing.assert_array_equal(mc, liq)
    roots = fields["column.fast.soil.soil.roots"]
    h = site.heat
    _, _, source = transition.diagnostics(
        site, jnp.asarray(mc), jnp.asarray(liq), jnp.asarray(roots), jnp.asarray(False)
    )
    moisture = th.thermosoil_humlev(**source._asdict(), znt=h.znt, zlt=h.zlt, dz5=h.dz5, satsoil=False)
    return dict(
        mc=mc,
        layer=np.asarray(moisture.mc_layt)[0],
        temperature=fields["column.fast.thermal.ptn"][0],
        capacity=fields[CAPACITY][0],
    )


def run(args, record):
    case, _, _ = arm.prepare(args, record)
    folder, rejected = native_check.linked(args, args.candidate)
    verify(
        rejected["selected"] == "full_jax"
        and rejected["full"]
        and not rejected["trajectory_passed"]
        and rejected["identity"] == record["identity"]
        and not rejected["training_ready"],
        "failed complete pair required",
    )
    for k in ("domain.py", "transition.py", "phase_scan.py", "phase_long.py"):
        verify(rejected["sources"][k] == record["sources"][k], "changed physics")
    chain = SimpleNamespace(output=args.output, candidate=rejected["segments"][-1])
    sources, years, _, _ = arm.chain(chain, record, case)
    verify(record["segments"] == rejected["segments"], "intervention links")
    selected = unified.selected(folder, args.candidate[1])
    selected.check("full_jax", record["identity"])
    plain = rejected["runs"]["plain"]
    path = folder / "physical/plain"
    fields = phase_long.read(path, plain, "daily")
    days = cold.ledger(fields, plain["amount"])
    verify(audit.ten(selected.days, days) == rejected["daily"], "daily difference")
    site = pkg.rebuild(pkg.read_npz(case.paths["input"] / "initial.npz", case.weather["initial"]))["site"]
    record.update(
        response_run=args.candidate,
        first_clock=45 * 17520 + 1,
        last_clock=876000,
        through=2010,
        years={},
        water_capacity=th.WATER_CAPA,
        admitted=False,
    )
    for year in range(2006, 2011):
        y = str(year)
        r = rejected["annual"][y]
        verify(r["pin"] == years[y], "annual link")
        source = sources[y]
        packet = native_model.previous_state(source.parent, year, years[y], case.site)
        native = dict(**audit.packet_fields(packet), **phase_pair.profiles(packet))
        trial = phase_long.read(path, plain, y)
        a, b = layers(site, native), layers(site, trial)
        item = record["years"][y] = water_term(a, b)
        state = r["state"]
        verify(
            item["peak"] == state["absolute"][CAPACITY]
            and len(item["excess"]) == state["failed"].get(CAPACITY, {}).get("beyond", 0),
            "recorded capacity difference",
        )
        start = (year - 1961) * 365
        stop = start + 365
        part = (days - selected.days)[start:stop]
        balance = (
            part[:, 6]
            - (days[start - 1, 6] - selected.days[start - 1, 6])
            - np.cumsum(part[:, 1] - part[:, 8] - part[:, 9])
        )
        item.update(
            native={k: v.tolist() for k, v in a.items()},
            compact={k: v.tolist() for k, v in b.items()},
            phase_days=(1 + np.flatnonzero(fields["ledger.heat_min"][start:stop] <= BAND)).tolist(),
            excess_days=(1 + np.flatnonzero(abs(part[:, 6]) > 1e-8)).tolist(),
            live_open=float(days[start - 1, 6] - selected.days[start - 1, 6]),
            live_end=float(part[-1, 6]),
            npp=float(part[:, 1].sum()),
            mortality=float(part[:, 8].sum()),
            turnover=float(part[:, 9].sum()),
            max_balance_residual=float(np.max(abs(balance))),
        )
        print(year, len(item["excess"]), item["residual"], len(item["excess_days"]), flush=True)


if __name__ == "__main__":
    experiment.execute(run, sites=(phase_window.COLD,), cases=("vcmax25_minus",), candidate=True)

"""Actual masks d2..390 from D7C midnights. Do not attribute temporal changes to derivatives."""

import jax
import numpy as np

from research.monthly_coarse_graining import carbon_pilot as cp
from research.monthly_coarse_graining.delivery_capture import verify

from .. import eco_case, experiment
from . import inputs, readout


def checks(a):
    verify(np.max(abs(a["balance"])) < 1e-8 and np.max(a["shadow_error"]) < 1e-10, "shadow ledger")
    verify(all(np.isfinite(v).all() for v in a.values()), "nonfinite readout")


def events(a):
    """Each mask is derived only from consumed fields. See the report for distinctions at ties."""
    g = a["obs"][:, 0]
    cp0 = a["cohort"]
    return dict(
        wet=a["wet"] > 0,
        stress_clip=(a["wet"] > 0) & (a["amount"] >= 0.8),
        gate=a["gate"] > 0,
        root=a["roots"] > 0,
        active=a["active"],
        layers=a["calculate"],
        yin=a["limitation"],
        fallback=a["fallback"],
        valid_j=a["valid_j"],
        valid_vc=a["valid_vc"],
        vc_floor=a["vc_floor"],
        gs_floor=a["gs_floor"],
        vpd_low=a["vpd_low"],
        vpd_high=a["vpd_high"],
        half_negative=a["gpp"] < 0,
        sign=np.sign(g),
        cap=(g > 0) & (a["demand"] > 0.8 * g),
        clipped_coeff=~a["uncut"],
        credit=a["credit"] > 0,
        water=a["limit_w"] < a["limit_n"],
        low_water=a["week"] <= 0.1,
        low_nh=a["moisture"] <= 0.5,
        high_nt=a["nitrogen_temp"] >= 298.15,
        lai12=a["lai"] > 12.0,
        light_floor=a["lai"] >= 2 * np.log(10.0),
        foliage_low=a["share"][:, 0] == 0.975 * 0.2,
        foliage_high=a["share"][:, 0] == 0.975 * 0.5,
        signed_root=a["share"][:, 5] < 0,
        fresh=a["allocation"][:, 0] > 0,
        age_turn=a["age"] > 365.0,
        age_count=cp0 > cp.FLOOR,
        age_mix=(cp0[:, :-1] / (730.0 / 4)) > cp.FLOOR,
    )


def summarize(a):
    masks = events(a)
    masks["yin"] = masks["yin"] == 1
    masks["sign"] = masks["sign"] == 0
    stats = {}
    for k, v in masks.items():
        hit = np.flatnonzero(v.reshape(len(v), -1).any(axis=1))
        stats[k] = dict(count=int(v.sum()), days=len(hit), first=int(hit[0] + 2) if len(hit) else None)
    stats.update(
        max_age=float(a["age"].max()),
        min_age365=float(abs(a["age"] - 365.0).min()),
        max_shadow=float(a["shadow_error"].max()),
        min_lai=float(a["lai"].min()),
        max_lai=float(a["lai"].max()),
    )
    return stats


def run(args, record):
    """Read masks from original functions with the original midnight at every step."""
    src = inputs.Frozen(args.root, record)
    invoke = eco_case.execute(record)
    p, norm = src.weights()
    record["sites"] = {}
    for s in inputs.SITES:
        case = src.case(s)
        data = inputs.load(args, record, s)
        states = inputs.restore(data, np.arange(1, inputs.N))
        days = inputs.portion(case.days, slice(1, None))
        a = jax.device_get(
            invoke("readout", readout.fixed, s, *eco_case.device(case.site, states, case.params, days, p, norm))
        )
        checks(a)
        pairs = {
            "obs": "daily.obs",
            "roots": "state.roots",
            "h": "h",
            "wet": "wet",
            "amount": "amount",
            "growth": "growth",
        }
        control = {k: eco_case.zero(a[k], data[t][1:]) for k, t in pairs.items()}
        control["gpp"] = eco_case.zero(a["gpp"], data["living_gpp"])
        np.testing.assert_array_equal(a["active"], data["living_active"])
        for k, t in pairs.items():
            np.testing.assert_allclose(a[k], data[t][1:], atol=1e-10, rtol=0)
        light = case.site.exchange.parameters["lai_light"].laitab
        record["sites"][s] = dict(control=control, laitab=light.tolist(), stats=summarize(a))
        print(s, control, flush=True)
        inputs.write(
            args.output,
            record,
            s,
            {k: v for k, v in a.items() if k not in ("amount", "wet", "h", "growth", "gpp", "roots", "obs")},
        )
    src.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True)

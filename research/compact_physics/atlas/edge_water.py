"""Re-evaluate only the last observed HYDROL call at each first cold rejection. No advance or restart."""

import numpy as np

from jax_orchidee.sechiba import hydrol
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_pairs as pairs
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import experiment, transition
from . import edge, source

PRIOR = ("edge-01", "b4709a00016fe4a9137595c77b007a68b20068053d1a159c4793140ba025e6ad")


def water_cases(temp, total, mcr, fraction):
    """Classify observed levels from hydrol_soil_froz 8399–8426, 8436–8456.

    In the transition range with positive column moisture, zero after correction
    at *all* layers implies x == 1 at every layer. No inversion of a nonzero fraction.
    """
    verify(
        temp.shape == total.shape == fraction.shape == (11,)
        and np.isfinite([temp, total, fraction]).all()
        and np.min(total) > 0
        and 0 <= np.min(fraction) <= np.max(fraction) <= 1,
        "invalid measured profiles",
    )
    band = (temp >= 272.15) & (temp < 274.15)
    linear = band & (total < mcr + 1e-8)
    ice = fraction > 0
    return dict(
        minimum_K=float(temp.min()),
        transition_layers=(np.flatnonzero(band) + 1).tolist(),
        below_band_layers=(np.flatnonzero(temp < 272.15) + 1).tolist(),
        linear_layers=(np.flatnonzero(linear) + 1).tolist(),
        thermo_layers=(np.flatnonzero(band & ~linear) + 1).tolist(),
        ice_layers=(np.flatnonzero(ice) + 1).tolist(),
        thermo_all_liquid=bool(band.any() and not (temp < 272.15).any() and not linear.any() and not ice.any()),
    )


def replay(site, data):
    """Use previous temperatures for both water evaluations. The heat step writes later."""
    verify(np.all(np.diff(data["clock"]) == 1) and len(data["clock"]) >= 2, "temperature lag")
    prior = np.stack([data[k][-2] for k in ("bare_temperature", "temperature")], axis=-1)[None]
    old, new = data["moisture"][-2:]
    mcr = hydrol.USDA_MCR[int(site.heat.njsc[0]) - 1]
    entering, temp = transition.entering(site, prior, old)
    liquid = hydrol.hydrol_mc_to_mcl(new, entering, mcr)[0]
    frozen = transition.refresh(site, temp, new)
    actual = dict(entering=np.asarray(entering), liquid=np.asarray(liquid), frozen=np.asarray(frozen))
    measured = {k: data[k][-1] for k in actual}
    score = pairs.state_score(measured, actual)
    verify(
        not score["beyond"] and all(np.array_equal(actual[k] > 0, measured[k] > 0) for k in ("entering", "frozen")),
        "changed ice or liquid",
    )
    t = np.asarray(temp)[0]
    return dict(
        state=score,
        residual_water=float(mcr),
        temperature=t.tolist(),
        previous_moisture=old.tolist(),
        moisture=new.tolist(),
        before=water_cases(t, old, mcr, measured["entering"]),
        after=water_cases(t, new, mcr, measured["frozen"]),
    )


def run(args, record):
    db = source.Snapshot(args.root, record)
    plan = edge.plan(args.root)
    home = args.root / source.OUT / PRIOR[0]
    old = store.sealed(home, PRIOR[1])[0]
    verify(
        old["plan"] == edge.PLAN
        and old["snapshot"] == source.PIN
        and old["sites"].keys() == plan["selection"].keys()
        and old["diagnostic"]
        and not old["usable_for_restart"]
        and old["physics"] == record["physics"]
        and old["runtime"] == record["runtime"]
        and old["sources"]["transition.py"] == record["sources"]["transition.py"],
        "cold experiment",
    )
    record.update(diagnostic=True, usable_for_restart=False, prior=list(PRIOR), sites={})
    for s, r in old["sites"].items():
        verify(s in db.failed and r["source"] == plan["selection"][s], "boundary sample")
        origin = source.Input(db, s)
        data = pkg.read_npz(home / (s + ".npz"), r["observations"])
        verify(
            origin.identity == r["identity"]
            and origin.pins["input"] == r["source"]["input"]
            and data["clock"][-1] == r["clock"] == r["source"]["clock"]
            and not r["control"]["bits_different"],
            "unverified inlet",
        )
        result = replay(origin.start["site"], data)
        record["sites"][s] = dict(clock=r["clock"], usda=origin.weather["njsc"], **result)
        print(s, r["clock"], result["before"], result["after"], flush=True)
    db.finish()


if __name__ == "__main__":
    experiment.execute(run)

"""Direct D6 transfer diagnostic. Only original drivers and a self-checked full-physics target."""

import io
import json

import numpy as np

from . import bridge_cold_audit as audit
from . import expand_plan as plan
from . import hybrid_run, multisoil_native
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import teacher50_store as store
from .delivery_capture import sha, verify

YEARS = tuple(map(str, store.YEARS))
PROTOCOL = "cd42cb1d095522b8de3b6b03a5f061fa96e29cff5d684c68860fabbaadb0ab0c"


def candidate(pair):
    return (
        pair["full"]
        and pair["through"] == 2010
        and not pair["passed"]
        and not pair["native_match"]
        and pair["trace_and_regression"]
        and bool(pair["invalid_years"])
        and tuple(pair["annual"]) == YEARS
        and pair["daily"]["days"] == 18250
        and all(pair["origin"][key]["beyond"] == 0 for key in ("step1", "day1"))
    )


def native_series(folder, native, weather):
    verify(native["last_clock"] == 876000 and tuple(native["years"]) == YEARS, "native clock")
    verify(native["paper"] == weather["paper"] and native["runtime"] == weather["runtime"], "matched drivers")
    verify(native["source"] == common.scripts(multisoil_native.SOURCES), "physical run sources")
    chunks = []
    for i, y in enumerate(YEARS):
        annual = json.loads(audit.checked(folder / y / "year.json", native["years"][y]))
        values = np.load(io.BytesIO(audit.checked(folder / y / "days.npy", annual["daily"])), allow_pickle=False)
        verify(
            annual["site"] == native["site"]
            and annual["year"] == int(y)
            and annual["njsc"] == weather["njsc"]
            and annual["deck_sha256"] == weather["paper"]["deck"]
            and annual["parameters"] == weather["paper"]["parameter_readback"]
            and annual["arjv"] == weather["paper"]["arjv"]
            and annual["before"] == annual["after"] == weather["effective"]
            and all(annual[k] == weather["years"][i][k] for k in ("year", "co2", "forcing_sha256", "first_forcing"))
            and annual["initial_clock"] == 17520 * i
            and annual["last_clock"] == 17520 * (i + 1)
            and annual["fields"] == list(hybrid_run.FIELDS)
            and values.shape == (365, 10),
            "native daily record",
        )
        if not i:
            verify(annual["initial"] == annual["cold"]["initial_carbon"] == 0, "native cold origin")
        else:
            np.testing.assert_allclose(annual["initial"], chunks[-1][-1, 6], rtol=0, atol=1e-10)
        verify(all(annual[k] == v for k, v in hybrid_run.audit(values, annual["initial"]).items()), "annual budget")
        chunks.append(values)
    series = np.concatenate(chunks)
    np.testing.assert_allclose(series[0, 7], weather["seed_gC"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(series[1:, 7], 0)
    hybrid_run.audit(series, 0.0)
    return series


def reference(root, site, pair_name):
    from .bridge_origin_data import Case

    verify(common.CAMPAIGN == plan.NAME and common.scope(site) == plan.SITES[site], "D6 only")
    verify(sha((common.HERE / "EXPAND_DIRECT.md").read_bytes()) == PROTOCOL, "supplement protocol")
    verify(pair_name in ("pairs-01", "pairs-02"), "comparison name")
    parent = common.station(root, site)
    q, qp = common.verified(parent / pair_name, site, "pairs")
    verify(candidate(q), "not an eligible supplemental comparison")
    weather, wp = common.verified(parent / "input-01", site, "input", q["inputs"])
    full, fp = common.verified(parent / "native-01", site, "native", q["native"])
    verify(
        weather["source"] == common.scripts(inputs.SOURCES)
        and weather["paper"] == common.paper(root, site)[0]
        and q["source"] == common.scripts(q["source"])
        and q["runtime"] == weather["runtime"]
        and all(q["annual"][k]["pin"] == full["years"][k] for k in YEARS),
        "matched source and inputs",
    )
    start, days, _, _ = inputs.load(parent / "input-01", site, digest=wp)
    case = Case(**start, days=days)
    target = native_series(parent / "native-01", full, weather)
    verify(hybrid_run.audit(target, 0.0) == q["native_carbon"], "unmatched daily reference")
    np.testing.assert_array_equal(target[364::365, 2:4], [q["annual"][k]["native"] for k in YEARS])
    verify(len(case.days.end_clock) == len(target) and int(case.days.end_clock[-1]) == 876000, "unmatched horizon")
    verify(float(case.seed[:12].sum()) == weather["seed_gC"], "cohort mass")
    return (
        case,
        target[:, :6].copy(),
        target[364::365, 2:4].copy(),
        dict(
            pins=dict(pairs=qp, inputs=wp, native=fp),
            pair=pair_name,
            njsc=weather["njsc"],
            initial=weather["initial"],
            params=case.params.tolist(),
            supplement=PROTOCOL,
            exposure="old_training" if weather["njsc"] == 2 else "new_sites_in_training_blocks",
            training_authorized=False,
            target="native",
        ),
    )

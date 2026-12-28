"""Read-only receipts for the 1961-62 panel. A rejected 267 is an expected negative control."""

import json

from research.monthly_coarse_graining.delivery_capture import verify

from .. import phase_long
from . import match, observe, panel, portable, remote, resume

CODE = "63b08f7774d9be5d4fe82b1560d42049c13e3909"
SCRIPT = "219a81088be37f89e10fc2e7650e4c0818bd88f9b6cf505d9062627f31e51706"
EVIDENCE = "9cc6acc3984ea641d997210535cab42f95914bc5d30e05f7ff0f19cb99467043"
JOB = "17763127"
REPORTS = {
    "103.0-095.0": "a782b021753d6dd2d1568215bea7f81ebed2b4ce54af4ad3e2ef3fc2a7db3011",
    "259.0-101.0": "7ae92ce602c9f8a6133728ed265cb9af955e6684c25a440246893d4832bad7fa",
    "267.0-109.0": "4f20001932b296de96ffd34a460836ec30afe39e96dd165ad7494696b03cbc6c",
}


def inspect(out, kit, *, reread):
    """Re-enter the completed transaction read-only. No work callback or lock."""
    m = panel.payload(kit)
    data = kit / "data"
    prior = json.loads(portable.decode(out / "diagnostic.json", EVIDENCE))
    binding = {
        k: prior[k]
        for k in (
            "scope",
            "code",
            "script",
            "plan",
            "env",
            "prior",
            "comparison",
            "inspection",
            "original_ready",
            "release",
        )
    }
    verify(
        binding["code"] == CODE
        and binding["script"] == SCRIPT
        and not binding["release"]
        and not binding["original_ready"]
        and binding["scope"] == panel.SCOPE,
        "wrong protocol",
    )
    panel.confirm(out, binding, prior["resources"], EVIDENCE)
    code = portable.codec(data)
    rows = {}
    for site, pin in REPORTS.items():
        identity = dict(**binding, site=site, evidence=EVIDENCE, input=m["sites"][site])
        found = resume.unchanged(out / "sites" / site, identity)
        verify(found is not None and found[1] == pin, "missing or changed study " + site)
        path, _, r = found
        home = path / "result"
        expected = "missing_independent_reference" if site == panel.TRIO[-1] else "prefix_passed"
        verify(
            r["job"] == JOB
            and not r["release"]
            and panel.prefix_checks(r) == r["result"] == expected
            and r["site"] == site
            and r["phase"] == "checked"
            and r["pins"] == m["sites"][site]["pins"],
            "unexpected study outcome",
        )
        remote.verify_prefix(home, r, code)
        case = portable.Packet(data, m, site)
        if reread:
            pair = match.pair(home, r, case)
            verify(resume.dump(pair) == resume.dump(r["pair"]), "different prefix comparison " + site)
        supply = r["runs"]["supply"]
        extra = supply["observed"]
        block = phase_long.read(home / "labels", r["runs"]["labels"], "labels-1962")
        sums = {}
        for year in (1961, 1962):
            year_id = str(year)
            d = phase_long.read(home / "supply", supply, "flux-" + year_id)
            start = 365 * (year - 1961)
            sums[year_id] = observe.side(d, {k: block[k][start : start + 365] for k in ("clock", "transpir")})
            if reread:
                verify(sums[year_id] == extra[year_id]["readback"], "changed annual side")
            verify(
                d["rootsink"].shape == (365, 48, 11) and d["transpot"].shape == (365, 48),
                "incorrect half-hour profiles",
            )
        rows[site] = dict(
            result=expected,
            report=pin,
            clock=r["last_clock"],
            release=False,
            daily=r["pair"].get("daily"),
            annual=r["pair"].get("annual"),
            checks=[r["control"]["values"], supply["unchanged"]["values"]],
            bits_different=[r["control"]["bits_different"], supply["unchanged"]["bits_different"]],
            recomputed=sums,
            days=r["reader"]["days"],
            values=r["reader"]["values"],
            signed=r["signed"]["negative_gpp"],
            closure=r["runs"]["labels"]["blocks"]["1962"]["closure"],
            fingerprints=r["reader"]["prefix"]["fingerprints"],
            supply={
                y: {
                    k: s[k]
                    for k in ("area_range", "transpir_mm", "readback", "grid_residual", "errors", "energy_factors")
                }
                for y, s in extra.items()
            },
            second_year_s=[r["runs"][key]["calls"][-1]["wall_s"] for key in ("plain", "labels", "supply")],
            timings={k: s["runtime"] for k, s in r["runs"].items()},
            total=r["total"],
            pair_time=r["pair_time"],
            readback=r["readback"],
            peak_mib=r["peak_mib"],
            files=len(r["manifest"]),
            stored_bytes=sum(v[0] for v in r["manifest"].values()),
        )
    return dict(job=JOB, diagnostic=EVIDENCE, sites=rows, integrated_steps=0, release=False, training_ready=False)

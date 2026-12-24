"""Re-read D5 teacher blocks against the compact control and the original D2 run."""

import numpy as np

from . import bridge_cold_audit as checks
from . import compact_package as pkg
from . import multisoil_common as common
from . import multisoil_input as inputs
from . import multisoil_labels as labels
from . import multisoil_physical as physical
from . import teacher50_run as blocks
from . import teacher50_store as store
from .delivery_capture import verify

SOURCES = (*labels.SOURCES, "bridge_cold_audit", "multisoil_control")
OLD_SITE = "021.0-111.0"
OLD_INPUT = "ca1ba0e80c97802ac67dc95145470ce940287296a1f9d8671b679849d04f44d7"
OLD_REPLAY = "da19d179f09d6884abe49af60183b32d690660143c9cfd4987d34e67453881d0"


def delta(ref, actual):
    """Count bitwise changes, numerical changes, discrete/zero errors and gate violations separately."""
    verify(ref and ref.keys() == actual.keys(), "field set")
    total = changed = bits = beyond = discrete = zeros = 0
    worst, peak = "", 0.0
    different = {}
    for k in ref:
        a, b = np.asarray(ref[k]), np.asarray(actual[k])
        verify(a.shape == b.shape and a.dtype == b.dtype and a.size > 0, ("schema", k))
        verify(np.isfinite(a).all() and np.isfinite(b).all(), ("nonfinite", k))
        total += a.size
        n = int((a != b).sum())
        if a.dtype.kind == "f":
            bits += int((np.signbit(a) != np.signbit(b))[a == b].sum())
        if n:
            d = abs(a.astype(float) - b.astype(float))
            maximum = float(d.max())
            different[k] = dict(n=n, max_abs=maximum)
            if maximum > peak:
                peak, worst = maximum, k
            beyond += int((d > 1e-8).sum())
            if a.dtype.kind != "f":
                discrete += n
        changed += n
        if k == "obs":
            zeros += int(((a[..., 0] == 0) != (b[..., 0] == 0)).sum())
    return dict(
        fields=len(ref),
        values=total,
        different=changed,
        bits_different=changed + bits,
        max_abs=peak,
        worst=worst,
        above_absolute=beyond,
        discrete=discrete,
        zero_days=zeros,
        passed=not (beyond or discrete or zeros),
        changed=different,
    )


def summary(records):
    verify(bool(records), "empty comparison")
    rows = list(records.values())
    totals = {
        k: sum(v[k] for v in rows)
        for k in ("values", "different", "bits_different", "above_absolute", "discrete", "zero_days")
    }
    k = max(records, key=lambda k: records[k]["max_abs"])
    return dict(
        **totals,
        max_abs=records[k]["max_abs"],
        worst=f"{k}/{records[k]['worst']}",
        passed=all(r["passed"] for r in rows),
    )


def old_inputs(root, site, current, report):
    verify(site == OLD_SITE, "legacy access restricted to the D2 control")
    path = root / common.roster.BASE / "teacher50_e5c0e4eb" / site
    before, _ = store.sealed(path / "input01", OLD_INPUT)
    replay, _ = store.sealed(path / "replay01", OLD_REPLAY)
    now, _ = common.verified(current, site, "input", report["inputs"])
    verify(
        before["physics"] == replay["physics"] == now["physics"]
        and before["runtime"]["source_sha256"] == replay["runtime"]["source_sha256"] == store.PACKAGE
        and replay["inputs"] == OLD_INPUT
        and before["site"] == replay["site"] == site
        and before["effective"] == now["effective"]
        and before["paper"]["deck"] == now["paper"]["deck"]
        and before["date0"] == now["date0"],
        "D2 identities",
    )
    changes = {}

    def compare(name, old, new):
        changes[name] = delta(pkg.read_npz(path / "input01" / name, old), pkg.read_npz(current / name, new))

    compare("initial.npz", before["initial"], now["initial"])
    for end in map(str, store.ENDS):
        for kind in ("raw", "half"):
            compare(f"{kind}-{end}.npz", before["blocks"][end][kind], now["blocks"][end][kind])
    report["legacy_input"] = dict(old=OLD_INPUT, replay=OLD_REPLAY, detail=changes, **summary(changes))
    verify(report["legacy_input"]["bits_different"] == 0, "D2 input regression")
    return path / "labels01/base", replay["blocks"]


def check(args, report):
    root = args.output.parent
    src, ctl, lab = (root / getattr(args, n) for n in ("inputs", "physical", "labels"))
    site = args.site
    start, _, _, digest = inputs.load(src, site, last=1965)
    r, pin, daily, states = physical.load(ctl, site, digest)
    teacher, token = common.verified(lab, site, "labels")
    verify(
        teacher["inputs"] == digest
        and teacher["controls"] == r["controls"]
        and teacher["materials"] == r["materials"]
        and teacher["paper"] == r["paper"],
        "label source",
    )
    report.update(inputs=digest, physical=pin, labels=token)
    verify(float(start["seed"][:12].sum()) == r["audit"]["amount"], "cohort")
    legacy = old_inputs(args.root, site, src, report) if site == OLD_SITE else None
    before, existing = start["column"], OLD_INPUT
    controls, previous, area = {}, {}, {}
    for end, meta, fields, state, first in labels.read(lab, teacher, start["params"]):
        key = str(end)
        checks_now = blocks.check_block(fields, before, state, first, start["seed"], meta)
        verify(checks_now == teacher["arms"]["base"][key]["checks"], "label closure replay")
        lo, hi = meta["before"] // 48, meta["after"] // 48
        ref = {k: a[lo:hi] for k, a in daily.items()}
        controls[key] = delta(ref, {k: fields[k] for k in ref})
        controls["end-" + key] = delta(states[key], pkg.flatten(dict(column=state)))
        if first is not None:
            controls["day1"] = delta(states["day1"], pkg.flatten(dict(column=first)))
        for j, year in enumerate(range(end - 4, end + 1)):
            frac = float(1 - fields["veget"][365 * j + 364])
            verify(1e-8 < frac <= 1, "bare fraction")
            area[str(year)] = frac
            np.testing.assert_allclose(
                checks.stocks(states[str(year)]), fields["obs"][365 * j + 364, 2:4], rtol=0, atol=1e-8
            )
        if legacy:
            old, pins = legacy
            folder = old / key
            record, token = store.sealed(folder, pins[key]["report"])
            h = record["header"]
            verify(
                h["link"]["site"] == site
                and h["link"]["arm"] == "base"
                and h["link"]["inputs"] == OLD_INPUT
                and h["previous"] == existing
                and h["link"]["params"] == meta["link"]["params"]
                and h["last"] == end,
                "legacy chain",
            )
            _, f, col, one = blocks.read_block(folder, h, expected=token)
            previous[key] = delta(f, fields)
            previous["end-" + key] = delta(pkg.flatten(dict(column=col)), pkg.flatten(dict(column=state)))
            if one is not None:
                previous["day1"] = delta(pkg.flatten(dict(column=one)), pkg.flatten(dict(column=first)))
            existing = token
        before = state
    report.update(area=area, trace=dict(detail=controls, **summary(controls)))
    if legacy:
        report["legacy"] = dict(detail=previous, **summary(previous))
    report["passed"] = bool(
        report["trace"]["bits_different"] == 0 and (not legacy or report["legacy"]["bits_different"] == 0)
    )
    print(site, "readout", summary(controls), "D2", summary(previous) if legacy else None, flush=True)


def options():
    p = common.parser(__doc__)
    for stage in ("inputs", "physical", "labels"):
        key = "input" if stage == "inputs" else stage
        p.add_argument("--" + stage, default=key + "-01", choices=[key + f"-{i:02}" for i in range(1, 5)])
    return p


if __name__ == "__main__":
    common.job(options().parse_args(), "control", SOURCES, check)

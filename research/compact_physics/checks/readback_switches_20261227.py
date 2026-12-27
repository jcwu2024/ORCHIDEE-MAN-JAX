"""Hash-check and recompute the D7C switch tables, using only NumPy and the named archive.

This reads neither forcing nor another checkout nor an optimizer. No JAX import.
Use --export with a new directory for a deterministic, non-overwriting copy.
Only --context also reads two pinned D7C training forecasts and published error summaries.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath

import numpy as np

HERE = Path(__file__).resolve().parents[1]
W, D = "141.0-075.0", "319.0-073.0"
OBS = ("GPP", "NPP", "AGB", "BGB", "resp_maint", "resp_growth")
ARCHIVE = "outputs/research/compact-physics/20261227-hybrid-events"


def require(test, label):
    if not test:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(directory, pin):
    path = directory / "run.json"
    require(
        not (directory / "failure.json").exists()
        and json.loads((directory / "complete.json").read_bytes()) == {"report": pin}
        and digest(path) == pin,
        "incomplete or changed: " + directory.name,
    )
    return json.loads(path.read_bytes())


def safe_npz(path, pin):
    require(digest(path) == pin, "changed arrays: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), "duplicate arrays")
        arrays = dict(data)
    require(all(a.dtype.kind in "biuf" and np.isfinite(a).all() for a in arrays.values()), "invalid fields")
    return arrays


def score(v):
    y = np.mean(v, axis=0)
    y[2:4] = v[-1, 2:4]
    return y


def scaled(a, b):
    return np.abs(a - b) / (1.0e-6 + 1.0e-4 * np.maximum(abs(a), abs(b)))


def divide(x, y):
    return float(x / y) if y else None


def table(rows):
    b = io.StringIO()
    writer = csv.DictWriter(b, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return b.getvalue().encode("utf8")


def screen_water(site, first_day, *, wet, amount, entering, root_steps, h, active, gpp):
    """Screen an existing M96 time series without executing the network or a water model.

    Supply one leading day for the midnight lag, then consecutive living days.
    wet, amount, root_steps: (days,48,11), h: (days,48), entering: (days,11)
    after any annual reset. active and signed gpp cover only the (days-1,48)
    living rows. Flags describe observed events, never counterfactual effects.
    """
    n = len(wet)
    require(n >= 2 and first_day >= 1, "leading day required")
    for field in (wet, amount, root_steps):
        require(field.shape == (n, 48, 11), "profile shape")
    require(h.shape == (n, 48) and entering.shape == (n, 11), "supply or entering shape")
    require(active.shape == gpp.shape == (n - 1, 48) and active.dtype.kind == "b", "living time axis")
    for field in (wet, amount, entering, root_steps, h, gpp):
        require(np.isfinite(field).all(), "nonfinite trace")
    require(np.all((amount >= 0) & (amount <= 1)) and np.all(h >= 0), "outside moisture range")
    require(np.all(root_steps >= 0) and np.all(entering >= 0), "negative root weight")
    before = np.concatenate((entering[:, None], root_steps[:, :-1]), axis=1)
    live = before > 0
    require(not live[..., 0].any() and live.any(axis=2).all(), "expected PFT14 root support")
    reset = (first_day + np.arange(1, n) - 1) % 365 == 0
    require(np.array_equal(live[1:, 0][~reset], (root_steps[:-1, -1] > 0)[~reset]), "midnight support")
    positive = live & (wet > 0) & (amount > 0)
    count = positive.sum(axis=2)
    require(np.array_equal(h > 0, count > 0), "post-step supply clock")
    require(np.array_equal(root_steps > 0, np.where((count > 0)[..., None], positive, live)), "support")
    require(np.array_equal(root_steps[count == 0], before[count == 0]), "all dry must retain roots")
    lag = h.ravel()[47:-1].reshape(active.shape)
    require(not (active & (lag == 0)).any() and not (gpp[~active] != 0).any(), "photosynthesis clock")
    rows = []

    def append(kind, d, j, k):
        # d,j index the preceding water update. The light response may be on the next day.
        i, t = divmod(48 * d + j + 1, 48)
        known = i < n
        rows.append(
            dict(
                site=site,
                event=kind,
                day=first_day + d,
                slot=j + 1,
                layer=k + 1,
                wet=wet[d, j, k],
                amount=amount[d, j, k],
                before=before[d, j, k],
                after=root_steps[d, j, k],
                live=live[d, j].sum(),
                supplying=count[d, j],
                post_h=h[d, j],
                next_day=first_day + i,
                next_slot=t + 1,
                next_active=int(active[i - 1, t]) if known else None,
                next_gpp=gpp[i - 1, t] if known else None,
            )
        )

    for d, j, k in np.argwhere((live & (root_steps == 0))[1:]):
        append("loss", d + 1, j, k)
    for day in np.flatnonzero(active.sum(axis=1) == 1):
        t = int(np.argmax(active[day]))
        d, j = divmod(48 * (day + 1) + t - 1, 48)
        if count[d, j] == 1:
            append("sole_source_and_active", d, j, int(np.argmax(positive[d, j])))
    return rows


class Archive:
    def __init__(self, root, manifest):
        self.path = root / ARCHIVE
        self.manifest = manifest
        self.runs = {}
        self.output = {}
        for name, entry in manifest["runs"].items():
            record = receipt(self.path / name, entry["sha256"])
            require(
                record["diagnostic"]
                and not record["registered"]
                and record["commit"] == manifest["base"]
                and record["network"] == manifest["network"]
                and record["physics"] == manifest["physics"]
                and record["shared"] == manifest["shared"]
                and record["pins"] == manifest["pins"]
                and record["inspected"] == manifest["inspected"]
                and record["trained"] == manifest["trained"]
                and record["runtime"] == manifest["runtime"]
                and record["checkpoint"] == manifest["checkpoint"]
                and record["norm_package"] == manifest["norm_package"]
                and record["params"] == manifest["parameters"]
                and tuple(record["obs"]) == tuple(manifest["obs"]) == OBS
                and PureWindowsPath(record["command"][0]).stem == entry["module"]
                and record["runtime"]["x64"]
                and record["runtime"]["backend"] == "cpu"
                and record["env"]["PJRT_NPROC"] == "1"
                and record["cpu"] == 20,
                "identity: " + name,
            )
            for s, v in record["inputs"].items():
                source = manifest["sites"][s]
                require(all(v[k] == source[k] for k in v), "input mismatch")
            if name != "prefix-01":
                require(record["prefix"] == ["prefix-01", manifest["runs"]["prefix-01"]["sha256"]], "restart")
            if name == "coupling-01":
                require(record["replay"] == ["roots-01", manifest["runs"]["roots-01"]["sha256"]], "decoder input")
            if name == "bias-01":
                require(record["supervision_code"] == manifest["label_path"], "target code")
                require({k: r["layer"] for k, r in record["cases"].items()} == manifest["single_day"], "day probes")
            if "events" in record and isinstance(record["events"], str):
                require(digest(self.path / name / "events.tsv") == record["events"], "event table")
            for stem, pin in record.get("files", {}).items():
                require(digest(self.path / name / (stem + ".npz")) == pin, "arrays: " + stem)
            self.runs[name] = record

    def load(self, stage, key):
        return safe_npz(self.path / stage / (key + ".npz"), self.runs[stage]["files"][key])

    def metadata(self):
        costs = []
        for stage, r in self.runs.items():
            costs.append(
                dict(
                    stage=stage,
                    cpus=r["env"]["PJRT_NPROC"],
                    calls=len(r["calls"]),
                    cpu_s=r["cpu_s"],
                    wall_s=r["wall_s"],
                    lower_compile_wall_s=sum(
                        b[m]["wall_s"] for b in r["builds"].values() for m in ("lower", "compile")
                    ),
                    blocked_wall_s=sum(c["wall_s"] for c in r["calls"]),
                    peak_MiB=r["peak_mib"],
                    sha256=self.manifest["runs"][stage]["sha256"],
                )
            )
        self.output["cost"] = costs

    def nominal(self):
        rows = []
        loss = []
        candidates = []
        signals = []
        for site in (W, D):
            x = self.load("prefix-01", site)
            aux = self.load("masks-01", site)
            candidates.extend(
                screen_water(
                    site,
                    1,
                    wet=x["wet"],
                    amount=x["amount"],
                    entering=x["entering"],
                    root_steps=x["root_steps"],
                    h=x["h"],
                    active=x["living_active"],
                    gpp=x["living_gpp"],
                )
            )
            ref = self.runs["prefix-01"]["sites"][site]
            require(all(r["bits_changed"] == 0 for r in ref["forecast"]), "frozen daily drift")
            np.testing.assert_array_equal(x["state.clock"], np.arange(1, 391) * 48)
            r = x["root_steps"]
            enter = np.concatenate((x["entering"][:, None], r[:, :-1]), axis=1)
            live = enter != 0
            dead = live & (r == 0)
            dry = x["h"] == 0
            np.testing.assert_array_equal(enter[dry], r[dry])
            np.testing.assert_array_equal(x["gate"] > 0, ~dry)
            require(not ((r > 0) & ~live).any(), "intra-year gain")
            for kind, events in (("D7C", dead), ("D7_physical", x["physical_lost"])):
                for i, t, k in np.argwhere(events):
                    loss.append(dict(site=site, model=kind, day=i + 1, slot=t + 1, clock=i * 48 + t + 1, layer=k + 1))
            for i, y in enumerate(x["daily.obs"]):
                rows.append(
                    dict(
                        site=site,
                        day=i + 1,
                        enter_count=live[i, 0].sum(),
                        end_count=(r[i, -1] > 0).sum(),
                        dry_ends=dry[i].sum(),
                        active=x["daily.active"][i],
                        GPP=y[0],
                        NPP=y[1],
                        AGB=y[2],
                        BGB=y[3],
                        D7_physical_GPP=x["physical_daily_gpp"][i],
                        D7_physical_active=x["physical_active"][i].sum(),
                        cap=int(y[0] > 0 and aux["demand"][i - 1] > 0.8 * y[0]) if i else None,
                        reserve_credit=aux["credit"][i - 1, 7] if i else None,
                    )
                )
            y = x["daily.obs"][1:]
            positive = y[:, 0] > 0
            active = aux["calculate"]
            require((aux["valid_j"] == active).all() and (aux["valid_vc"] == active).all(), "candidate validity")
            require(np.max(abs(x["daily.carbon.balance"])) < 1.0e-8, "live carbon")
            signals.append(
                dict(
                    site=site,
                    wet_flips_in_time=np.count_nonzero(np.diff((x["wet"] > 0).reshape(-1, 11), axis=0)),
                    root_losses=dead.sum(),
                    dry_ends=dry.sum(),
                    dry_days=dry.all(axis=1).sum(),
                    reset_layers=((r[364, -1] == 0) & live[365, 0]).sum(),
                    active=aux["active"].sum(),
                    integrated=active.sum(),
                    fallback=aux["fallback"].sum(),
                    half_negative=(x["living_gpp"] < 0).sum(),
                    negative=(y[:, 0] < 0).sum(),
                    zero=(y[:, 0] == 0).sum(),
                    cap=(positive & (aux["demand"] > 0.8 * y[:, 0])).sum(),
                    credit=(aux["credit"] > 0).sum(),
                    allocation_floor=(aux["share"][:, 0] == 0.975 * 0.2).sum(),
                    age_turn=(aux["age"] > 365).sum(),
                    max_balance=abs(x["daily.carbon.balance"]).max(),
                )
            )
        self.output.update(nominal=rows, loss=loss, signals=signals, candidates=candidates)

    def responses(self):
        rows = []
        taylor = []
        matched = []
        controls = []
        duality = []
        shifts = []
        for stage in ("response-01", "cohort-01"):
            receipt0 = self.runs[stage]
            params = receipt0["params"]
            for k, r in receipt0["windows"].items():
                site, first = k.split("_")
                a = self.load(stage, k)
                base = a["base"]
                require(k in self.manifest["windows"] and len(base) == self.manifest["width"], "window")
                if stage == "response-01":
                    u = self.load("plain-01", k)
                    dx = abs(u["forward"] - a["tangent.obs"]).max()
                    drift = max(abs(u["scores." + side][:, :8] - a[side]).max() for side in ("minus", "plus"))
                    controls.append(
                        dict(
                            case=k,
                            base=abs(u["base"] - base).max(),
                            sides=drift,
                            jvp=dx,
                            attached=abs(u["attached"] - u["base"]).max(),
                            prefix=r["control"]["prefix"]["max_abs"],
                        )
                    )
                    for i, w in enumerate(u["dual"]):
                        for j, v in enumerate(u["forward"]):
                            lhs = np.sum(v * w)
                            rhs = u["reverse"][i, j]
                            duality.append(
                                dict(
                                    case=k,
                                    direction=params[j],
                                    probe=i,
                                    L=lhs,
                                    R=rhs,
                                    absolute=abs(lhs - rhs),
                                    relative=divide(abs(lhs - rhs), max(abs(lhs), abs(rhs))),
                                    normalized=divide(abs(lhs - rhs), np.linalg.norm(v) * np.linalg.norm(w)),
                                )
                            )
                    self.derivatives(
                        k,
                        self.runs["plain-01"]["windows"][k]["steps"],
                        params,
                        u["base"],
                        u["forward"],
                        u["scores.minus"],
                        u["scores.plus"],
                        "ordinary",
                        rows,
                        taylor,
                    )
                self.derivatives(
                    k,
                    receipt0["steps"],
                    params,
                    base,
                    a["tangent.obs"],
                    a["minus"],
                    a["plus"],
                    "observed",
                    rows,
                    taylor,
                )
                for param in params:
                    for h, item in r["axes"][param]["steps"].items():
                        if float(h) in (1.0e-5, 1.0e-6):
                            require(not item["changed"], "unexpected original-step event")
                if first == "391":
                    age = a["nominal.age"]
                    i, j = np.argwhere(age > 365)[0]
                    shifts.append(
                        dict(
                            site=site,
                            day=int(first) + i,
                            cohort=j + 1,
                            previous=age[i - 1, j],
                            age=age[i, j],
                            leaf_turnover=a["nominal.turnover"][i, 0],
                            root_turnover=a["nominal.turnover"][i, 5],
                        )
                    )
                ref = self.manifest["matched_physical_clock"]
                if site == ref["site"] and int(first) == ref["start"]:
                    i = ref["day"] - int(first)
                    j, layer = ref["slot"] - 1, ref["layer"] - 1
                    axis = params.index(ref["axis"])
                    require(48 * (ref["day"] - 1) + j + 1 == ref["source_step"], "source clock")
                    upto = ref["end"] - ref["state_end"]
                    require(ref["state_end"] + 1 == int(first) and i < upto <= len(base), "matched span")
                    for z, h in enumerate(receipt0["steps"]):
                        if h not in self.manifest["original_h"]:
                            continue
                        dy = a["tangent.obs"][axis, :upto]
                        minus, plus = (a[s][axis, z, :upto] for s in ("minus", "plus"))
                        gs, fd = score(dy), score((plus - minus) / (2 * h))
                        for u, name in enumerate(OBS):
                            matched.append(
                                dict(
                                    site=site,
                                    start=int(first),
                                    end=ref["end"],
                                    axis=params[axis],
                                    h=h,
                                    target=name,
                                    JVP=gs[u],
                                    central=fd[u],
                                    scaled=scaled(gs, fd)[u],
                                    left=score((base[:upto] - minus) / h)[u],
                                    right=score((plus - base[:upto]) / h)[u],
                                    day_max=scaled(dy, (plus - minus) / (2 * h))[:, u].max(),
                                )
                            )
                    self.output["day390"] = [
                        dict(
                            site=site,
                            axis=params[axis],
                            h=h,
                            wet=a["nominal.wet"][i, j, layer],
                            amount=a["nominal.amount"][i, j, layer],
                            supply=a["nominal.h"][i, j],
                            JVP=a["tangent.obs"][axis, i, 0],
                            FD=(a["plus"][axis, z, i, 0] - a["minus"][axis, z, i, 0]) / (2 * h),
                        )
                        for z, h in enumerate(receipt0["steps"])
                    ]
        require(len(matched) == len(OBS) * len(self.manifest["original_h"]), "matched clock")
        self.output.update(response=rows, taylor=taylor, control=controls, duality=duality, age=shifts, matched=matched)

    def changes(self):
        masks = []
        for stage in ("response-01", "cohort-01"):
            lines = (self.path / stage / "events.tsv").read_text(encoding="utf8").splitlines()
            for e in csv.DictReader(lines, delimiter="\t"):
                case = e["site_start"]
                first = int(case.split("_")[1])
                day = first + int(e["first_offset1"]) - 1
                require(first <= day < first + 28 and float(e["h"]) not in self.manifest["original_h"], "event range")
                masks.append(
                    dict(
                        case=case,
                        axis=e["parameter"],
                        h=e["h"],
                        sign=e["sign"],
                        field=e["mask"],
                        differences=e["total"],
                        day=day,
                        slot_or_index=e["slot_or_index"],
                        layer=e["layer"],
                        base=e["base"],
                        side=e["side"],
                    )
                )
        self.output["changes"] = masks

    @staticmethod
    def derivatives(k, steps, params, base, dy, minus, plus, mode, rows, taylor):
        for j, name in enumerate(params):
            last = None
            for z in np.argsort(-np.asarray(steps)):
                h = steps[z]
                a, b = minus[j, z], plus[j, z]
                gs = score(dy[j])
                lft = score((base - a) / h)
                rgt = score((b - base) / h)
                fd = score((b - a) / (2 * h))
                gap = scaled(gs, fd)
                daily = scaled(dy[j], (b - a) / (2 * h))
                if h in (1.0e-5, 1.0e-6):
                    require(gap.max() <= 1.0, "original-step score")
                delta = np.stack((a - base, b - base))
                lin = np.array([-h, h])[:, None, None] * dy[j]
                rem = np.linalg.norm(delta - lin, axis=1)
                for i, key in enumerate(OBS):
                    row = dict(case=k, mode=mode, direction=name, h=h, target=key)
                    rows.append(
                        dict(
                            **row,
                            JVP=gs[i],
                            left=lft[i],
                            right=rgt[i],
                            central=fd[i],
                            scaled=gap[i],
                            day_max=daily[:, i].max(),
                        )
                    )
                    for m, sign in enumerate((-1, 1)):
                        size = np.linalg.norm(lin[m, :, i])
                        order = None
                        if last and rem[m, i] > 0 and last[1][m, i] > 0:
                            order = np.log(last[1][m, i] / rem[m, i]) / np.log(last[0] / h)
                        taylor.append(
                            dict(
                                **row,
                                sign=sign,
                                delta=np.linalg.norm(delta[m, :, i]),
                                linear=size,
                                psi=divide(np.linalg.norm(delta[m, :, i]), size),
                                R=rem[m, i],
                                E=divide(rem[m, i], size),
                                order=order,
                            )
                        )
                last = h, rem

    def transitions(self):
        rows = []
        effects = []
        clock = []
        for key, meta in self.runs["brackets-01"]["events"].items():
            a = self.load("brackets-01", key)
            e = meta["event"]
            i = e["day"] - e["start"]
            jump = a["hi.obs"] - a["lo.obs"]
            np.testing.assert_allclose(score(jump), meta["jump"]["score"], rtol=0, atol=1.0e-13)
            lo, hi = meta["bracket"]
            spec = self.manifest["events"][key]
            require(
                all(spec[k] == v for k, v in e.items())
                and spec["kind"] == meta["kind"]
                and spec["q_minus_one_interval"] == [lo, hi],
                "event manifest",
            )
            require(hi - lo < 1.0e-9 and meta["margin"][-1] * meta["margin"][-2] <= 0, "event not bracketed")
            err = zero = None
            if "bridge" in meta:
                side = a["bridge.obs"] - a["bridge_zero.obs"]
                err = abs(jump - side).max()
                zero = max(t["max_abs"] for t in meta["bridge"]["control"].values())
                np.testing.assert_array_equal(a["bridge.obs"][:i], a["bridge_zero.obs"][:i])
                require(err < 1.0e-9 and zero < 1.0e-10, "single-input isolation")
            rows.append(
                dict(
                    name=key,
                    **e,
                    kind=meta["kind"],
                    q_lo=1 + lo,
                    q_hi=1 + hi,
                    nominal_margin=meta["margin"][0],
                    dH_max=abs(a["hi.h"] - a["lo.h"]).max(),
                    dGPP=jump[i, 0],
                    dNPP=jump[i, 1],
                    dRM=jump[i, 4],
                    dAGB=jump[-1, 2],
                    dBGB=jump[-1, 3],
                    zero_max=zero,
                    single_residual=err,
                )
            )
        for k, meta in self.runs["roots-01"]["isolated"].items():
            a = self.load("roots-01", k)
            d = meta["delta"]
            raw = score((a["plain"] - a["opposite"]) / (2 * d))
            back = score((a["forced.obs"] - a["opposite"]) / (2 * d))
            np.testing.assert_allclose(raw, meta["natural"], rtol=0, atol=1.0e-13)
            np.testing.assert_allclose(back, meta["counterfactual"], rtol=0, atol=1.0e-13)
            start = 161 if k.startswith("dry_root") else 302
            plain = self.load("plain-01", D + "_" + str(start))
            dy = score(plain["forward"][0])
            idx = self.runs["plain-01"]["windows"][D + "_" + str(start)]["steps"].index(abs(d))
            np.testing.assert_allclose(raw, plain["scores.central"][0, idx], rtol=0, atol=1.0e-9)
            for i, name in enumerate(OBS):
                effects.append(
                    dict(
                        key=k,
                        relative_change=d,
                        target=name,
                        JVP=dy[i],
                        central=raw[i],
                        one_gate_counterfactual=back[i],
                    )
                )
            for t in range(28):
                for side in ("side", "forced"):
                    y = a[side + ".obs"][t]
                    clock.append(
                        dict(
                            key=k,
                            day=t + start,
                            side=side,
                            live=int((a[side + ".roots"][t] > 0).sum()),
                            GPP=y[0],
                            NPP=y[1],
                            AGB=y[2],
                            BGB=y[3],
                            maintenance=y[4],
                            withdrawal=a[side + ".debit"][t].sum(),
                            credit=a[side + ".credit"][t].sum(),
                            balance=a[side + ".balance"][t],
                        )
                    )
        self.output.update(boundaries=rows, rescue=effects, chains=clock)

    def single_inputs(self):
        """Pair each local intervention with its own unchanged, same-multiplier control."""
        records = []
        for key in [*self.manifest["comparison_keys"], "next_day_only"]:
            if key == "next_day_only":
                a = self.load("cascade-01", "cascade")
                first, day, slot, layer = 161, 178, 8, 11
                left, right = "path.", "second."
                delta = self.runs["cascade-01"]["delta"]
                control = self.load("roots-01", "dry_root_33")["plain"]
            else:
                a = self.load("roots-01", key)
                spec = self.manifest["events"][key.rsplit("_", 1)[0]]
                first, day, slot, layer = (spec[t] for t in ("start", "day", "slot", "layer"))
                left, right = "side.", "forced."
                delta = self.runs["roots-01"]["isolated"][key]["delta"]
                control = a["plain"]
            d, j, k = day - first, slot - 1, layer - 1
            original, forced = a[left + "obs"], a[right + "obs"]
            drift = abs(original - control).max()
            require(drift < 1.0e-10, "ordinary control")
            for field in ("wet_row", "amount_row"):
                np.testing.assert_array_equal(a[left + field], a[right + field])
            for field in ("memory", "vc", "inundation", "lai"):
                np.testing.assert_array_equal(a[left + field][: d + 1], a[right + field][: d + 1])
            np.testing.assert_array_equal(original[:d], forced[:d])
            x, y = (a[s + "used_wet"][d] for s in (left, right))
            require(np.argwhere(x != y).tolist() == [[j, k]] and (x[j, k] > 0) != (y[j, k] > 0), "one wet decision")
            for field, step in (("h", j), ("gpp", j + 1)):
                changed = np.flatnonzero(a[left + field][d] != a[right + field][d])
                require(changed.size and changed[0] == step, "one-step lag")
            for s in (left, right):
                dry = np.flatnonzero(a[s + "used_wet"][d + 1, :, 10] <= 0) if day == 177 else []
                records.append(
                    dict(
                        key=key,
                        q_minus_one=delta,
                        trajectory=s[:-1],
                        day=day,
                        slot=slot,
                        layer=layer,
                        wet=a[s + "wet_row"][j, k],
                        amount=a[s + "amount_row"][j, k],
                        used=a[s + "used_wet"][d, j, k],
                        post_h=a[s + "h"][d, j],
                        growth=a[s + "growth"][d, j],
                        next_step_gpp=a[s + "gpp"][d, j + 1],
                        end_root=a[s + "roots"][d, k],
                        end_h=a[s + "h"][d, -1],
                        next_day_first_dry_layer11=int(dry[0] + 1) if len(dry) else None,
                        GPP=a[s + "obs"][d, 0],
                        NPP=a[s + "obs"][d, 1],
                        demand=a[s + "demand"][d],
                        credit=a[s + "credit"][d].sum(),
                        maintenance=a[s + "obs"][d, 4],
                        next_day_GPP=a[s + "obs"][d + 1, 0],
                        end_AGB=a[s + "obs"][-1, 2],
                        end_BGB=a[s + "obs"][-1, 3],
                        unchanged_drift=drift,
                    )
                )
        self.output["isolated"] = records

    def fixed(self):
        probes = []
        history = []
        carbon = []
        r = self.runs["bias-01"]
        for k, info in r["cases"].items():
            a = self.load("bias-01", k)
            require(not a["dy.wet"][:4].any() and not a["dy.gpp"][:4].any(), "unexpected same-day route")
            require(not a["dy.obs"][4].any() and not a["dy.aux"][4, 2:].any(), "direct wet-head derivative")
            for i, h in enumerate(r["steps"]):
                delta = a["score.plus"][4, i] - a["score.minus"][4, i]
                probes.append(
                    dict(
                        case=k,
                        layer=info["layer"],
                        h=h,
                        wet_changes=a["score.wet_changes"][4, i].sum(),
                        supply_delta=a["score.h_max"][4, i].max(),
                        gpp_jvp=a["dy.obs"][4, 0],
                        GPP_center=delta[0] / (2 * h),
                        NPP_center=delta[1] / (2 * h),
                        BGB_center=delta[3] / (2 * h),
                        root_BCE_jvp=a["dy.aux"][4, 0],
                        profile_BCE_jvp=a["dy.aux"][4, 1],
                        profile_BCE_center=(a["score.aux_plus"][4, i, 1] - a["score.aux_minus"][4, i, 1]) / (2 * h),
                    )
                )
        for s in (W, D):
            a = self.load("roots-01", s)
            for t in (2, 3, 4, 27):
                diff = {k: (a["forced." + k] - a["base." + k])[t] for k in ("obs", "roots", "memory", "h", "gpp")}
                history.append(
                    dict(
                        site=s,
                        day=t + 363,
                        dGPP=diff["obs"][0],
                        dAGB=diff["obs"][2],
                        dBGB=diff["obs"][3],
                        dRoots=abs(diff["roots"]).max(),
                        dMemory=abs(diff["memory"]).max(),
                        dH_last=diff["h"][-1],
                        dGPP_first=diff["gpp"][0],
                    )
                )
        for key, meta in self.runs["ledger-01"]["cases"].items():
            a = self.load("ledger-01", key)
            for i, h in enumerate(self.runs["ledger-01"]["steps"]):
                carbon.append(
                    dict(
                        day=key,
                        input="GPP_at_41" if key == "182" else "slope_multiplier",
                        h=h,
                        center=meta.get("multiplier", 0.0),
                        NPP=a["center.obs"][1],
                        left=a["probes.left"][i, 1],
                        right=a["probes.right"][i, 1],
                        raw_jvp=a["probes.jvp"][i, 1],
                        demand=a["center.amount"].item(),
                        credit=a["center.credit"].sum(),
                        dNPP=a["probes.plus.obs"][i, 1] - a["probes.minus.obs"][i, 1],
                    )
                )
        self.output.update(bias=probes, year=history, ledger=carbon)

    def coupling(self):
        a = self.load("cascade-01", "cascade")
        slopes = []
        for i, q in enumerate(self.runs["cascade-01"]["fractions"]):
            slopes.append(
                dict(
                    fraction=q,
                    r10=a["trials.y.weights"][i, 9],
                    wet11=a["trials.y.wet"][i, 7, 10],
                    GPP=a["trials.y.obs"][i, 0],
                    dwet_dq_interior=a["trials.tangent.wet"][i, 7, 10] if q > 0 else None,
                )
            )
        both = []
        for key, e in self.runs["coupling-01"]["effects"].items():
            require(
                abs(e["error"]) < 1.0e-11 and max(abs(np.asarray(e["central"]) - e["jvp"])) < 1.0e-7, "decoder replay"
            )
            for h, z in zip(e["h"], e["wet"], strict=True):
                both.append(
                    dict(
                        dawn=key,
                        previous_h=h,
                        wet11=z,
                        observed=e["observed"],
                        JVP_at_observed=e["jvp"],
                        h_threshold=e["crossing"][0] if e["crossing"] else None,
                    )
                )
        self.output.update(support=slopes, decoder=both)

    def verify(self):
        self.metadata()
        self.nominal()
        self.responses()
        self.changes()
        self.transitions()
        self.single_inputs()
        self.fixed()
        self.coupling()
        return self.output


def long_context(root, archive):
    """Optional. Two already published D7C signed forecasts and their *reported* stock errors only."""
    key = "joint_ac0e292d/eval/prior-C-01"
    directory = root / "outputs/research/monthly_coarse_graining" / key
    report = receipt(directory, archive.manifest["pins"][key])
    require(report["columns"][:2] == ["AGB", "BGB"], "stock order")
    annual = []
    summary = []
    for s in (W, D):
        row = report["sites"][s]
        case = archive.manifest["sites"][s]
        signed = row["modes"]["signed"]
        require(
            row["joint_fit"]
            and row["supervision"]
            and row["use"] == case["use"]
            and signed["digest"] == case["forecast"],
            "trained signed case",
        )
        a = safe_npz(directory / s / "signed.npz", case["forecast"])
        y = a["obs"]
        require(y.shape == (18250, 6), "50 model years")
        np.testing.assert_array_equal(y[:390], archive.load("prefix-01", s)["daily.obs"])
        np.testing.assert_array_equal(y[364::365, 2:4], a["annual"][:, :2])
        # Exclude the pre-establishment first day. Transitions are assigned to the receiving day.
        zero = y[:, 0] == 0.0
        change = np.r_[False, False, zero[1:-1] != zero[2:]]
        gap = np.abs(np.diff(y[:, 4]))[change[1:]]
        for i in range(50):
            start = max(1, 365 * i)
            stop = 365 * (i + 1)
            yr = y[start:stop]
            annual.append(
                dict(
                    site=s,
                    year=1961 + i,
                    zero=int(zero[start:stop].sum()),
                    negative=int((yr[:, 0] < 0).sum()),
                    changes=int(change[start:stop].sum()),
                    min_positive=yr[yr[:, 0] > 0, 0].min() if (yr[:, 0] > 0).any() else None,
                    AGB=yr[-1, 2],
                    BGB=yr[-1, 3],
                )
            )
        i = int(np.where(y[:, 0] > 0, y[:, 0], np.inf).argmin())
        error = signed["error"]
        summary.append(
            dict(
                site=s,
                strict_pair=int(row["strict_pair"]),
                zero=int(zero[1:].sum()),
                negative=int((y[1:, 0] < 0).sum()),
                changes=len(gap),
                median_abs_rm_change=np.median(gap) if len(gap) else None,
                min_positive_year=i // 365 + 1961,
                doy=i % 365 + 1,
                min_positive=y[i, 0],
                NPP=y[i, 1],
                resp_maint=y[i, 4],
                AGB_2010_bias=error["end"]["end_bias"][0],
                BGB_2010_bias=error["end"]["end_bias"][1],
                late_AGB_bias=error["late"]["bias"][0],
                late_BGB_bias=error["late"]["bias"][1],
            )
        )
    return {"signed_years": annual, "signed_summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument(
        "--context",
        action="store_true",
        help="Also read two existing D7C training forecasts, not any reference targets",
    )
    args = parser.parse_args()
    spec = json.loads((HERE / "SWITCH_CASES.json").read_bytes())
    archive = Archive(args.root, spec)
    rows = archive.verify()
    if args.context:
        rows.update(long_context(args.root, archive))
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
    for name, items in rows.items():
        content = table(items)
        if args.export:
            p = args.export / (name + ".tsv")
            with p.open("xb") as f:
                f.write(content)
            require(p.read_bytes() == content, "export")
        print(name, len(items), hashlib.sha256(content).hexdigest())
    print(
        "Original h max",
        max(r["scaled"] for r in rows["response"] if r["h"] in (1.0e-5, 1.0e-6)),
        "dual max",
        max(r["absolute"] for r in rows["duality"]),
    )


if __name__ == "__main__":
    main()

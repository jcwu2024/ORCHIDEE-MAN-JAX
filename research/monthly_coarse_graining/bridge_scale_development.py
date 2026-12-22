"""Original C1 six-year development choices, scores, and annual stock errors."""

from pathlib import Path
from statistics import fmean

import numpy as np

from . import bridge_annual as annual
from . import bridge_scale_readback as readback
from . import seed_summary, shared_score
from . import window_assess as dev
from .compact_audit import sha
from .delivery_capture import verify
from .spatial_evidence import close

YEARS = tuple(range(1963, 1969))
STOCKS = ("AGB", "BGB")
OBS = shared_score.OBS
ARMS = dev.ARMS
CHANGED = ARMS[1:]


def physical_scores(raw):
    """Get the original reference threshold and informative denominator for all physical sites."""
    score = shared_score.score(raw, raw)
    signals = score["signals"]
    verify(
        set(signals) == set(CHANGED) and all(set(v) == set(OBS) for v in signals.values()), "development response grid"
    )
    return signals


def direction_counts(reference, score):
    if reference is None:
        verify(score is None, "unavailable development target received scores")
        return dict(
            reference_signs=0,
            reference_informative_signs=None,
            insufficient_signs=None,
            eligible_signs=None,
            right_signs=None,
        )
    planned = [reference[a][v] for a in CHANGED for v in OBS]
    informative = sum(s["informative"] for s in planned)
    if score is not None:
        signals = score["signals"]
        verify(
            set(signals) == set(CHANGED) and all(set(v) == set(OBS) for v in signals.values()),
            "development forecast response grid",
        )
        found = [signals[a][v] for a in CHANGED for v in OBS]
        verify(
            all(
                close(actual[k], expected[k])
                for actual, expected in zip(found, planned, strict=True)
                for k in ("physical", "threshold", "informative")
            ),
            "original reference signal and threshold changed",
        )
        eligible = sum(s["informative"] for s in found)
        correct = sum(s["informative"] and s["same_direction"] for s in found)
    else:
        eligible, correct = None, None
    return dict(
        reference_signs=len(planned),
        reference_informative_signs=informative,
        insufficient_signs=len(planned) - informative,
        eligible_signs=eligible,
        right_signs=correct,
    )


def site_row(header, item, reference):
    status = item["status"]
    complete = status == "ok"
    score = item.get("score")
    verify(complete == (score is not None), "complete development score only")
    arms = item.get("arms", {})
    verify(
        (reference is None and status.startswith("physical_") and not arms)
        or (
            reference is not None
            and status in ("ok", "model_failed")
            and tuple(arms) == ARMS
            and complete == all(a["status"] == "ok" for a in arms.values())
        ),
        "development original attempts and failures",
    )
    base = arms.get("base", item)
    base_ok = base["status"] == "ok"
    available = item.get("B")
    verify((available is not None) == base_ok, "development partial base score")
    base_scores = item.get("base", {}).get("shared_scale_error", {})
    if base_ok:
        verify(
            set(base_scores) == set(OBS) and close(available, fmean(base_scores.values())),
            "original base channel score",
        )
    if complete:
        verify(close(base_scores, score["trajectory"]["base"]), "base and original trajectory scale")
    reasons = [f"{a}: {r['reason']}" for a, r in arms.items() if r["status"] == "failed" and r.get("reason")]
    result = dict(
        **header,
        status=status,
        reason=item.get("reason") or ("; ".join(reasons) if reasons else None),
        base_status=base["status"],
        attempted_arms=len(arms),
        successful_arms=sum(r["status"] == "ok" for r in arms.values()),
        A=score["A"] if complete else None,
        B=available if complete else None,
        D=score["D"] if complete else None,
        available_base_B=available,
    )
    for variable in STOCKS:
        result.update(
            {
                f"{variable}_trajectory": fmean(score["trajectory"][a][variable] for a in ARMS) if complete else None,
                f"{variable}_response": fmean(score["response"][a][variable] for a in CHANGED) if complete else None,
                f"{variable}_base_trajectory": base_scores.get(variable),
            }
        )
    result.update(direction_counts(reference, score))
    return result


def signal_rows(header, item):
    """The stored six-variable original response decomposition, including low-amplitude responses."""
    score = item.get("score")
    if score is None:
        return []
    rows = []
    for arm in CHANGED:
        for variable in OBS:
            signal = score["signals"][arm][variable]
            rows.append(
                dict(
                    **header,
                    arm=arm,
                    variable=variable,
                    physical=signal["physical"],
                    predicted=signal["predicted"],
                    threshold=signal["threshold"],
                    informative=signal["informative"],
                    same_direction=signal["same_direction"],
                    response_relative=score["response"][arm][variable],
                    trajectory_relative=score["trajectory"][arm][variable],
                )
            )
    return rows


def year_end(observations):
    obs = np.asarray(observations)
    verify(obs.shape == (6 * 365, len(OBS)) and np.isfinite(obs).all(), "complete six-year base observations")
    return obs[364::365, [OBS.index(v) for v in STOCKS]]


def base_forecast(path, item):
    """Read only the verified original-parameter prediction arrays needed for annual stocks."""
    arm = item.get("arms", {}).get("base")
    if arm is None or arm["status"] != "ok":
        return None
    fields = annual.selected_npz(path / "base.npz", arm["daily"], ("obs", "clock", "carbon.valid"))
    np.testing.assert_array_equal(fields["clock"], annual.long.CLOCK + 48 * np.arange(1, 6 * 365 + 1))
    valid = fields["carbon.valid"]
    verify(
        fields["obs"].dtype == np.float64
        and valid.shape == (6 * 365,)
        and valid.dtype == np.bool_
        and bool(valid.all()),
        "verified development base daily arrays",
    )
    return year_end(fields["obs"])


def annual_rows(header, item, reference, predicted):
    status = item["status"]
    base_status = item.get("arms", {}).get("base", item)["status"]
    verify(
        (predicted is not None) == (base_status == "ok") and (reference is not None or predicted is None),
        "annual base prediction availability",
    )
    rows = []
    for i, year in enumerate(YEARS):
        for j, variable in enumerate(STOCKS):
            physical = None if reference is None else float(reference[i, j])
            value = None if predicted is None else float(predicted[i, j])
            rows.append(
                dict(
                    **header,
                    status=status,
                    base_status=base_status,
                    year=year,
                    variable=variable,
                    physical=physical,
                    predicted=value,
                    error=None if value is None else value - physical,
                )
            )
    return rows


def tables(root, name, seed, ident, record, evidence):
    """Return the four per-model development tables from a completed independent review."""
    root = Path(root)
    verify(
        evidence["name"] == name
        and evidence["seed"] == seed
        and evidence["kind"] == record["kind"] == "validation"
        and evidence["rehash"] is True
        and record["seed"] == seed
        and record["runtime"] == ident
        and record["fit"] == evidence["fit"]
        and record["training_windows"] == evidence["training_windows"]
        and record.get("name", name) == name,
        "development must be independently read back",
    )
    verify(sha(seed_summary.choices.PLAN) == seed_summary.choices.PROTOCOL, "fixed three-choice protocol")
    forecast = evidence["forecasts"]["validation"]
    folder = Path(forecast["path"]).resolve()
    verify(
        folder.is_relative_to(root.resolve()) and evidence["proof"][str(folder)] == forecast["run"],
        "development original forecast path and receipt",
    )
    reference = seed_summary.targets(root, ident)
    roster, labels = reference
    verify(
        roster == record["roster"]
        and tuple(record["sites"]) == tuple(r["site"] for r in roster["rows"])
        and len(roster["rows"]) == 8
        and len(labels) == 7,
        "original eight development slots",
    )
    choices = seed_summary.selections(folder, name, record, reference)
    picked = [
        dict(model=r["model"], seed=seed, **{k: v for k, v in r.items() if k != "model"}) for r in choices["choices"]
    ]
    result = dict(dev_sites=[], dev_choices=picked, dev_signals=[], dev_annual=[])
    for site, entry in record["sites"].items():
        source = labels.get(site)
        raw = None if source is None else source[0]
        physical = None if raw is None else year_end(raw["base"])
        signals = None if raw is None else physical_scores(raw)
        if source is not None:
            verify(close(entry["reference"], source[1]), "unchanged development physical labels")
        for backend in dev.BACKENDS:
            header = dict(model=name, seed=seed, backend=backend, site=site)
            item = entry[backend]
            result["dev_sites"].append(site_row(header, item, signals))
            result["dev_signals"].extend(signal_rows(header, item))
            predicted = base_forecast(folder / site / backend, item)
            result["dev_annual"].extend(annual_rows(header, item, physical, predicted))
    complete = sum(r["status"] == "ok" for r in result["dev_sites"])
    verify(
        len(result["dev_sites"]) == 16
        and sum(r["successful_arms"] for r in result["dev_sites"]) == evidence["successful"]
        and len(result["dev_choices"]) == 3 * complete
        and len(result["dev_signals"]) == len(CHANGED) * len(OBS) * complete
        and len(result["dev_annual"]) == 16 * len(YEARS) * len(STOCKS)
        and all(r["model"] == name for r in picked),
        "original development and annual denominators",
    )
    for rows in result.values():
        verify(not rows or all(tuple(r) == tuple(rows[0]) for r in rows), "consistent development table fields")
    readback.check_proofs(evidence)
    return result

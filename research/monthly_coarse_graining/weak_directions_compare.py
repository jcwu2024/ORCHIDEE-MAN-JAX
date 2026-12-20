"""Recompute round-one weak-direction comparisons from the three training-site audit reports."""

import argparse
from pathlib import Path

import numpy as np

from . import compact_package as package
from . import independent_response as independent
from . import training_secants
from . import weak_directions as study
from .compact_run import OBS
from .delivery_capture import sha, verify
from .fit_horizon import write
from .fit_water import scripts
from .memory_inputs import runtime

CENTER_METRICS = (
    "weighted_l2_error",
    "weighted_half_contrast_l2_error",
    "physical_norm",
    "forecast_norm",
    "norm_ratio",
    "relative_l2",
    "cosine",
)
CHANNEL_METRICS = ("physical", "forecast", "period_rmse", "normalized_rmse", "relative_l2", "norm_ratio", "cosine")


def readback(folder, record):
    """Verify archive hashes, observations and the original per-site numeric scores."""
    identities = {}
    for site, entry in record["sites"].items():
        if "arms" not in entry:
            continue
        physical_identity = None
        for backend in study.BACKENDS:
            report = entry[backend]
            arrays = package.read_npz(folder / site / f"{backend}-response.npz", report["archive"])
            actual = {
                k.removeprefix("physical.daily."): v for k, v in arrays.items() if k.startswith("physical.daily.")
            }
            forecast = {}
            for arm, attempt in entry["arms"].items():
                row = attempt[backend]
                if row["status"] != "ok":
                    verify("forecast.daily." + arm not in arrays, "failed trajectory advertised as successful")
                    continue
                field = package.read_npz(folder / site / backend / f"{arm}.npz", row["daily"])
                final = package.read_npz(folder / site / backend / f"{arm}-end.npz", row["final"])
                np.testing.assert_array_equal(field["obs"], arrays["forecast.daily." + arm])
                verify(int(final["column.clock"]) == row["last_clock"], "final clock")
                forecast[arm] = field["obs"]
            identity = {arm: sha(x.tobytes()) for arm, x in actual.items()}
            if physical_identity is None:
                physical_identity = identity
            verify(identity == physical_identity, "physical archives differ between evaluation entry points")
            compare, projected = independent.windows(actual, forecast)
            verify(compare == report["windows"], "finite geometry readback")
            for key, values in projected.items():
                np.testing.assert_array_equal(values, arrays[key])
            verify(study.central_metrics(actual, forecast) == report["central"], "weighted finite-response readback")
            verify(
                training_secants.channel_responses(actual, forecast) == report["channels"],
                "six-channel response readback",
            )
        identities[site] = physical_identity
    return identities


def load(folders):
    models, digests, physical = {}, {}, {}
    for name, folder in folders.items():
        record, digest = study.complete_report(folder)
        verify(record["name"] == name and record["format"] == 1, "candidate identity")
        verify(
            record["source"] == scripts(study.SOURCES) and record["plan"] == sha(study.PLAN.read_bytes()),
            "evaluator or plan changed",
        )
        verify(record["candidate"]["fit"]["step"] == study.STEP[name], "checkpoint step")
        verify(record["training"]["arms"] == list(study.FIT_ARMS), "training scope")
        physical[name] = readback(folder, record)
        models[name], digests[name] = record, digest
    baseline = models["checked_control"]
    for name, model in models.items():
        for key in ("physics", "source", "plan", "inputs", "roster", "parameters", "channels", "arms"):
            verify(model[key] == baseline[key], "common identity: " + key)
        verify(model["training"]["starting"] == baseline["training"]["starting"], "common roots_pre")
        verify(model["training"]["pretraining"] == baseline["training"]["pretraining"], "common pretraining history")
        verify(physical[name] == physical["checked_control"], "physical observations differ between weights")
        verify(set(model["sites"]) == set(baseline["sites"]), "incomplete site roster")
        for site, row in model["sites"].items():
            old = baseline["sites"][site]
            verify(row["status"] == old["status"], "physical site status changed")
            if row["status"] == "physically_admitted":
                for key in ("role", "case", "initial", "forcing", "reference", "configuration"):
                    verify(row[key] == old[key], "site identity: " + key)
            else:
                verify(row == old, "original failed site changed")
    verify(
        models["pair_zero"]["training"]["joint"] == models["pair_delta"]["training"]["joint"],
        "pair training schedule mismatch",
    )
    return models, digests


def statistics(values):
    """Site-equal summaries with the sites attaining each extreme."""
    measured = {site: value for site, value in values.items() if value is not None}
    result = training_secants.statistic(measured.values())
    result.update(
        maximum_site=max(measured, key=measured.get) if measured else None,
        minimum_site=min(measured, key=measured.get) if measured else None,
    )
    return result


def direction_rows(model, backend, window, axis):
    return {
        site: dict(
            center=s[backend]["central"][window][axis],
            channels=s[backend]["channels"][window][axis],
            sides=s[backend]["windows"][window]["comparison"]["directions"].get(axis),
        )
        for site, s in model["sites"].items()
        if backend in s and axis in s[backend]["central"][window]
    }


def summarize_direction(rows):
    central = {key: statistics({s: r["center"][key] for s, r in rows.items()}) for key in CENTER_METRICS}
    channels = {}
    for channel in OBS:
        data = {site: r["channels"][channel] for site, r in rows.items()}
        informative = [r for r in data.values() if r["informative"]]
        channels[channel] = dict(
            informative=len(informative),
            correct=sum(r["same_direction"] for r in informative),
            **{key: statistics({s: r[key] for s, r in data.items()}) for key in CHANNEL_METRICS},
        )
    sides = {
        name: {
            key: statistics({s: r["sides"][name][key] for s, r in rows.items() if r["sides"] is not None})
            for key in ("relative_l2", "norm_ratio", "cosine")
        }
        for name in ("lower", "upper", "center")
    }
    return dict(sites=list(rows), central=central, channels=channels, sides=sides)


def worsened(zero, delta):
    """Report every strictly positive same-site error difference and informative sign loss."""
    flags, sign_losses = [], []
    for site, a in zero.items():
        if site not in delta:
            continue
        b = delta[site]
        pairs = [("weighted_l2_error", a["center"]["weighted_l2_error"], b["center"]["weighted_l2_error"])]
        for channel in OBS:
            before, after = a["channels"][channel], b["channels"][channel]
            verify(
                before["informative"] == after["informative"] and before["physical"] == after["physical"],
                "physical direction differs in paired comparison",
            )
            pairs.append((channel, before["normalized_rmse"], after["normalized_rmse"]))
            if before["informative"] and before["same_direction"] and not after["same_direction"]:
                sign_losses.append(
                    dict(
                        site=site,
                        channel=channel,
                        physical=before["physical"],
                        pair_zero=before["forecast"],
                        pair_delta=after["forecast"],
                    )
                )
        for metric, before, after in pairs:
            if after > before:
                flags.append(
                    dict(site=site, metric=metric, pair_zero=before, pair_delta=after, difference=after - before)
                )
    return dict(
        deterioration=flags,
        deterioration_sites=sorted({a["site"] for a in flags}),
        informative_sign_losses=sign_losses,
    )


def arm_losses(models, backend):
    result = []
    for site, entry in models["pair_zero"]["sites"].items():
        for arm, row in entry.get("arms", {}).items():
            before = row[backend]
            after = models["pair_delta"]["sites"][site]["arms"][arm][backend]
            if before["status"] == "ok" and after["status"] != "ok":
                result.append(dict(site=site, arm=arm, reason=after["reason"]))
    return result


def pair_report(models):
    output = {}
    for backend in study.BACKENDS:
        windows = {}
        for window in independent.WINDOWS:
            directions = {}
            for axis in independent.PAIRS:
                rows = {key: direction_rows(model, backend, window, axis) for key, model in models.items()}
                common = sorted(set.intersection(*(set(x) for x in rows.values())))
                paired = sorted(set(rows["pair_zero"]) & set(rows["pair_delta"]))
                directions[axis] = dict(
                    all_available={key: summarize_direction(x) for key, x in rows.items()},
                    common_all_models={key: summarize_direction({s: x[s] for s in common}) for key, x in rows.items()},
                    pair_common={
                        key: summarize_direction({s: rows[key][s] for s in paired})
                        for key in ("pair_zero", "pair_delta")
                    },
                    pair_changes=worsened(rows["pair_zero"], rows["pair_delta"]),
                )
            windows[window] = directions
        output[backend] = dict(
            windows=windows,
            arm_losses=arm_losses(models, backend),
            completeness={key: model["summary"][backend] for key, model in models.items()},
        )
    return output


def run(args):
    proc, ident = runtime(args)
    models, digests = load({name: getattr(args, name) for name in study.CANDIDATES})
    record = dict(
        format=1,
        group="train",
        runtime=ident,
        source=scripts(("weak_directions_compare", "weak_directions")),
        inputs=digests,
        report=pair_report(models),
        path_comparisons={name: m["summary"]["comparison"] for name, m in models.items()},
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "run.json", record)
    write(args.output / "complete.json", dict(run=sha((args.output / "run.json").read_bytes()), group="train"))
    for backend, result in record["report"].items():
        print(backend, "arms lost", len(result["arm_losses"]), flush=True)
        for window, directions in result["windows"].items():
            for axis, entry in directions.items():
                stats = [
                    entry["pair_common"][name]["central"]["weighted_l2_error"]["mean"]
                    for name in ("pair_zero", "pair_delta")
                ]
                print(window, axis, stats, "deterioration", entry["pair_changes"]["deterioration_sites"], flush=True)
    return record


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in study.CANDIDATES:
        cli.add_argument("--" + name.replace("_", "-"), dest=name, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=10)
    return cli


if __name__ == "__main__":
    run(parser().parse_args())

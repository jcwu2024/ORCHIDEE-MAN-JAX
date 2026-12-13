"""Recompute the PFT14 CPU handoff tables from compact, model-free inputs."""

import json
from argparse import ArgumentParser
from math import fsum, hypot
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METRICS = ("GPP", "NPP", "AGB", "BGB")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def annual_comparison(day_sums, days, ordinary_pairs):
    rows = []
    for parameter, sums in day_sums.items():
        for metric, total in sums.items():
            derivative = total / days
            differences = []
            for pair in ordinary_pairs.get(parameter, ()):
                minus, plus = pair["minus"], pair["plus"]
                width = plus["parameter"] - minus["parameter"]
                secant = (plus["outputs"][metric] - minus["outputs"][metric]) / width
                error = abs(secant - derivative)
                differences.append(
                    {
                        "relative_half_step": pair["relative_half_step"],
                        "central": secant,
                        "absolute_error": error,
                        "relative_error": error / abs(derivative) if derivative else None,
                    }
                )
            rows.append(
                {"parameter": parameter, "metric": metric, "annual_jvp": derivative, "finite_differences": differences}
            )
    return rows


def annual_results(annual, historical):
    old_parameter_rows = historical["parameters"]
    comparison = annual_comparison(
        annual["jvp_day_sums"],
        annual["days"],
        annual["ordinary_pairs"],
    )
    against_archived_fd = annual_comparison(
        annual["jvp_day_sums"],
        annual["days"],
        {name: record["pairs"] for name, record in old_parameter_rows.items()},
    )
    for row in against_archived_fd:
        historical_jvp = old_parameter_rows[row["parameter"]]["jvp"][row["metric"]]
        row["historical_jvp"] = historical_jvp
        row["current_minus_historical_jvp"] = row["annual_jvp"] - historical_jvp
    (fine_pair,) = annual["ordinary_pairs"]["vcmax25"]
    lo, hi = fine_pair["minus"], fine_pair["plus"]
    width = hi["parameter"] - lo["parameter"]
    fine_difference = (hi["outputs"]["GPP"] - lo["outputs"]["GPP"]) / width
    all_days = annual["jvp_day_sums"]["vcmax25"]["GPP"] - annual["days"] * fine_difference
    selected = [
        {**row, "jvp_minus_fd": row["jvp"] - (row["plus_GPP"] - row["minus_GPP"]) / width}
        for row in annual["vcmax_fine_GPP_days"]
    ]
    fraction = fsum(row["jvp_minus_fd"] for row in selected) / all_days
    return {
        "ordinary_mean": {name: total / annual["days"] for name, total in annual["baseline_day_sums"].items()},
        "same_source_comparison": comparison,
        "historical_comparison": against_archived_fd,
        "vcmax_fine_GPP_day_residual": {"days": selected, "fraction_of_signed_year_difference": fraction},
    }


def daily_loss(trial, target, mask, scales):
    return {
        metric: mean(
            ((model[i] - observed[i]) / scales[metric]) ** 2 / 2
            for model, observed, active in zip(trial, target, mask, strict=True)
            if active
        )
        for i, metric in enumerate(METRICS)
    }


def loss_gradient(site, scales, parameter_order):
    vectors = {}
    for i, metric in enumerate(METRICS):
        vectors[metric] = [
            mean(
                (model[i] - observed[i]) * tangent[i] / scales[metric] ** 2
                for model, observed, active, tangent in zip(
                    site["centre"],
                    site["truth"],
                    site["day_mask"],
                    site["centre_jvp"][parameter],
                    strict=True,
                )
                if active
            )
            for parameter in parameter_order
        ]
    return vectors


def shared_results(shared):
    sites, scales = shared["sites"], shared["scales"]
    by_site = {}
    for name, site in sites.items():
        target, mask = site["truth"], site["day_mask"]
        before = daily_loss(site["centre"], target, mask, scales)
        after = daily_loss(site["update"], target, mask, scales)
        gradients = loss_gradient(site, scales, shared["parameters"])
        directions = {}
        for label, vector in shared["directions"].items():
            projected = {
                metric: fsum(x * y for x, y in zip(gradient, vector, strict=True))
                for metric, gradient in gradients.items()
            }
            steps = []
            for pair in site["fd"][label]:
                minus = daily_loss(pair["minus"], target, mask, scales)
                plus = daily_loss(pair["plus"], target, mask, scales)
                half_step = pair["half_step"]
                slopes = [(minus, before), (before, plus), (minus, plus)]
                comparison = {
                    "half_step": half_step,
                    **{
                        side: {metric: (right[metric] - left[metric]) / (factor * half_step) for metric in METRICS}
                        for side, factor, (left, right) in zip(
                            ("left", "right", "central"), (1, 1, 2), slopes, strict=True
                        )
                    },
                }
                comparison["absolute_error"] = {
                    metric: abs(comparison["central"][metric] - projected[metric]) for metric in METRICS
                }
                steps.append(comparison)
            directions[label] = {"jvp": projected, "finite_differences": steps}
        by_site[name] = {"before": before, "after": after, "gradient": gradients, "directions": directions}

    components = [direction for site in by_site.values() for direction in site["gradient"].values()]
    gradient = [mean(axis) for axis in zip(*components, strict=True)]
    update_q = [-shared["step_length_q"] * value / hypot(*gradient) for value in gradient]
    total = {
        arm: mean(value for site in by_site.values() for value in site[arm].values()) for arm in ("before", "after")
    }
    by_metric = {
        arm: {metric: mean(site[arm][metric] for site in by_site.values()) for metric in METRICS}
        for arm in ("before", "after")
    }
    combined_directions = {}
    for label, direction in shared["directions"].items():
        step_rows = [site["directions"][label]["finite_differences"] for site in by_site.values()]
        combined_directions[label] = {
            "jvp": fsum(x * y for x, y in zip(gradient, direction, strict=True)),
            "finite_differences": [
                {
                    "half_step": per_site[0]["half_step"],
                    **{
                        key: mean(value for result in per_site for value in result[key].values())
                        for key in ("left", "right", "central")
                    },
                }
                for per_site in zip(*step_rows, strict=True)
            ],
        }
    return {
        "by_site": by_site,
        "by_metric": by_metric,
        "total": total,
        "gradient_q": gradient,
        "proposed_q": update_q,
        "scored_q": shared["update_q"],
        "directions": combined_directions,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, nargs="?", default=HERE / "pft14_gradient_cpu_pairs.json")
    args = parser.parse_args()
    table = read(args.table)
    historical = read(HERE / "pft14_gradient_annual_pairs.json")
    result = {
        "production_commit": table["production_commit"],
        "annual": annual_results(table["annual"], historical),
        "shared": shared_results(table["shared"]),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

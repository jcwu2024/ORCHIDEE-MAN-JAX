"""Exercise the complete comparison grid without fitting or opening any field data."""

import pytest

from research.monthly_coarse_graining import batch_summary as summary

DEV = ("163.0-101.0", "321.0-075.0", *"abcde")
MAIN = tuple("abcdefgh")


def test_all_repetitions_are_paired_once_and_training_costs_are_not_doubled():
    rows = dict(
        controls=[{}] * 8,
        learning=[{}] * 480,
        loss_change=[{}] * 24,
        work=[],
        overview=[],
        status=[],
        choices=[],
        endpoints=[],
        counts=[{}] * 480,
        attempts=[dict(last_clock=None)] * 4080,
        development=[{}] * 960,
    )
    models = {}
    for k in summary.review.GRID:
        family, task, seed, mode = k
        historical = summary.review.historical(k)
        prefix = int(task == "core29" and mode == "short" and seed != 17)
        steps, cases, years = (730, 1450, 8700) if task == "core29" else (1450, 2900, 17400)
        if mode == "more":
            steps, cases, years = steps // 2, cases // 2, years // 2
        elif mode == "extended":
            years = 24600
        times = {
            label + "_" + unit: 1
            for label in ("training", "build", "validation", "long", "review")
            for unit in ("cpu_s", "wall_s")
        }
        rows["work"].append(
            dict(
                **summary.tag(k),
                historical=historical,
                prefix_processes=prefix,
                prefix_cpu_s=prefix * 16261.0625 / 8,
                prefix_wall_s=prefix * 3000,
                updates=steps,
                examples=cases,
                years=years,
                **times,
                clipped=0,
                forecast_files=20,
                forecast_bytes=10,
                training_peak_mib=42,
            )
        )
        for b in summary.BACKENDS:
            meta = dict(**summary.tag(k), backend=b)
            models[*k, b] = {
                m: dict.fromkeys(DEV if m in ("A", "B", "D") else MAIN, 1.0) for m in summary.compare.METRICS
            }
            rows["overview"].append(dict(**meta, development_n=7))
            rows["status"].append(dict(**meta, site="failed", status="physical_failed"))
            for site in DEV:
                rows["status"].append(dict(**meta, site=site, status="ok"))
                for target in summary.repeat.choices.ARMS:
                    rows["choices"].append(
                        dict(
                            **meta,
                            site=site,
                            target=target,
                            own=target,
                            shared=target,
                            own_fit_delta=0,
                            own_future_delta=0,
                            shared_fit_delta=0,
                            shared_future_delta=0,
                        )
                    )
            for site in MAIN:
                rows["endpoints"].append(dict(**meta, role="main", site=site, status="ok", AGB_error=-1, BGB_error=1))
            for site in ("f1", "f2"):
                rows["endpoints"].append(
                    dict(**meta, role="additional", site=site, status="failed", AGB_error=None, BGB_error=None)
                )
    rows["terms"] = [{}] * (3 * len(rows["choices"]))
    rows["annual"] = [{}] * (48 * 120 * 8)
    rows["windows"] = [{}] * (24 * 120 * 8)
    rows["forecast"] = [{}] * (30 * 120 * 7)
    rows.update(summary.compare.tables(models, development=DEV, main=MAIN))
    rows["decisions"] = summary.decision.decision_rows(rows, DEV)
    rows["stocks"] = summary.decision.stock_rows(rows)
    rows["budget"] = summary.budget(rows)
    summary.validate_tables(rows)
    assert sum(r["training_cpu_s"] for r in rows["budget"] if not r["historical"]) == 32
    assert len([r for r in rows["decisions"] if r["evidence"] == "prior"]) == 128
    assert all(r["before_correct"] == r["after_correct"] == r["common"] for r in rows["decisions"])
    rows["work"][-1]["years"] += 1
    with pytest.raises(ValueError, match="budget"):
        summary.validate_tables(rows)
    rows["work"][-1]["years"] -= 1
    rows["choices"].pop()
    with pytest.raises(ValueError, match="missing decision"):
        summary.decision.decision_rows(rows, DEV)

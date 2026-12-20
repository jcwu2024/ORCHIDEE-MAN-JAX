"""Check the count definitions for every panel without opening experimental data."""

from itertools import product

import pytest

from research.monthly_coarse_graining import forecast_figure as figure


def fixture():
    rows = []
    for family, group, pred, residual, truth in product(
        figure.MODELS, figure.GROUPS, figure.METHODS, ("own", "shared"), ("base", "changed")
    ):
        sites = 6 if family == "attention" and group == "alloc" else 7
        n = sites * (1 if truth == "base" else 2)
        ties = int(residual == "own" and group == "mixed")
        stayed = 0 if truth == "base" else 1
        correct = n - ties - stayed - 1
        rows.append(
            dict(
                family=family,
                group=group,
                cohort="validation" if group == "mixed" else "weak",
                prediction=pred,
                residual=residual,
                truth=truth,
                reference_sites=7,
                complete_sites=sites,
                n=n,
                ties=ties,
                correct=correct,
                stayed=correct if truth == "base" else stayed,
                wrong_move=1,
            )
        )
    return rows


def test_three_panels_keep_original_denominators():
    rows = figure.extract(fixture())
    assert len(rows) == 120
    assert rows[0] == ("mixed", "m48", "base", "own", "finite", 5, 7, 1, 7)
    assert rows[2][5:] == (11, 14, 1, 7)
    assert rows[4][5:] == (12, 14, 0, 7)
    assert sum(r[-1] < 7 for r in rows) == 6
    assert not any(r[2:4] == ("base", "shared") for r in rows)


def test_missing_inconsistent_or_pooled_groups_are_rejected():
    rows = fixture()
    for bad in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            figure.extract(bad)
    for edit in (dict(cohort="weak"), dict(stayed=7), dict(n=9), dict(complete_sites=6, n=6, correct=4, stayed=4)):
        with pytest.raises(ValueError):
            figure.extract([dict(rows[0], **edit), *rows[1:]])

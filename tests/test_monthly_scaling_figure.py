import numpy as np
import pytest

from research.monthly_coarse_graining import response_summary, shared_score
from research.monthly_coarse_graining import scaling_figure as figure


def example():
    rows = [{"site": s} for s in ("a", "b", "c", "d", "e", "f", "g", "h")]
    x = np.ones((365, 6))
    models, fits = {}, {}
    for n in ("pair_zero", "pair_delta"):
        sites = {}
        for i, r in enumerate(rows):
            if i == 2:
                sites[r["site"]] = dict(status="physical_failed")
                continue
            p = x + (i if n == "pair_zero" else 7 - i) / 10
            score = shared_score.score(dict(base=x, up=2 * x), dict(base=p, up=2 * x))
            sites[r["site"]] = dict(status="ok", score=score)
        models[n] = dict(sites=sites, roster=dict(rows=rows))
        fits[n] = dict(fit=dict(step=1160))
    return dict(
        strict=dict(validation=models),
        comparison=dict(strict=dict(validation=response_summary.compare(models))),
        training=dict(fits=fits),
    )


def test_figure_uses_all_common_stations_original_order_and_actual_full_denominator():
    r = example()
    sites, x, omit, denom = figure.audit(r)
    assert sites == list("abdefgh") and denom == 8 and x.shape == (3, 7, 2)
    np.testing.assert_allclose(x[:, 0, 1], [0.7, 0.7, 0.35], rtol=1e-12)
    np.testing.assert_allclose(omit[:, 0], (x[:, 1:, 1] - x[:, 1:, 0]).mean(axis=1), atol=1e-14)
    r["comparison"]["strict"]["validation"]["contrast"]["A"]["leave_out"]["b"] += 0.1
    with pytest.raises(AssertionError):
        figure.audit(r)


def test_reject_incomplete_or_cherry_picked_models():
    r = example()
    r["training"]["fits"]["pair_delta"]["fit"]["step"] = 1131
    with pytest.raises(ValueError, match="last update"):
        figure.audit(r)

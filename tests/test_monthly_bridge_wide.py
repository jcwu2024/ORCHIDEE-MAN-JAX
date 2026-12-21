from types import SimpleNamespace

import numpy as np

from research.monthly_coarse_graining import bridge_swap, bridge_wide, daily_boundary


def test_factorial_conditional_on_unreplaced_temperature():
    out = bridge_wide.factorial({0: 10.0, 1: 7.0, 2: 11.0, 3: 2.0})
    assert out["W"] == 3.0
    assert out["Q"] == -1.0
    assert out["joint"] == 8.0
    assert out["interaction"] == 6.0
    assert out["shapley_W"] == 6.0
    assert out["shapley_Q"] == 2.0


def test_training_roster_preserves_order_and_existing_long_sites():
    long = tuple(k + ".0-001.0" for k in bridge_swap.SITES)
    other = [f"{k + 400:03}.0-001.0" for k in range(50)]
    rows = [*other[:10], *long, *other[10:]]
    data = SimpleNamespace(extended=long, rows=dict.fromkeys(rows))
    assert bridge_wide.chosen_sites(data) == other


def test_intervention_checks_only_the_selected_boundaries():
    h = np.ones((2, 48)) * 0.5
    q = h * 0.02
    g = h * 0.8
    t = np.ones((2, 48, 11)) * 298
    w = np.ones_like(t) * 0.5
    roots = np.ones((2, 11)) / 11
    us = roots * 0.8
    z = dict(
        humrel=h,
        qsurf=q,
        growth=g,
        stempdiag=t,
        shumdiag=w,
        roots=roots,
        us=us,
        next_humrel=h[:, -1],
        next_qsurf=q[:, -1],
    )
    # In W-only, q and T can differ freely; they are not part of this control.
    fields = daily_boundary.Fields(h, q * 2, g, t + 1, w)
    out = (None, fields, h[:, -1], q[:, -1] * 2, roots, us, None, None, None)
    control = bridge_wide.intervention_control(z, out, 1)
    assert all(r["mismatch"] == 0 for r in control.values())
    assert "qsurf" not in control and "stempdiag" not in control
    control = bridge_wide.intervention_control(z, out, 3)
    assert control["qsurf"]["mismatch"] == q.size
    assert control["next_qsurf"]["mismatch"] == len(q)

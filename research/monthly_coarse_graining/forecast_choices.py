"""Fixed finite and local-linear three-way choices, using the same physical residual scales."""

import numpy as np

from . import daily_inverse, independent_response, response_choices
from .daily_labels import ARMS as ORDINARY
from .delivery_capture import verify
from .panel_directions import ARMS as SINGLE

GROUPS = {
    "mixed": response_choices.ARMS,
    **{axis: ("base", *independent_response.PAIRS[axis][:2]) for axis in independent_response.FIXED},
}
MULTIPLIERS = {**ORDINARY, **SINGLE}


def _project(data, aliases, window):
    """Map each selected group to the three original choice keys."""
    observations = {}
    for alias, arm in aliases.items():
        values = np.asarray(data[arm][window])
        verify(values.shape == (1095, 6) and np.isfinite(values).all(), "finite three-year trajectory")
        observations[alias] = np.asarray(daily_inverse.observe(values))
    return observations


def evaluate(group, physical, hybrid, jacobian):
    """Compare finite and linear choices before inspecting the future physical trajectory.

    Each choice uses that target's physical observation scales in the fitting
    window. The future delta is a diagnostic scored against the selected
    target's physical future using its own scales. Linear-response errors
    instead use the original physical base scales.
    """
    verify(group in GROUPS, "unknown forecast direction group")
    arms = GROUPS[group]
    verify(set(arms) <= physical.keys() and set(arms) <= hybrid.keys(), "incomplete direction group")
    verify(
        all(data[arm].shape == (2190, 6) for data in (physical, hybrid) for arm in arms),
        "six complete no-leap years",
    )
    jacobian = np.asarray(jacobian)
    verify(jacobian.shape == (78, 4) and np.isfinite(jacobian).all(), "finite observation multiplier Jacobian")
    aliases = dict(zip(response_choices.ARMS, arms, strict=True))
    fit = _project(physical, aliases, independent_response.WINDOWS["first_three"])
    finite = _project(hybrid, aliases, independent_response.WINDOWS["first_three"])

    linear_changes = {key: jacobian @ (np.asarray(MULTIPLIERS[arm]) - 1.0) for key, arm in aliases.items()}
    linear = {key: finite["base"] + change for key, change in linear_changes.items()}

    ranked = {}
    for target in response_choices.ARMS:
        for name, candidate in (("finite", finite), ("linear", linear)):
            ranked[target, name], _ = response_choices.separate(fit, candidate, target)

    # The choices above depend exclusively on the fit window. No hybrid future
    # forecast is needed to assess the chosen parameter in the physical model.
    later = _project(physical, aliases, independent_response.WINDOWS["last_three"])
    choices = []
    for (target, prediction), ranking in ranked.items():
        for residual in ("own", "shared"):
            selected = ranking[residual]
            choices.append(
                dict(
                    target=aliases[target],
                    prediction=prediction,
                    residual=residual,
                    selected=aliases.get(selected, selected),
                    fit_delta=response_choices.change_in_physics(fit, target, selected),
                    future_delta=response_choices.change_in_physics(later, target, selected),
                )
            )
    sigma = daily_inverse.normalize(fit["base"])
    verify(sigma.shape == (78,) and np.isfinite(sigma).all() and (sigma > 0).all(), "physical base scales")
    errors = []
    for key, arm in aliases.items():
        if key == "base":
            continue
        p = fit[key] - fit["base"]
        h = finite[key] - finite["base"]
        g = linear_changes[key]
        errors.append(
            dict(
                arm=arm,
                linear_hybrid_l2=float(np.linalg.norm((g - h) / sigma)),
                hybrid_physical_l2=float(np.linalg.norm((h - p) / sigma)),
                linear_physical_l2=float(np.linalg.norm((g - p) / sigma)),
            )
        )
    return dict(choices=choices, errors=errors)

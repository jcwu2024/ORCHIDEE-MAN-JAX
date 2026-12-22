"""B28 response comparisons from the same 48-year observation vectors."""

import numpy as np

MODELS = ("physics", "joint20-43", "joint20-71")
STEPS = (1e-6, 1e-2)
SIGNS = (-1, 1)
FIRST_YEAR = 1963
YEARS = 48
NOBS = YEARS * 26
MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
ANNUAL_FIELDS = ("GPP", "Ra", "AGB", "BGB")


def array(value, shape, label):
    if value is None:
        return None
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"invalid {label}: expected finite values of shape {shape}")
    return value


def availability(model, reference, count):
    """Keep every planned row, even when one or both inputs are absent."""
    model_count = count if model is not None else 0
    reference_count = count if reference is not None else 0
    if model_count and reference_count:
        status = "ok"
    elif model_count:
        status = "missing_reference"
    elif reference_count:
        status = "missing_model"
    else:
        status = "missing_both"
    return dict(
        n_expected=count,
        n_model=model_count,
        n_reference=reference_count,
        n_paired=min(model_count, reference_count),
        status=status,
    )


def norm(vector):
    # Scaling first preserves small nonzero norms without a zero tolerance.
    largest = np.max(np.abs(vector))
    if largest == 0:
        return 0.0
    return float(largest * np.linalg.norm(vector / largest))


def compare(model, reference, sigma, cotangent):
    """L2 and cosine use z/sigma; the fixed projection acts on original z."""
    x = None if model is None else model / sigma
    y = None if reference is None else reference / sigma
    result = availability(model, reference, NOBS)
    result.update(
        norm_model=None if x is None else norm(x),
        norm_reference=None if y is None else norm(y),
        absolute_l2=None,
        relative_l2=None,
        cosine=None,
        model_projection=None if model is None else float(cotangent @ model),
        reference_projection=None if reference is None else float(cotangent @ reference),
        projection_error=None,
    )
    if x is not None and y is not None:
        nx, ny = result["norm_model"], result["norm_reference"]
        result["absolute_l2"] = norm((model - reference) / sigma)
        if ny > 0:
            result["relative_l2"] = result["absolute_l2"] / ny
            if nx > 0:
                result["cosine"] = float(np.clip((x / nx) @ (y / ny), -1.0, 1.0))
        result["projection_error"] = float(cotangent @ (model - reference))
    if any(isinstance(value, float) and not np.isfinite(value) for value in result.values()):
        raise ValueError("nonfinite vector comparison")
    return result


def subtract(left, right):
    return None if left is None or right is None else left - right


def column(matrix, axis):
    return None if matrix is None else matrix[:, axis]


def read_inputs(data):
    if set(data) - set(MODELS):
        raise ValueError("unregistered B28 model")
    keys = {(axis, step, sign) for axis in range(4) for step in STEPS for sign in SIGNS}
    rows = {}
    for name in MODELS:
        item = data.get(name) or {}
        sides = item.get("sides") or {}
        if set(sides) - keys:
            raise ValueError(f"unregistered B28 perturbation for {name}")
        base = array(item.get("base"), (NOBS,), f"{name} base")
        jac = array(item.get("jac"), (NOBS, 4), f"{name} JVP")
        observed = {key: array(sides.get(key), (NOBS,), f"{name} side {key}") for key in keys}
        changes = {key: subtract(value, base) for key, value in observed.items()}
        finite = {}
        for axis in range(4):
            for step in STEPS:
                delta = subtract(observed[axis, step, 1], observed[axis, step, -1])
                finite[axis, step] = None if delta is None else delta / (2 * step)
        rows[name] = dict(base=base, jac=jac, sides=observed, changes=changes, finite=finite)
    return rows


def comparison_rows(rows, sigma, cotangent, params):
    result = []

    def add(kind, model, reference, quantity, ref_quantity, axis, step, x, y):
        row = dict(
            kind=kind,
            model=model,
            reference=reference,
            quantity=quantity,
            reference_quantity=ref_quantity,
            axis=axis,
            parameter=None if axis is None else params[axis],
            step=step,
        )
        result.append(row | compare(x, y, sigma, cotangent))

    for name, item in rows.items():
        for axis in range(4):
            for step in STEPS:
                add(
                    "local_ad_fd",
                    name,
                    name,
                    "jvp",
                    "fd",
                    axis,
                    step,
                    column(item["jac"], axis),
                    item["finite"][axis, step],
                )
        if name == "physics":
            continue
        physical = rows["physics"]
        for axis in range(4):
            add(
                "physical_jvp",
                name,
                "physics",
                "jvp",
                "jvp",
                axis,
                None,
                column(item["jac"], axis),
                column(physical["jac"], axis),
            )
            for step in STEPS:
                add(
                    "physical_fd",
                    name,
                    "physics",
                    "fd",
                    "fd",
                    axis,
                    step,
                    item["finite"][axis, step],
                    physical["finite"][axis, step],
                )
        add("baseline", name, "physics", "base", "base", None, None, item["base"], physical["base"])
    return result


def annual(vector):
    """Annual accumulated flux responses and year-end stock responses in original units."""
    if vector is None:
        return None
    years = vector.reshape(YEARS, 26)
    return np.column_stack((years[:, :12] @ MONTH_DAYS, years[:, 12:24] @ MONTH_DAYS, years[:, 24:]))


def value_at(values, index):
    return None if values is None else float(values[index])


def annual_rows(key, model, physical):
    result = []
    for i in range(YEARS):
        row = key | dict(year=FIRST_YEAR + i) | availability(model, physical, len(ANNUAL_FIELDS))
        for j, field in enumerate(ANNUAL_FIELDS):
            x, y = value_at(model, (i, j)), value_at(physical, (i, j))
            row.update({field + "_model": x, field + "_physics": y, field + "_error": subtract(x, y)})
        result.append(row)
    return result


def direction(value):
    return None if value is None else int(np.sign(value))


def stock_rows(key, model, physical):
    result = []
    for period, window in (("1987-2010_mean", slice(24, 48)), ("2010_end", slice(47, 48))):
        count = window.stop - window.start
        for field, j in (("AGB", 2), ("BGB", 3)):
            x = None if model is None else float(model[window, j].mean())
            y = None if physical is None else float(physical[window, j].mean())
            dx, dy = direction(x), direction(y)
            error = subtract(x, y)
            mean_absolute_error, direction_matches = None, None
            direction_count = 0
            if model is not None and physical is not None:
                a, b = model[window, j], physical[window, j]
                mean_absolute_error = float(np.abs(a - b).mean())
                direction_count = int(np.count_nonzero(b))
                direction_matches = int(np.count_nonzero((b != 0) & (np.sign(a) == np.sign(b))))
            result.append(
                key
                | dict(
                    period=period,
                    stock=field,
                    model_change=x,
                    physical_change=y,
                    signed_error=error,
                    absolute_error=None if error is None else abs(error),
                    mean_absolute_error=mean_absolute_error,
                    model_direction=dx,
                    physical_direction=dy,
                    direction_match=None if dx is None or dy in (None, 0) else dx == dy,
                    n_direction_defined=direction_count,
                    n_direction_match=direction_matches,
                )
                | availability(model, physical, count)
            )
    return result


def tables(data, sigma, cotangent, params):
    """Planned B28 rows, with each missing base, JVP or perturbation retained.

    Derivatives are in the four parameter-multiplier coordinates. Relative
    L2 uses the reference norm; the sign of all errors is model minus reference.
    Side changes subtract each model's own base. Physical rows in the side
    tables use the physical change itself as their labeled reference.
    """
    if len(params) != 4 or any(not isinstance(p, str) or not p for p in params) or len(set(params)) != 4:
        raise ValueError("expected four distinct parameter names")
    sigma = array(sigma, (NOBS,), "sigma")
    cotangent = array(cotangent, (NOBS,), "cotangent")
    if sigma is None or np.any(sigma <= 0) or cotangent is None or not np.any(cotangent):
        raise ValueError("expected positive sigma and nonzero cotangent")
    rows = read_inputs(data)
    result = dict(
        comparisons=comparison_rows(rows, sigma, cotangent, params),
        finite_changes=[],
        stock_changes=[],
        annual_responses=[],
    )
    physical = rows["physics"]
    for name, model in rows.items():
        for axis in range(4):
            for step in STEPS:
                for sign in SIGNS:
                    side = axis, step, sign
                    key = dict(model=name, reference="physics", axis=axis, parameter=params[axis], step=step, sign=sign)
                    x, y = model["changes"][side], physical["changes"][side]
                    result["finite_changes"].append(
                        key
                        | dict(
                            base_available=model["base"] is not None,
                            side_available=model["sides"][side] is not None,
                            physical_base_available=physical["base"] is not None,
                            physical_side_available=physical["sides"][side] is not None,
                        )
                        | compare(x, y, sigma, cotangent)
                    )
                    yearly, physical_yearly = annual(x), annual(y)
                    result["stock_changes"].extend(stock_rows(key, yearly, physical_yearly))
                    result["annual_responses"].extend(annual_rows(key, yearly, physical_yearly))
    return result

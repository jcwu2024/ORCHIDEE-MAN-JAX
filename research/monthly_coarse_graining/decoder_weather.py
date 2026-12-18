"""Half-hour effective weather from the stage-replay Teacher observations.

The first nine columns follow DAILY_FIELDS.csv in driver-input units. The
compiled forcing payload converts pressure to hPa and precipitation to kg/m²
per step (driver/orchestration.py:11713–11725). The driver uses u=Wind_N and
v=Wind_E (driver/domain.py:452–460). Restore the native units and ordering here.
"""

import numpy as np

COLUMNS = (
    "Tair",
    "PSurf",
    "Qair",
    "Wind_E",
    "Wind_N",
    "SWdown",
    "LWdown",
    "Rainf",
    "Snowf",
    "sin_time",
    "cos_time",
    "sin_doy",
    "cos_doy",
)


def weather(f):
    """Return [days, 48, 13] float64 inputs in the paper's noleap calendar.

    Each row uses only its corresponding already-interpolated atmospheric
    inputs and absolute source clock. Intraday phase is at the half-hour
    midpoint used by the driver's solar angles. Annual phase uses the
    zero-based calendar date of the interval, with Jan 1 at phase zero.
    """
    istp = np.asarray(f["istp"])
    if istp.ndim != 2 or istp.shape[0] == 0 or istp.shape[1] != 48:
        raise ValueError("istp must have shape [days, 48] with at least one day")
    if (
        istp.dtype.kind not in "iu"
        or np.any(istp <= 0)
        or (istp[0, 0] - 1) % 48 != 0
        or not np.all(np.diff(istp.ravel()) == 1)
    ):
        raise ValueError("istp must be consecutive positive integer steps starting at a day boundary")

    def field(key):
        value = np.asarray(f[key], dtype=np.float64)
        if value.shape != istp.shape or not np.isfinite(value).all():
            raise ValueError(f"{key} must be finite with shape {istp.shape}")
        return value

    step = istp - 1
    time = 2 * np.pi * ((step % 48) + 0.5) / 48
    doy = 2 * np.pi * ((step // 48) % 365) / 365
    return np.stack(
        (
            field("t2m"),
            field("pb") * 100.0,
            field("qair"),
            field("v"),
            field("u"),
            field("swdown"),
            field("lwdown"),
            field("rain") / 1800.0,
            field("precip_snow") / 1800.0,
            np.sin(time),
            np.cos(time),
            np.sin(doy),
            np.cos(doy),
        ),
        axis=-1,
    )

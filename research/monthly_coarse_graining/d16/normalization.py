"""Stream statistics for approved training windows only. Units and channels match daily_boundary."""

import numpy as np

from ..delivery_capture import verify

UNITS = {
    "weather": [
        "K",
        "Pa",
        "kg/kg",
        "m/s (v)",
        "m/s (u)",
        "W/m2 SW",
        "W/m2 LW",
        "log1p(mm/step)",
        "sin_time",
        "cos_time",
        "sin_day",
        "cos_day",
        "ppm CO2",
    ],
    "humidity": "kg/kg, step-end qsurf minus same-step qair",
    "temperature": "K, stempdiag layers 1..11",
    "stock": "Mg dry matter/ha",
    "flux": "gC/m2/day",
    "clock": "1800 s, 365 days/year, 1961-2010",
}
FLOORS = (np.array([1.0, 10.0, 0.0001, 0.1, 0.1, 1.0, 1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 20.0]), 0.001, 1.0)


def values(example):
    met = example.days.met
    verify(met.shape[-1] == 13 and not met[..., 8].any() and (met[..., 7] >= 0).all(), "weather schema")
    air = example.days.air
    x = np.concatenate((met[..., :7], np.log1p(1800 * met[..., 7:8]), met[..., 9:], air.ccanopy[..., None]), axis=-1)
    return x, example.target.qsurf - air.qair, example.target.soil_k


def moments(x):
    n = x.shape[0] * x.shape[1]
    data = x.reshape((n, *x.shape[2:]))
    verify(n > 0 and np.isfinite(data).all(), "statistics input")
    mu = data.mean(0, dtype=np.float64)
    return n, mu, np.square(data - mu).sum(0, dtype=np.float64)


def merge(a, b):
    if a is None:
        return b
    n, m, s = a
    k, v, t = b
    diff = v - m
    return n + k, m + diff * (k / (n + k)), s + t + np.square(diff) * (n * k / (n + k))


class Streaming:
    def __init__(self, training):
        self.allowed = set(training)
        self.seen = set()
        self.parts = [None] * 3

    def add(self, key, example):
        site, first = key
        verify(site in self.allowed and key not in self.seen, "non-training or repeated window")
        verify(int(example.initial.clock) == (first - 1961) * 17520, "statistics clock")
        arrays = values(example)
        for i, v in enumerate(arrays):
            verify(v.shape == (1825, 48) + ((13,), (), (11,))[i], "normalization shape")
            self.parts[i] = merge(self.parts[i], moments(v))
        self.seen.add(key)

    def freeze(self, keys):
        verify(self.seen == set(map(tuple, keys)) and len(self.seen) == len(keys) > 0, "statistics membership")
        result = []
        for (n, mu, total), floor in zip(self.parts, FLOORS, strict=True):
            verify(n == 87600 * len(keys), "observations")
            sd = np.maximum(floor, np.sqrt(total / n))
            verify(np.isfinite(mu).all() and np.isfinite(sd).all(), "statistics")
            result.append([mu.tolist(), sd.tolist()])
        return result

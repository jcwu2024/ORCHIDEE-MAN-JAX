"""Lossless, array-local byte filters for D5 data read many times on CPUs.

These are integer transforms on IEEE-754 bit patterns. There is no rounding,
casting to low precision, dependence on another arm or reference to future
years. The original archive remains the numerical authority.
"""

import numpy as np

from .delivery_capture import verify

FORMAT = "D5-cache-2"
RAW = "D5-cache-1"
PREFIX = "bits__"


def order(name):
    if name == "stempdiag":
        return 2
    if name == "qsurf" or name.startswith("half."):
        return 1
    return 0


def lanes(x):
    return x.shape[-1] if x.ndim == 3 else 1


def encode(name, x):
    if x.dtype != np.dtype("<f8") or x.ndim not in (1, 2, 3) or not x.size:
        raise ValueError("float64 time series required")
    # Keep the shape in the array header. Every column is differenced in
    # unsigned arithmetic independently, with its initial value retained.
    words = np.ascontiguousarray(x).view("<u8").reshape(-1, lanes(x)).T.copy()
    for _ in range(order(name)):
        np.subtract(words[:, 1:], words[:, :-1], out=words[:, 1:])
    return words.view(np.uint8).reshape(-1, 8).T.copy().reshape((8, *x.shape))


def decode(name, x):
    verify(x.dtype == np.uint8 and x.ndim in (2, 3, 4) and x.shape[0] == 8 and x.size, "packed byte schema")
    shape = x.shape[1:]
    words = x.reshape(8, -1).T.copy().view("<u8").reshape(lanes(x[0]), -1)
    for _ in range(order(name)):
        np.cumsum(words, axis=1, dtype=np.uint64, out=words)
    result = words.T.copy().reshape(shape).view("<f8")
    verify(np.isfinite(result).all(), "non-finite decoded values")
    return result


def pack(fields):
    out = {}
    for k, x in fields.items():
        verify(not k.startswith(PREFIX), "reserved prefix")
        if x.dtype == np.dtype("<f8") and x.ndim in (1, 2, 3) and x.size:
            verify(np.isfinite(x).all(), "non-finite source")
            y = encode(k, x)
            np.testing.assert_array_equal(decode(k, y).view("<u8"), x.view("<u8"))
            out[PREFIX + k] = y
        else:
            out[k] = x
    return out


def unpack(fields):
    out = {}
    for k, x in fields.items():
        key = k.removeprefix(PREFIX)
        verify(key and not key.startswith(PREFIX) and key not in out, "ambiguous packed key")
        out[key] = decode(key, x) if key != k else x
    return out

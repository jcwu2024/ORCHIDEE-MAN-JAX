"""Restart files are numeric and key-checked. A different weight or batch identity is an error."""

import json
from hashlib import sha256

import numpy as np

from ..delivery_capture import verify


def fingerprint(fields):
    digest = sha256()
    for key, x in sorted(fields.items()):
        value = np.asarray(x)
        verify(value.dtype.kind in "biuf" and np.isfinite(value).all(), key)
        digest.update(json.dumps([key, value.shape, value.dtype.str], separators=(",", ":")).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def save(path, state, context):
    from ..compact_package import flatten, save_npz

    fields = flatten(state)
    fields["context"] = np.frombuffer(json.dumps(context, sort_keys=True).encode(), dtype=np.uint8)
    return save_npz(path, fields)


def restore(path, pin, context):
    from ..compact_carbon import CompactCarbonState
    from ..compact_package import read_npz
    from .exchange import Boundary
    from .model import State

    fields = read_npz(path, pin)
    verify(fields.pop("context").tobytes() == json.dumps(context, sort_keys=True).encode(), "restart binding")

    def take(prefix, cls):
        return cls(*(fields.pop(prefix + "." + name) for name in cls._fields))

    plant, boundary = take("plant", CompactCarbonState), take("boundary", Boundary)
    state = State(plant, boundary, fields.pop("inundation"), fields.pop("clock"))
    verify(not fields and all(np.isfinite(a).all() for a in (*plant, *boundary, *state[2:])), "state schema")
    np.testing.assert_array_equal(state.clock, context["clocks"])
    return state

import numpy as np
import pytest

from research.monthly_coarse_graining import multisoil_filters as codec


@pytest.mark.parametrize("name", ["roots", "half.pb", "stempdiag"])
@pytest.mark.parametrize("shape", [(1,), (3, 48), (8, 48, 11)])
def test_lossless(name, shape):
    x = np.random.default_rng(815).standard_normal(shape)
    x.flat[0] = -0.0
    if x.size > 1:
        x.flat[-1] = np.nextafter(0.0, 1.0)
    a = x[::-1]
    source = a.copy()
    raw = {name: a, "clock": np.arange(shape[0], dtype=np.int64)}
    restored = codec.unpack(codec.pack(raw))
    assert restored.keys() == raw.keys()
    for value in (restored[name], a):
        assert value.tobytes() == source.tobytes()
    np.testing.assert_array_equal(raw["clock"], restored["clock"])


def test_bad_payload_and_alias():
    with pytest.raises(ValueError):
        codec.decode("stempdiag", np.zeros((7, 8), np.uint8))
    with pytest.raises(ValueError):
        codec.pack({"qsurf": np.array([np.inf])})
    fields = codec.pack({"qsurf": np.zeros(1)})
    with pytest.raises(ValueError):
        codec.unpack(fields | {"qsurf": np.zeros(1)})

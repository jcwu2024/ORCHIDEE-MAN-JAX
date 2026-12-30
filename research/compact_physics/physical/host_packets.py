"""Read only hash-pinned, original JAX packet archives as NumPy tables.

No array dispatch, integration or compilation by this reader.
This is a format reader for the project's own signed archives, not a general
purpose unpacker for untrusted pickle data.
"""

import io
import pickle

import numpy as np

from research.monthly_coarse_graining.delivery_capture import sha, verify


def array(fun, args, arr_state, aval_state):
    verify(fun is np._core.multiarray._reconstruct and args[0] is np.ndarray, "NumPy storage required")
    result = fun(*args)
    result.__setstate__(arr_state)
    verify(result.dtype.kind in "biuf" and result.nbytes < 2**22, "nonnumeric checkpoint")
    return result


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        from jax_orchidee.driver.orchestration import DriverPreviousStepStatePacket
        from jax_orchidee.driver.source_clock import SourceClockBinding, SourceClockRuntime
        from jax_orchidee.stomate.soilcarbon_kernels import AltCalcDocResult

        allowed = {
            ("jax._src.array", "_reconstruct_array"): array,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy._core.numeric", "_frombuffer"): np._core.numeric._frombuffer,
            ("numpy.core.numeric", "_frombuffer"): np._core.numeric._frombuffer,
            ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy._core.multiarray", "scalar"): np._core.multiarray.scalar,
            ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
        }
        for t in (DriverPreviousStepStatePacket, SourceClockBinding, SourceClockRuntime, AltCalcDocResult):
            allowed[t.__module__, t.__name__] = t
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"unexpected archive class {module}.{name}")
        return allowed[module, name]


def read(path, token):
    from jax_orchidee.driver.orchestration import DriverPreviousStepStatePacket

    verify(path.resolve(strict=True) == path and path.stat().st_size < 2**22, "not a project packet")
    data = path.read_bytes()
    verify(sha(data) == token, "packet checksum")
    packet = Reader(io.BytesIO(data)).load()
    verify(isinstance(packet, DriverPreviousStepStatePacket), "wrong packet type")
    return packet

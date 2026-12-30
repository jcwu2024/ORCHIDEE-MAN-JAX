"""Local-only recovery of D15 A endpoints under the original producer's binary64 cosine table.

The 6900 cosines are computed separately on test03 using the production glibc 2.35
wrapper, with no model, archive, checkpoint or recorded learning rate as input.
The original learning_rate formula and exact train.validate checks remain in force.
"""

import argparse
import base64
import json
import math
import struct
import zlib
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from . import d15_archive as archive
from . import d15_plan as plan
from .delivery_capture import verify

LIBM = "df621c68dbfed7e843434ef2faedb9f4d4b0543ad161e9a55eaf4d4ce2443176"
ARGUMENTS = "1730fe9b45e354f3e5462c47a5fd29a5a825f70002294a6c4539098c5521faad"
COSINES = "96a13a25d26748ccbf4bf3a9453860d56359a515a99d53b99934f41f2a1577ea"
RATES = "8bf6ae64d19e1f4d3d212867c7bd39c1bc7a55190b9424ea715daee1cc09c100"


def digest(values):
    return sha256(struct.pack("<6900d", *values)).hexdigest()


@contextmanager
def producer_math(path):
    """Scope the Linux cos implementation to one offline recovery process. No approximate equality."""
    ref = json.loads(path.read_bytes())
    verify(
        plan.math is math
        and plan.TOTAL == ref["n"] == 6900
        and ref["lib_sha"] == LIBM
        and ref["version"] == "3.11.15"
        and ref["platform"].endswith("glibc2.35"),
        "D15 producer math environment",
    )
    raw = zlib.decompress(base64.b64decode(ref["table"], validate=True))
    verify(sha256(raw).hexdigest() == ref["cos_sha"] == COSINES, "cosine table")
    xs = [math.pi * k / (plan.TOTAL - 1) for k in range(plan.TOTAL)]
    verify(digest(xs) == ref["argument_sha"] == ARGUMENTS, "cosine arguments")
    lookup = dict(zip(xs, struct.unpack("<6900d", raw), strict=True))
    # Only d15_plan's host-side cos is platform-specific. Never alter the math
    # module, training implementation, serialized rows or optimizer tensors.
    plan.math = SimpleNamespace(pi=math.pi, isfinite=math.isfinite, cos=lookup.__getitem__)
    try:
        rates = [plan.learning_rate(k) for k in range(plan.TOTAL)]
        verify(digest(rates) == ref["rates_sha"] == RATES, "full producer learning-rate schedule")
        yield
    finally:
        plan.math = math


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=[k for k in plan.STAGES if k.startswith("A")])
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--nas", type=Path, required=True)
    p.add_argument("--recover-only", action="store_true")
    a = p.parse_args()
    if not a.recover_only:
        archive.receive(a.home, a.nas, a.group)
    with producer_math(a.home / "clock-linux-01" / "clock.json"):
        print("Exact D15 host log schedule", RATES, flush=True)
        archive.recover(a.nas, a.group, a.home / "review")


if __name__ == "__main__":
    main()

"""Isolate the earliest archived training snowfall using unmodified full JAX only."""

from .. import experiment
from .trace import snow

if __name__ == "__main__":
    experiment.execute(snow, cases=("329.0-053.0", "319.0-057.0"))

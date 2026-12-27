"""Extend the same 1964 control back to the first warm day after day 25."""

from functools import partial

from .. import experiment
from .dry_native import PREFIX, run

if __name__ == "__main__":
    experiment.execute(partial(run, panels=PREFIX), cases=("247.0-113.0",), years=(1964,), candidate=True)

"""C1 reuses B15 physical gates in isolated supervisor and label processes."""

import os
from contextlib import contextmanager

from . import bridge_expand_reference as engine
from . import bridge_scale_roster as roster
from .delivery_capture import verify

SOURCES = tuple(dict.fromkeys((*engine.SOURCES, *roster.SOURCES, "bridge_scale_teacher", "bridge_scale_labels")))


@contextmanager
def binding():
    # Use only in a dedicated single-threaded supervisor/reader. All aliases are
    # restored even after an interruption. The B15 roster remains sealed on disk.
    original = engine.roster, engine.plan_contract, engine.SOURCES, engine.labels.stage_adapter
    verify(original[0] is roster.prior, "C1 requires unmodified B15 registration")

    @contextmanager
    def registered_labels(args):
        with original[3](args):
            old = engine.teacher.stage_spec

            def command(options, row, attempt, stage):
                module, flags, marker = old(options, row, attempt, stage)
                if stage == "labels":
                    verify(module == "bridge_expand_labels", "C1 label worker binding")
                    module = "bridge_scale_labels"
                return module, flags, marker

            engine.teacher.stage_spec = command
            try:
                yield
            finally:
                engine.teacher.stage_spec = old

    engine.roster, engine.plan_contract, engine.SOURCES, engine.labels.stage_adapter = (
        roster,
        roster.plan_contract,
        SOURCES,
        registered_labels,
    )
    try:
        yield
    finally:
        engine.roster, engine.plan_contract, engine.SOURCES, engine.labels.stage_adapter = original


def supervise(args):
    import psutil

    args.root, args.cache, args.output = (p.resolve() for p in (args.root, args.cache, args.output))
    verify(
        args.root == engine.DATA_ROOT.resolve() and args.output == (args.root / roster.OUTPUT).resolve(),
        "C1 teacher scope",
    )
    p = psutil.Process()
    p.cpu_affinity([args.cpu])
    verify(p.cpu_affinity() == [args.cpu] and all(os.getenv(k) == v for k, v in engine.ENV.items()), "C1 CPU and x64")
    with binding():
        engine.supervise(args)


if __name__ == "__main__":
    supervise(engine.options())

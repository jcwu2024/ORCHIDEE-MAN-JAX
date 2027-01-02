"""Remote host-only dry scheduling test. No simulation, updates, or production files.

Exercise the actual epoch loop, prefetch, checkpoint-boundary decisions and
paired validation reporting using synthetic cursors and archived validation
table arithmetic. Nothing from this test can be promoted as an endpoint.
"""

import copy
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread, main_thread
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from ..d16 import panel
from ..d17 import evaluate, split, train
from ..d17.split import require
from . import campaign, plan, spec, stream, validation
from . import state as fs


class FixtureInterrupt(Exception):
    pass


def trial(home, archive):
    """Interrupt once after one complete epoch + three segments. Resume without duplication."""
    require(home.name.startswith("d19-fixture-") and not list(home.iterdir()), "temporary fixture only")
    val = NS(stations=split.groups()["validation"])
    db = NS(stations=split.groups()["train"])
    seen = []
    checkpoints = {}
    visits = []
    interrupted = False
    first = NS(step=0, weights=0)
    runner = NS(initial=first, carry=None, unpack=int, norm=None, build=None)
    binding = dict(
        kind="D19-01",
        mode="fit",
        smoke=[],
        width=32,
        evaluation_batch=16,
        source_weights=spec.BASE["weight_sha256"],
        fresh="p0",
    )

    def load(_, keys):
        require(current_thread() is not main_thread(), "async read")
        return keys, dict(
            attempted=list(map(list, keys)),
            supported=list(map(list, keys)),
            failed=[],
            effective=len(keys),
            loss=0.1,
            gradient=0.1,
        )

    def step(runner, opt, keys, row, previous, seen_count, failed):
        nonlocal interrupted
        s = opt.step
        if s == 173 and not interrupted:
            interrupted = True
            raise FixtureInterrupt()
        require(s == len(seen) and not failed, "repeated or dropped step")
        require(runner.carry == (None if s % 10 == 0 else [k[0] for k in keys]), "lane continuation")
        require(not s % 10 or previous["step"] == s, "previous segment")
        require(seen_count == sum(len(x) for x in seen[(s // 170) * 170 :]), "window count")
        seen.append(keys)
        row.update(step=s + 1, before=f"p{s}", after=f"p{s + 1}")
        return NS(step=s + 1, weights=s + 1), [k[0] for k in keys]

    def save(_, config, e, rows, state, carry):
        require(state.step == 170 * (e - 1) + len(rows) and (carry is None) == (len(rows) % 10 == 0), "prefix")
        meta = dict(epoch=e, final=len(rows) == 170, optimizer=f"p{state.step}", sha256=f"fixture-{state.step}")
        rec = dict(epoch=e, rows=rows.copy(), audit=dict(attempted=sum(len(r["attempted"]) for r in rows)))
        checkpoints[e] = (state, carry, rec, meta)
        if meta["final"]:
            train.sealed(home / f"epoch-{e:02}.json", meta)
        (home / "head.json").touch()
        return meta

    def validate(_, forecast, endpoint):
        visits.append(endpoint)
        # Use the original rows only to test serialization of the unchanged scoring rule.
        rows = copy.deepcopy(archive["rows"])
        for r in rows.values():
            r["receipts"] = ["fixture"] * 10
            if endpoint:
                ref, x = map(np.asarray, (r["reference"], r["predicted"]))
                r["predicted"] = (ref + (x - ref) * (1.0 - endpoint / 1000.0)).tolist()
                r["metrics"] = panel.stocks(r["reference"], r["predicted"])
        result = evaluate.summarize(rows)
        return dict(
            **result, training_probe=False, times=[0] * 5, process={"fixture": dict(n=1, bias=0.0, mae=float(endpoint))}
        )

    def count(_, e, rows):
        return dict(eligible=sum(r["effective"] for r in rows), isolated=0)

    with ExitStack() as stack:

        def replace(mod, k, fn):
            stack.enter_context(patch.object(mod, k, fn))

        replace(validation, "Validation", lambda: val)
        replace(validation, "Forecast", lambda *args: None)
        replace(validation, "assess", validate)
        replace(campaign, "guard", lambda *args: None)
        replace(stream.workflow, "read_batch", load)
        replace(stream, "attempt", step)
        replace(plan, "verify_epoch", count)
        replace(fs, "save", save)
        replace(fs, "restore", lambda *args: copy.deepcopy(checkpoints[max(checkpoints)]))
        replace(fs, "read_file", lambda a, b, c: copy.deepcopy(checkpoints[c["epoch"]][:3]))
        replace(fs, "stamp", lambda s: f"p{s.step}")
        with redirect_stdout(StringIO()):
            try:
                campaign.run(home, db, runner, binding, archive)
            except FixtureInterrupt:
                pass
            require(interrupted and len(seen) == 173, "interruption")
            (blocked,) = home.glob("blocked-*.json")
            failure = train.recover(blocked)
            require(
                failure["previous_step"] == 173
                and failure["cursor"] == 3
                and failure["keys"] == failure["attempt"]["supported"],
                "failure metadata",
            )
            campaign.run(home, db, runner, binding, archive)
            campaign.run(home, db, runner, binding, archive)
    require(
        seen == sum((plan.order(i) for i in range(1, 5)), []) and visits == [0, 170, 340, 510, 680],
        "four-epoch control",
    )
    complete = train.recover(home / "complete.json")
    require(
        complete["last"] == 4 and complete["best"] == "fixture-680" and complete["decision"]["stop"] == "limit",
        "selection",
    )
    return dict(mock_steps=len(seen), mock_evaluations=visits, interruption_after=173, real_updates=0)


def verify(archive):
    # A retry may regenerate last-row timing only, never different scientific rows.
    row = dict(after="p170", wait_s=2.0, rejected={"compute_s": 2.0, "step": 169})
    replay = dict(after="p170", wait_s=0.5, rejected={"compute_s": 1.0, "step": 169})
    stream.check_republication([row], [replay])
    try:
        stream.check_republication([row], [dict(replay, after="wrong")])
    except ValueError:
        pass
    else:
        raise ValueError("endpoint overwrite")
    with TemporaryDirectory(prefix="d19-fixture-") as folder:
        return trial(Path(folder), archive)

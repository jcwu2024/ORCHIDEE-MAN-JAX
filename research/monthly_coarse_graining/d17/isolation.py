"""D17 batch transactions. Never differentiate through a discarded lane a second time."""

from .split import require

POLICY = "D17-isolate-v1"
TIMES = ("stack_s", "transfer_s", "compute_s", "readback_s")
# Only failures downstream of authenticated input and a valid clock can be local.
LOCAL = (
    "D17 water balance",
    "water capacity",
    "roots or supply",
    "ice / total water",
    "thermal or humidity domain at ",
    "carbon transition at ",
    "loss or end clock",
)


class Stop(RuntimeError):
    """Stop before publishing this batch. A retry needs independent investigation."""


def classify(keys, result):
    good, failed = [], []
    require(len(keys) == len(result["member_ok"]) == len(result["errors"]) == len(result["clock"]), "lane counts")
    for i, (key, ok, msg, clock) in enumerate(
        zip(keys, result["member_ok"], result["errors"], result["clock"], strict=True)
    ):
        if clock != (key[1] + 5 - 1961) * 17520:
            raise Stop(f"unexpected terminal clock {key} {clock}")
        if msg is not None and not msg.startswith(LOCAL):
            raise Stop(f"non-prediction check {key}: {msg}")
        if ok and msg is None:
            good.append(i)
        else:
            failed.append(
                dict(key=key, lane=i, category="prediction", reason=msg or "nonfinite lane or physical closure")
            )
    if result["accepted"] != (not failed and result["numerical"]):
        raise Stop("inconsistent lane flags")
    if not failed and not result["accepted"]:
        raise Stop("unlocalized numerical or optimizer failure")
    return good, failed


def safety(n, bad, seen, previous):
    # Limits stop the run, never relax a physical threshold. Count windows, not padding.
    if n and n == bad:
        raise Stop("no valid prediction in the entire batch")
    if bad >= 2 and 4 * bad >= n:
        raise Stop("at least two failures and at least a quarter of a batch")
    if previous + bad >= 8 and 10 * (previous + bad) > seen + n:
        raise Stop("at least eight failures and over ten percent of the epoch prefix")


def attempt(runner, state, examples, row, lr, *, seen=0, previous=0):
    """Return one accepted state, or raise without mutating the caller's state.

    Only use freshly packed, physically present members on retry. Neither a
    zero cotangent nor NaN*0 reliably removes a nonfinite primitive from a VJP.
    """
    keys = row["supported"]
    n = len(keys)
    require(0 < n == len(examples) <= runner.size, "transaction geometry")
    row.update(policy=POLICY, failed=[], updated=[], valid=[])

    def run(rows):
        arrays, io = runner.transfer(rows)
        after, result = runner.run(state, arrays, len(rows), lr)
        return after, dict(**result, **io)

    candidate, original = run(examples)
    if original["accepted"]:
        row.update(original)
        row.update(valid=keys.copy(), updated=keys.copy(), effective=n)
        return candidate
    row["rejected"] = original
    good, bad = classify(keys, original)
    clean = [keys[i] for i in good]
    row.update(valid=clean, failed=bad, effective=0, accepted=False, step=original["step"])
    safety(n, len(bad), seen, previous)
    require(0 < len(good) < n, "not a partial rescue")
    # Rebuild the batch, including its padding, so a bad last lane cannot reappear.
    after, retry = run([examples[i] for i in good])
    if not retry["accepted"]:
        row["failed_replay"] = retry
        raise Stop("clean subset failed recheck")
    classify(clean, retry)
    require(
        retry["step"] == original["step"] + 1 and retry["lr"] == original["lr"] == lr,
        "replay must start from same optimizer and rate",
    )
    row.update(retry)
    row.update(updated=clean.copy(), effective=len(clean))
    return after


def confirm(row, previous, seen):
    """Rebuild eligibility and the exact complement when loading a saved cursor."""
    require(row["policy"] == POLICY, "unrecognized failure policy")
    keys = row["supported"]
    if not keys:
        require(
            not row["failed"]
            and not row["accepted"]
            and not row["effective"]
            and not row["valid"]
            and not row["updated"],
            "unsupported accounting",
        )
        return 0
    require(row["accepted"] and row["numerical"] and row["effective"] == len(row["updated"]) > 0, "missing commit")
    expected = keys
    if "rejected" in row:
        first = row["rejected"]
        good, bad = classify(keys, first)
        require(
            bad == row["failed"]
            and bad
            and not first["accepted"]
            and first["step"] + 1 == row["step"]
            and first["lr"] == row["lr"],
            "replay provenance",
        )
        safety(len(keys), len(bad), seen, previous)
        expected = [keys[i] for i in good]
    else:
        require(not row["failed"], "lost original rejection")
    require(expected == row["updated"] == row["valid"], "incomplete replay")
    classify(expected, row)
    return len(row["failed"])


def elapsed(row, name):
    """Include failed computation and re-packing when reporting effective throughput."""
    require(name in TIMES, "unknown timing")
    return row.get(name, 0.0) + row.get("rejected", {}).get(name, 0.0)

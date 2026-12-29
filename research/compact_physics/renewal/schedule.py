"""Closed station lists and restart isolation for the one 95-site campaign."""

import re

from research.monthly_coarse_graining.delivery_capture import verify

from . import cohort

PARTITION = "cnall"
BUDGET = 216000
# Number of ranks, allocation seconds, maximum concurrent ranks on one host.
RESOURCES = {"pilot": (1, 900, 1), "probes": (4, 10800, 4), "panel": (8, 14400, 4)}


def tickets(label, code, *, evidence=None, subset=None, workers=None, seconds=None, used=0):
    scope = label.split("-")[0]
    verify(re.fullmatch(r"(pilot|probes|panel)-[0-9]{2}", label) and re.fullmatch(r"[a-f0-9]{40}", code), "identity")
    universe = cohort.order(scope)
    keys = tuple(subset) if subset is not None else universe
    verify(keys and len(keys) == len(set(keys)) and set(keys) <= set(universe), "case scope")
    n, limit, k = RESOURCES[scope]
    if scope == "pilot":
        verify(not evidence and workers is None and seconds is None, "free preflight")
    else:
        verify(evidence is not None and re.fullmatch(r"[a-f0-9]{64}", evidence), "missing preflight digest")
        n0 = workers or n
        limit0 = seconds or limit
        verify(1 <= n0 <= min(n, len(keys)) and n0 in (1, 2, 3, 4, 8) and 300 <= limit0 <= limit, "resource expansion")
        n, limit, k = n0, limit0, min(k, n0)
        verify(0 <= used and used + n * limit <= BUDGET, "whole-campaign CPU ceiling")
    return dict(
        scope=scope,
        code=code,
        label=label,
        keys=list(keys),
        preflight=evidence,
        roster=cohort.ROSTER,
        ranks=n,
        seconds=limit,
        per_node=k,
        charged_or_reserved_before=used,
        maximum_core_seconds=0 if scope == "pilot" else n * limit,
        release=False,
    )


def validate(spec):
    free = spec["scope"] == "pilot"
    args = {} if free else dict(workers=spec["ranks"], seconds=spec["seconds"])
    expected = tickets(
        spec["label"],
        spec["code"],
        subset=spec["keys"],
        evidence=spec["preflight"],
        used=spec["charged_or_reserved_before"],
        **args,
    )
    verify(spec == expected, "inconsistent ticket")
    return spec


def priorities(spec, rank, physical):
    """One expensive first-call specialization per rank where possible."""
    keys = spec["keys"]
    n = spec["ranks"]
    verify(0 <= rank < n, "rank")
    if spec["scope"] == "probes" and n == 4 and keys == list(cohort.order("probes")):
        return cohort.PROBES[rank]
    rows = cohort.roster()

    def fixed(k):
        return physical[rows[k]["site"]]["njsc"] == 2

    share = round(sum(map(fixed, keys)) * n / len(keys))
    return sorted(keys, key=lambda k: (fixed(k) != (rank < share), not rows[k]["role"] == "train", k))


def claim(home):
    """A directory created on shared Lustre is a reservation, not a completion."""
    try:
        home.mkdir()
    except FileExistsError:
        verify(home.is_dir() and home.resolve() == home, "invalid claim")
        return False
    return True

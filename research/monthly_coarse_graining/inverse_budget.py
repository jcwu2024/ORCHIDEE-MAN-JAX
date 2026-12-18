"""Price VCMAX25 screening by the physical calls needed for one new inverse problem."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from .delivery_capture import sha, verify
from .inverse_screen import CHECK, GRID, SOURCES

ANNUAL = "1912f242b68dd53b1e8029c2ee092cfa6cc382e80c3fbcc9b54b0b4554b8c2ed"
SEED = 20261218
DEFAULT = GRID.index(0.0)
SITE = "109.0-103.0"


def read(file):
    with file.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def scope(path):
    verify(sha(path.read_bytes()) == ANNUAL, "frozen training history")
    data = {
        (r["site"], int(r["year"])): (float(r["GPP"]), float(r["NPP"])) for r in read(path) if int(r["year"]) > 1961
    }
    stations = {k[0] for k in data}
    verify(len(stations) == 535 and set(data) == {(s, y) for s in stations for y in range(1962, 2005)}, "annual panel")
    g, n = np.array(list(data.values())).T
    a, b = data[SITE, 2002]
    summaries = []
    for key, low in (("gpp", g <= a), ("npp", n <= b), ("both", (g <= a) & (n <= b)), ("zero", g == 0)):
        summaries.append(
            dict(
                group=key,
                years=int(low.sum()),
                sites=len({s for (s, _), keep in zip(data, low, strict=True) if keep}),
                share_years=low.mean(),
                share_gpp=g[low].sum() / g.sum(),
            )
        )
    return summaries, (a, b)


def shortlist(observed, proxy, anchor, scale, n_extra):
    """Anchor in output space. Select before any other physical outputs are revealed."""
    verify(0 <= n_extra < len(GRID) and proxy.shape[0] == len(GRID), "budget")
    verify(np.all(scale > 0) and np.isfinite(proxy).all(), "finite predictions")
    corrected = proxy - proxy[DEFAULT] + anchor
    score = np.sum(((observed[:, None, :] - corrected[None, :, :]) / scale) ** 2, axis=2)
    score[:, DEFAULT] = np.inf
    order = np.argsort(score, axis=1, kind="stable")
    return np.column_stack((np.full(len(observed), DEFAULT), order[:, :n_extra]))


def choose(observed, physical, scale, pool):
    """Only the selected physical outputs are used for the decision."""
    score = np.sum(((physical[pool] - observed[:, None, :]) / scale) ** 2, axis=2)
    i = np.argmin(score, axis=1)
    return pool[np.arange(len(pool)), i]


def matrix(rows, prefix):
    def row(year, day, d):
        (r,) = [r for r in rows if int(r["year"]) == year and int(r["day"]) == day and float(r["delta"]) == d]
        return [float(r[prefix + k]) for k in SOURCES]

    return np.array(
        [[row(y, day, d) for y, day in ((1962, 31), (1962, 59), (1962, 90), (2002, 15))] for d in GRID + CHECK]
    )


def expand_if_needed(observed, physical, scale, pool, noise):
    """Only reconsider the omitted candidates for poor fits to the measured targets."""
    from scipy.stats import chi2

    chosen = choose(observed, physical, scale, pool)
    loss = np.sum(((physical[chosen] - observed) / scale) ** 2, axis=1)
    threshold = noise**2 * chi2.ppf(0.99, observed.shape[1]) if noise else 1e-20
    retry = loss > threshold
    if retry.any():
        expanded = np.tile(np.arange(len(physical)), (retry.sum(), 1))
        chosen[retry] = choose(observed[retry], physical, scale, expanded)
    return chosen, retry


def benchmark(t, z, n):
    rng = np.random.default_rng(SEED)
    eps = rng.normal(size=(len(GRID), n, 4, 4))
    details = []
    summaries = []
    for label, block in (("1962", slice(0, 3)), ("2002", slice(3, 4)), ("both", slice(0, 4))):
        for field, cols in (("flux", slice(0, 2)), ("stock", slice(2, 4)), ("joint", slice(0, 4))):

            def view(a):
                return a[..., block, cols].reshape(a.shape[0], -1)

            truth, proxy = view(t), view(z)[: len(GRID)]
            physics = truth[: len(GRID)]
            # One scale per variable from the default run, fixed for all targets.
            unit = np.max(np.abs(t[DEFAULT, block, cols]), axis=0)
            scale = np.tile(unit, t[DEFAULT, block, cols].shape[0])
            for noise in (0.0, 0.01, 0.05):
                count = 1 if noise == 0 else n
                goals = np.repeat(np.arange(len(GRID)), count)
                error = eps[:, :count, block, cols].reshape(len(goals), -1)
                observed = physics[goals] + noise * error * scale
                allids = np.arange(len(GRID))
                full = choose(observed, physics, scale, np.tile(allids, (len(goals), 1)))
                direct = choose(observed, proxy, scale, np.tile(allids, (len(goals), 1)))
                for tag, ids in (
                    ("default", [DEFAULT]),
                    ("outer", [DEFAULT, 0, 4]),
                    ("inner", [DEFAULT, 1, 3]),
                    ("guided2", None),
                    ("guided3", None),
                    ("adaptive3", None),
                    ("outer_check", [DEFAULT, 0, 4]),
                    ("inner_check", [DEFAULT, 1, 3]),
                    ("full", list(allids)),
                    ("direct", []),
                ):
                    if ids is None:
                        pool = shortlist(observed, proxy, physics[DEFAULT], scale, int(tag[-1]) - 1)
                    else:
                        pool = np.tile(np.array(ids, dtype=int), (len(goals), 1))
                    retry = np.zeros(len(goals), dtype=bool)
                    if tag == "adaptive3" or tag.endswith("_check"):
                        pick, retry = expand_if_needed(observed, physics, scale, pool, noise)
                    else:
                        pick = choose(observed, physics, scale, pool) if tag != "direct" else direct
                    signed = np.array(GRID)[pick] - np.array(GRID)[goals]
                    hold = np.abs(t[pick, 3, 2:] - t[goals, 3, 2:])
                    summaries.append(
                        dict(
                            window=label,
                            field=field,
                            noise=noise,
                            method=tag,
                            n=len(goals),
                            calls=pool.shape[1] + (len(GRID) - pool.shape[1]) * retry.mean(),
                            expanded=retry.mean(),
                            match=np.mean(pick == full),
                            recovered=np.mean(pick == goals),
                            mae_pp=np.mean(abs(signed)) * 100,
                            dry_agb=hold[:, 0].mean(),
                            dry_bgb=hold[:, 1].mean(),
                        )
                    )
                    if not noise and tag in ("guided2", "guided3", "adaptive3"):
                        for i in range(len(goals)):
                            details.append(
                                dict(
                                    window=label,
                                    field=field,
                                    method=tag,
                                    target=GRID[i],
                                    selected=GRID[pick[i]],
                                    proposals=" ".join(str(GRID[k]) for k in pool[i]),
                                    expanded=int(retry[i]),
                                    dry_agb=hold[i, 0],
                                    dry_bgb=hold[i, 1],
                                )
                            )
            # Small off-grid truth is never a candidate.
            pool = shortlist(truth[5:], proxy, physics[DEFAULT], scale, 2)
            chosen = choose(truth[5:], physics, scale, pool)
            best = choose(truth[5:], physics, scale, np.tile(np.arange(5), (2, 1)))
            for j, target in enumerate(CHECK):
                details.append(
                    dict(
                        window=label,
                        field=field,
                        method="offgrid",
                        target=target,
                        selected=GRID[chosen[j]],
                        proposals=" ".join(str(GRID[k]) for k in pool[j]),
                        expanded=0,
                        dry_agb=abs(t[chosen[j], 3, 2] - t[j + 5, 3, 2]),
                        dry_bgb=abs(t[chosen[j], 3, 3] - t[j + 5, 3, 3]),
                    )
                )
                verify(chosen[j] == best[j] or best[j] not in pool[j], "minimum")
    return summaries, details


def run(args):
    import scipy

    from .audit_v6 import write_csv

    base = args.base
    screen = base / "inverse_20261218/replay"
    replay = json.loads((screen / "run.json").read_bytes())
    path = screen / "responses.csv"
    verify(sha(path.read_bytes()) == replay["responses"], "responses")
    rows = read(path)
    annual, threshold = scope(base / "root_turnover_20261216/fortran_train.csv")
    truth, pred = matrix(rows, ""), matrix(rows, "pred_")
    summaries, details = benchmark(truth, pred, args.samples)
    args.output.mkdir(parents=True, exist_ok=False)
    for k, values in (("annual", annual), ("recovery", summaries), ("choices", details)):
        write_csv(args.output / (k + ".csv"), values)
    info = dict(
        command=sys.argv,
        seed=SEED,
        python=sys.executable,
        numpy=np.__version__,
        scipy=scipy.__version__,
        cpu_s=time.process_time(),
        source=sha(Path(__file__).read_bytes()),
        responses=replay["responses"],
        annual=ANNUAL,
        threshold=threshold,
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2000)
    run(parser.parse_args())

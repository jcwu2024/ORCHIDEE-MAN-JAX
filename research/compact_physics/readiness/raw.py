"""Read the native Compact mother files through a fixed D10 field validator. No run, pack or registration."""

import ast
import gc
import subprocess

import numpy as np

from research.monthly_coarse_graining import daily_fit, multisoil_cache
from research.monthly_coarse_graining import multisoil_common as common
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import sha, verify

from .. import experiment, phase_long, scope, unified
from ..atlas import native, source
from . import pilot, readcheck, registry, view, windows

FORGE = "551f0791d03ab5fc7e4a824faa2778e5d29fdf89"
SCHEMA = "254d41e6cc6e77c767163a7e9aecbdd257e7cf2b9442af1439029cb024008e87"
EXTRA = ("transpir", "gsmean", "active", "gpp", "wet", "bare", "temp_sol")


def validator():
    """Use the frozen schema and validate_block unchanged, without the issuer's run function or its site."""
    deps = (
        "daily_fit.py",
        "daily_boundary.py",
        "multisoil_cache.py",
        "joint_common.py",
        "forge_pool.py",
        "FORGE_TEACHER.md",
    )
    verify(
        not experiment.git("diff", "--name-only", windows.FORGE, FORGE, "--", *(registry.BASE + "/" + k for k in deps)),
        "D10 consumer changed",
    )
    key = FORGE + ":" + registry.BASE + "/forge_schema.py"
    raw = subprocess.check_output(["git", "show", key], cwd=source.ROOT)
    verify(sha(raw) == SCHEMA, "unverified schema")
    tree = ast.parse(raw, filename=key)
    tree.body = [
        d
        for d in tree.body
        if isinstance(d, ast.FunctionDef)
        and d.name in ("schema", "validate_block")
        or isinstance(d, ast.Assign)
        and len(d.targets) == 1
        and isinstance(d.targets[0], ast.Name)
        and d.targets[0].id in ("SHAPES", "OBS")
    ]
    ns = dict(np=np, verify=verify)
    exec(compile(tree, key, "exec"), ns)
    verify(set(ns["schema"]()) == set(multisoil_cache.TARGETS) and len(ns["OBS"]) == 6, "wrong supervision set")
    return ns


def validate(schema, data, n, entering):
    last = schema["validate_block"](data, n, entering)
    np.testing.assert_array_equal(data["obs"], np.column_stack([data["carbon." + k] for k in schema["OBS"]]))
    verify(all(data[k].shape == (n, 48) and np.isfinite(data[k]).all() for k in EXTRA), "missing half-hour diagnostics")
    return last


def inspect(args, site, meta, code, fp):
    root = args.root
    ex = view.sample(root, args.candidate, site, last=2010)
    home = args.output.parent / f"pilot-{site}-01" if site in pilot.TRIALS else root / source.OUT / f"station-{site}-01"
    _, top = unified._selection(home, meta["diagnostic"])
    pin = top["physical"][1]
    physical = store.sealed(home / "physical", pin)[0]
    verify(
        top["selected"] == "compact" and top["site"] == site and not physical["control"]["bits_different"],
        "unqualified physical source",
    )
    row = physical["runs"]["labels"]
    folder = home / "physical/labels"
    c = ex.case
    anchors = windows.anchors(folder, row, dict(column=c.column), c.days, ex)
    entering = dict(humrel=float(c.column.fast.humrel), qsurf=float(c.column.fast.qsurf))
    blocks, offset, values = {}, 0, 0
    for y in store.ENDS:
        key = "labels-" + str(y)
        z = phase_long.read(folder, row, key)
        n = len(z["obs"])
        verify(n == 1825 and len(z) == 54 and z["clock"][-1] == (y - 1960) * 17520, "short block")
        last = validate(code, z, n, entering)
        t = offset + n
        days = windows.cut(c.days, offset, t)
        expected = ex.sample._replace(
            **{k: windows.cut(getattr(ex.sample, k), offset, t) for k in ex.sample._fields[1:]}
        )
        # A slice of the cold rollout maintains its cold initial vector, never a new network initialization.
        measured = fp(daily_fit.sample(c.site, c.column, days, z))
        verify(measured == fp(expected), "D10 sample differs")
        np.testing.assert_array_equal(z["obs"], ex.obs[offset:t])
        nvalues = sum(z[k].size for k in multisoil_cache.TARGETS)
        values += nvalues
        blocks[str(y)] = dict(
            fingerprint=measured,
            source=row["files"][key],
            values=nvalues,
            first=offset * 48 + 1,
            last=t * 48,
            entering=entering,
            exit=last,
            negative_steps=int((z["gpp"] < 0).sum()),
            zero_days=int((z["obs"][:, 0] == 0).sum()),
        )
        entering, offset = last, t
        del z
    verify(offset == 18250 and len(anchors["annual"]) == 50 and values == 22538750, "incomplete view")
    return dict(
        station=meta["diagnostic"],
        physical=pin,
        batch=meta["example_batch"],
        targets=values,
        days=offset,
        anchors=anchors,
        blocks=blocks,
    )


def run(args, r):
    db, _ = registry.check_source(args, r)
    _, rows = view.routes(args.root, args.candidate)
    verify(common.CAMPAIGN == readcheck.CONTEXTS[args.case], "archive context")
    schema = validator()
    fp = windows.codec()["fingerprint"]
    r.update(
        decision=args.candidate,
        version=FORGE,
        schema_sha=SCHEMA,
        labels=schema["schema"](),
        obs=list(schema["OBS"]),
        auxiliary=list(EXTRA),
        sites={},
    )
    for s, x in rows.items():
        if x["action"] == "compact_labels" and (s in scope.D5) == (args.case == "D5"):
            room = native.budget()
            result = inspect(args, s, x, schema, fp)
            r["sites"][s] = dict(room=room, **result)
            print(s, result["targets"], len(result["blocks"]), len(result["anchors"]["annual"]), flush=True)
            gc.collect()
    verify(r["sites"], "empty schema review")
    db.finish()


if __name__ == "__main__":
    experiment.execute(run, candidate=True, cases=readcheck.CONTEXTS)

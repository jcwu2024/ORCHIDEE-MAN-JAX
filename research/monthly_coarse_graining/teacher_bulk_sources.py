"""Pin the original paper decks and eligible 1963-2010 meteorology, never historical model states."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from . import bridge_cold_input
from . import teacher50_inventory as roster
from . import teacher50_parameters as axis
from . import teacher_bulk as bulk
from .delivery_capture import sha, verify

TABLE = Path(__file__).with_name("TEACHER_BULK_SOURCES.tsv")


def weather_paths(root):
    paths = {site: bridge_cold_input.OLD / site for site in bridge_cold_input.WEATHER}
    for key in (
        "scaling_round2_dbca2c43/long_ext/long-ext.json",
        "bridge_644ca7bf/reference/reference.json",
        "bridge_644ca7bf/expand/teacher/expand-reference.json",
        "bridge_644ca7bf/scale/teacher/expand-reference.json",
    ):
        for row in roster.frozen(root, key)["rows"]:
            if row["physical_verified"]:
                site = row["site"]
                bulk.scope(site)
                verify(
                    site not in paths and row.get("input", f"sites/{site}/attempt-01") == f"sites/{site}/attempt-01",
                    "historical weather identity",
                )
                paths[site] = roster.BASE / Path(key).parent / "sites" / site / "attempt-01" / "weather" / site
    expected = {r["site"] for r in roster.load_inventory() if r["base48_c108"] == "admitted"}
    verify(expected == set(paths) and len(paths) == 40, "eligible long forcing")
    return paths


def paper(root, site):
    from jax_orchidee.driver.reference_layout import resolve_paper_landpoint_reference
    from jax_orchidee.driver.run_def_materialization import materialize_case_run_def_values, read_run_def_values

    from . import bridge_cold_native as native

    bulk.scope(site)
    ref = resolve_paper_landpoint_reference(root, site)
    verify(
        ref.layout == "raw_server_copy"
        and ref.output_dir.resolve().is_relative_to((root / roster.PAPER / site).resolve()),
        "resolved paper station",
    )
    values = materialize_case_run_def_values(
        base_used_run_def=ref.used_run_def, case_run_def=ref.run_def, base_is_fortran_used_truth=True
    )
    verify(all(values[k] == "NONE" for k in native.NATIVE) and float(values["TIME_SKIP"]) == 0, "cold run")
    original = read_run_def_values(ref.run_def)
    names = [k + "__00014" for k in native.NAMES]
    v = [float(values[k]) for k in names]
    np.testing.assert_allclose(v, [float(original[k]) for k in names], rtol=0, atol=1e-13)
    deck = "".join(f"{k} = {values[k]}\n" for k in sorted(values)).encode()
    proof = dict(
        site=site,
        year=1961,
        parameter_readback=v[:4],
        arjv=v[4],
        deck=sha(deck),
        original_sha=sha(ref.run_def.read_bytes()),
        used_sha=sha(ref.used_run_def.read_bytes()),
        original=str(ref.run_def.relative_to(root)),
        used=str(ref.used_run_def.relative_to(root)),
        config=sha((root / "configs/orchidee_man_250919.yaml").read_bytes()),
        compared_keys=len(values),
        restart={k: values[k] for k in native.NATIVE},
    )
    return proof, deck, values


def check_suffix(path, proof, values, params):
    from jax_orchidee.driver.run_def_materialization import read_run_def_values

    r = (path / "run.json").read_bytes()
    w = json.loads(r)
    inp = w["inputs"]
    initial = inp["start"]
    verify(
        w["physics"] == inp["physics"] == bulk.store.native.PHYSICS
        and inp["config"] == proof["config"]
        and initial["site"] == proof["site"]
        and initial["year"] == 1963
        and initial["initial_clock"] == 35040
        and w["counts"] == [365] * 48,
        "archived forcing identity",
    )
    np.testing.assert_array_equal(initial["parameter_readback"], params[:4])
    prev = path / "used_run.def"
    verify(sha(prev.read_bytes()) == inp["deck"], "archived forcing deck")
    prior = read_run_def_values(prev)
    changes = sorted(k for k in values.keys() | prior.keys() if values.get(k) != prior.get(k))
    verify(changes in ([], ["VEGETATION_FILE"]) and values["IMPOSE_VEG"] == "y", ("changed configuration", changes))
    verify(sha((path / "atmosphere.npz").read_bytes()) == w["forcing"], "forcing file")
    return sha(r)


def render(root):
    paths = weather_paths(root)
    params = axis.read_selected_parameters(root, bulk.SITES)
    rows = []
    for site in bulk.SITES:
        proof, deck, values = paper(root, site)
        np.testing.assert_array_equal([*proof["parameter_readback"], proof["arjv"]], params[site])
        folder = paths.get(site)
        digest = check_suffix(root / folder, proof, values, params[site]) if folder else "fresh"
        rows.append(
            dict(
                site=site,
                original=proof["original_sha"],
                used=proof["used_sha"],
                deck=proof["deck"],
                suffix=folder.as_posix() if folder else "fresh",
                report=digest,
            )
        )
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    content = render(args.root)
    if args.write:
        with TABLE.open("x", encoding="utf8", newline="\n") as f:
            f.write(content)
    verify(TABLE.read_bytes() == content.encode(), "source manifest changed")
    print(sha(content.encode()))

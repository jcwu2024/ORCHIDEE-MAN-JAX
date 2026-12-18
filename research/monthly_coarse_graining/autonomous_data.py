"""Export forcing-only cases from the immutable training split, separate from supervision."""

import argparse
import io
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

from .delivery_capture import sha, verify
from .paired_cost import pin

FIELDS = "Tair PSurf Qair Wind_E Wind_N Rainf Snowf SWdown LWdown".split()
NAMES = "359b 109 285 295 287a 301 287b 281 303 289 259 219".split()


def run(args):
    tic = time.perf_counter()
    pin(args.cpu)
    import numpy as np

    from .audit_v6 import MANIFEST, V6, forcing_check

    raw = (args.root / "runtime/outputs/training/pft14-daily-teacher-v6/dataset_manifest.json").read_bytes()
    verify(sha(raw) == MANIFEST, "manifest")
    m = json.loads(raw)
    contract = m["markov_contract"]
    layout = contract["native_forcing"]
    verify(layout["fields"] == FIELDS and layout["source_interval_seconds"] == 21600, "weather fields")
    lookup = {(s["landpoint_id"], s["year"]): s for s in m["shards"]}
    args.output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for name in NAMES:
        folder = args.packs / name
        info = json.loads((folder / "run.json").read_bytes())
        site = info["site"]
        verify(info["baseline"] == V6 and sha((folder / "inputs.npz").read_bytes()) == info["inputs"], "initial state")
        with np.load(folder / "inputs.npz", allow_pickle=False) as pack:
            initial, params = pack["initial"], pack["params"]
        weather = []
        co2 = []
        fingerprint = []
        path = args.archive / "points" / (site + ".sqlite")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            for year in range(info["start"], info["end"] + 1):
                row = lookup[site, year]
                verify(row["spatial_split"] == row["temporal_split"] == "train" and row["day_count"] == 365, "split")
                blob, digest = db.execute("SELECT data,sha256 FROM assets WHERE path=?", (row["shard"],)).fetchone()
                verify(
                    sha(blob) == digest == row["shard_sha256"] == info["sources"][year - info["start"]]["shard_sha256"],
                    "shard",
                )
                fingerprint.append(digest)
                with np.load(io.BytesIO(blob), allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["forcing_record_indices"][:, 1:], np.arange(1460).reshape(365, 4))
                    np.testing.assert_array_equal(z["day_index"], np.arange(1, 366))
                    weather.append(z["forcing_native"][:, 1:].copy())
                    co2.append(z["annual_conditions"].item())
                    if year == info["start"]:
                        forcing_check(args.root, z, contract, year)
                        static = {
                            i["name"]: z["landpoint_static"][i["start"] : i["stop"]]
                            for i in contract["static_conditions"]["landpoint_static_leaves"]
                        }
                        env = np.array(
                            [static[k].item() for k in ("lat", "lon", "salinity", "clay_frac")]
                            + [np.std(static["tide_height"])]
                        )
        dest = args.output / (name + ".npz")
        header = dict(start=info["start"], env=env.tolist(), initial=initial.tolist(), params=params.tolist(), co2=co2)
        (args.output / (name + ".json")).write_text(json.dumps(header, indent=2, allow_nan=False), encoding="utf8")
        np.savez_compressed(
            dest, weather=np.concatenate(weather), co2=co2, env=env, initial=initial, params=params, start=info["start"]
        )
        cases[name] = dict(
            site=site,
            start=info["start"],
            end=info["end"],
            case=sha(dest.read_bytes()),
            pack=info["inputs"],
            checks=info["checks"],
            shards=fingerprint,
        )
        print(name, env, co2[0], co2[-1], time.process_time(), flush=True)
    report = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        python=sys.executable,
        manifest=MANIFEST,
        fields=FIELDS,
        cases=cases,
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - tic,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "packs", "archive", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    run(cli.parse_args())

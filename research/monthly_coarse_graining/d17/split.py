"""One draw from static, sorted site IDs. No observations, technical flags or previous scores."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

SEED = 20261231
SIZES = (134, 134, 134, 133, 134)
STATIC = "483b6040453416d281dc9ae826893cf302ffc3da6b700708897a674e0c281fc0"
PIN = "53de27159fbb3730b0310a779f13bfacbc6ce5072c5738b2de995e7683954180"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def draw(static):
    raw = static.read_bytes()
    require(sha(raw) == STATIC, "fixed station file")
    header, *lines = raw.decode("utf-8").splitlines()
    ids = sorted(line.partition("\t")[0] for line in lines)
    require(
        header.startswith("site\t")
        and len(ids) == len(set(ids)) == 669
        and all(re.fullmatch(r"\d{3}\.0-\d{3}\.0", s) for s in ids),
        "station identity",
    )
    order = np.random.Generator(np.random.PCG64(SEED)).permutation(len(ids))
    n = np.cumsum(SIZES)
    out = ["rank\tsite\tfold\tgroup"]
    for i, j in enumerate(order):
        role = "train" if i < 535 else ("validation" if i < 602 else "test")
        out.append(f"{i + 1}\t{ids[j]}\t{1 + int(np.searchsorted(n, i, side='right'))}\t{role}")
    return ("\n".join(out) + "\n").encode()


def groups():
    raw = Path(__file__).with_name("groups.tsv").read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == PIN, "frozen split changed")
    data = dict(train=[], validation=[], test=[])
    for line in raw.decode().splitlines()[1:]:
        _, site, _, role = line.split("\t")
        data[role].append(site)
    require(list(map(len, data.values())) == [535, 67, 67] and len(set(sum(data.values(), []))) == 669, "role overlap")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("static", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = draw(a.static)
    pin = sha(result)
    require(pin == PIN, "draw does not reproduce frozen membership")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "groups.tsv").write_bytes(result)
    (a.out / "split.json").write_text(
        json.dumps(
            dict(
                static_sha256=STATIC,
                group_sha256=pin,
                generator="PCG64",
                seed=SEED,
                order="sort site IDs ASCII, permute 669 indices once",
                numpy=np.__version__,
                fold_sizes=SIZES,
                train=[1, 535],
                validation=[536, 602],
                test=[603, 669],
                rank="inclusive, one based",
                all_years_and_parameter_sets_together=True,
                redraws=0,
                prior_roles_used=False,
                new_test_locked=True,
                prior_research_exposure_possible=True,
                full_training_authorized=False,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()

"""Independent readback of the 249 smooth year boundary. No model execution."""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

from ..global_validation.domain_readback import Records, require
from ..winter import chain, longterm, paired, review
from ..winter.records import WINTER, checked_deck, digest

BATCH = Path("20261229-candidate-95")
JOB = "17782507"
CODE = "9a65f260b3ff32640de76fcec061e936ec01592e"
LABEL = "repeat-01"


def parents(archive):
    source = Path(paired.__file__).with_name("RECORDS.json")
    raw = source.read_bytes()
    require(digest(raw) == paired.OLD, "winter index")
    old = json.loads(raw)
    report = json.loads(archive.read(WINTER / "review-01/report.json", paired.REPORT))
    require(report["index_sha256"] == paired.OLD and not report["release"], "winter report")
    names = ("follow-full-repeat", "repeat-02", "response-tail-repeat", "column-natural", "follow-tail-natural")
    runs = review.load(archive, dict(old, runs={k: old["runs"][k] for k in names}))
    parent, prefix, tail, base, control = [runs[k] for k in names]
    require(old["runs"][parent.label][1] == chain.REPEAT.receipt, "untrusted native prefix")
    prefix.match(parent)
    for path, expected in old["fixed_trees"].items():
        actual = subprocess.check_output(["git", "rev-parse", CODE + ":" + path], cwd=source.parent, text=True).strip()
        require(actual == expected, "different physical library")
    require(tail.meta["input"]["weather"][2:] == control.meta["input"]["weather"][2:], "later weather")
    return parent, prefix, tail, base, control, report["runs"]["repeat"]["observed_checks"]


def native(archive, seal, log_digest):
    path = BATCH / "results" / LABEL
    file = archive.folder / path
    require(file.resolve(strict=True) == file and (file / "receipt").read_text().strip() == seal, "native folder")
    meta = json.loads(archive.read(path / "run.json", seal))
    require(
        meta["job"] == JOB
        and meta["code"] == CODE
        and meta["arm"] == "annual"
        and meta["folder"].endswith("/compact-renew-7ad17f81/" + LABEL)
        and meta["finished"]
        and not meta["release"]
        and meta["ctrl_exact"]
        and meta["complete_50"]
        and meta["through"] == 2010
        and meta["prefix"]["december"]["state"] == chain.END,
        "wrong reference",
    )
    checked_deck(archive, meta)
    archive.read(path / "years.jsonl", meta["journal"])
    archive.read(path / "step1.pkl", meta["origin"]["first_half_hour_sha"])
    archive.read(path / "overlap.npz", meta["files"]["overlap"])
    log = archive.read(BATCH / "site" / (LABEL + ".log"), log_digest).splitlines()
    require(
        sum(line.startswith(b"native chain read 2010 True ") for line in log) == 2
        and log[-1].startswith(("read annual " + CODE + " " + chain.STEP1 + " 2010").encode()),
        "source host readback",
    )
    days = chain.verified_days(file, meta, chain.REPEAT)
    return path, meta, paired.transferred(days, meta)


def match(archive, seal, log_digest):
    parent, prefix, tail, base, control, observed = parents(archive)
    path, m, transfer = native(archive, seal, log_digest)
    c, cm = longterm.integrity(prefix, tail)
    native_stock = []

    def collect(year, x):
        require(year == 1961 + len(native_stock), "clock")
        native_stock.append(x)

    natural, nm = longterm.evaluate(base, control, observe_december=collect)
    natural["native_dec"] = native_stock
    c["reference"], states, c["native_dec"], scores = paired.measure(archive, path, m, parent, tail, c, chain.REPEAT)
    daily = scores["daily"]
    response = paired.effects(c, natural)
    response["forcing"] = "Whole six-hour vectors, 1961 D360-365 and 1962 D1-3. No isolated ice effect."
    checks = dict(
        overlap=observed,
        whole=scores["complete"],
        fresh=scores["fresh_control"]["identical"],
        annual=not scores["over"],
        root_mask=not scores["root_mask_changes"],
        daily=daily["daily_ok"],
        carbon=daily["full_budget"]["all_ok"] and daily["compact_budget"]["all_ok"],
        compact=all(cm["checks"].values()),
    )
    breakdown, pools = paired.compartments(natural, c)
    report = dict(
        job=JOB,
        code=CODE,
        index=paired.OLD,
        receipt=seal,
        native_log=log_digest,
        seals=archive.pins,
        transfer=transfer,
        cold=scores,
        checks=checks,
        observed_checks=all(checks.values()),
        weather_effect=response,
        long_response=paired.long_response(natural, c),
        compartments=breakdown,
        closure=cm["closure"],
        original_rejections=cm["original_rejections"],
        natural_checks=nm["checks"],
        timing={k: m[k] for k in ("prepared", "cold_s", "wall_s", "cpu_s", "rss_kib")},
        release=False,
        training=False,
        assimilation=False,
    )
    return report, dict(
        yearly=list(paired.yearly(natural, c, 2010)),
        states=states,
        pools=pools,
        late=list(paired.late_windows(natural, c)),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt")
    cli.add_argument("native_log")
    cli.add_argument("--write")
    ns = cli.parse_args()
    report, tables = match(Records(paired.ROOT), ns.receipt, ns.native_log)
    raw = review.encode(report)
    if ns.write:
        require(re.fullmatch(r"smooth-[0-9]{2}", ns.write), "label")
        out = paired.ROOT / BATCH / ns.write
        require(out.resolve() == out, "aliased directory")
        out.mkdir()
        with (out / "report.json").open("xb") as f:
            f.write(raw)
        for name, rows in tables.items():
            with (out / (name + ".tsv")).open("x", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    print(digest(raw), report["checks"], report["cold"]["over"], report["long_response"]["cold_pair"]["15"])


if __name__ == "__main__":
    main()

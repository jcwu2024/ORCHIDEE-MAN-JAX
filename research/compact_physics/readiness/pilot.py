"""Two locked USDA 4 / 1 trials. Reuse the candidate's kernels and pair gates without changing its station list."""

import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from research.monthly_coarse_graining import multisoil_cache as cache
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from .. import domain, eco_handoff, experiment, phase_long, phase_pair, phase_reader, unified
from ..atlas import binding, consumer, forward, native, source
from . import registry

# Local Windows pairs include a verified native-02 annual recovery. Do not read any
# packet until its top-level receipt is authenticated through one of these fixed pins.
TRIALS = {
    "283.0-089.0": "33ba9db92fa9b3254043592b0974b8acfdeb640915456dcec12667756b63af10",
    "287.0-087.0": "ebcd9319a0987f81d8aa7f92f514d5215ab5fd72071003c7635f0c2e743d5c0c",
}


class Trial(source.Input):
    """Adapt the approved D9 input to the existing pair and research reader protocols."""

    inputs = binding.Bound.inputs
    full = binding.Bound.full

    def __init__(self, db, s, ledger):
        verify(
            s in TRIALS
            and ledger[s]["last_update"] == "1"
            and db.rows[s]["index-01"] == ["closed", ledger[s]["index"]],
            "trial roster",
        )
        super().__init__(db, s)
        verify(not self.bad and self.pins["input"] == ledger[s]["inputs"], "trial input")
        self.paths["physical"] = self.parent / "physical-01"
        self.pins["physical"] = db.rows[s]["physical-01"][1]
        self.paths["native"] = self.parent / "native-02"
        self.legacy = store.sealed(self.parent / "pairs-01", TRIALS[s])[0]
        self.pins["native"] = self.legacy["native"]
        self.ref = store.sealed(self.paths["native"], self.pins["native"])[0]
        for row in (self.ref, self.legacy, self.weather):
            verify(
                row["site"] == s
                and row["physics"] == source.PHYSICS
                and row["njsc"] == int(db.train[s]["njsc"])
                and row["runtime"] == db.record["runtime"]
                and row["plan"] == source.PLAN
                and row["backend"] == "cpu"
                and row["precision"] == "float64",
                "local reference or input",
            )
        verify(
            self.legacy["inputs"] == self.pins["input"]
            and self.legacy["physical"] == self.pins["physical"]
            and self.legacy["passed"] == (ledger[s]["paired_strict"] == "True")
            and self.legacy["full"]
            and self.legacy["through"] == 2010,
            "old comparison",
        )
        verify(
            self.ref["paper"] == self.weather["paper"]
            and self.ref["last_clock"] == 876000
            and list(self.ref["years"]) == list(map(str, store.YEARS)),
            "reference parameters and span",
        )

    def rejection_pin(self):
        return None

    def read(self, name):
        verify(name == "physical", "unexpected historical target")
        return self.db.receipt(self.site, "physical-01")


def produce(folder, r, case):
    (days, r["weather"]), r["load"] = unified.timed(case.forcing, days=True)
    phase_long.produce(folder, r, case, case.start, days)
    verify(not r["control"]["bits_different"], "non-neutral observation")
    r["signed"] = forward.signed(folder, r, case.start, days)
    verify(r["signed"]["passed"] and r["signed"]["days"] == 18250, "signed ledger")


def audit_pair(folder, r, case, link):
    home = folder.parent / link[0]
    pr = store.sealed(home, link[1])[0]
    verify(
        pr["identity"] == r["identity"] and pr["control"] == phase_long.control_checks(home, pr["runs"]),
        "physical replay",
    )
    for mode in ("plain", "labels"):
        row = pr["runs"][mode]
        verify(
            row["labels"] == (mode == "labels")
            and row["amount"] == case.weather["seed_gC"]
            and row["njsc"] == case.weather["njsc"],
            "trial mode",
        )
        verify(
            [v["clock"] for v in row["calls"]] == [48] + list(range(17520, 876001, 17520))
            and [v["kernel"] for v in row["calls"]] == ["first", "364"] + ["365"] * 49,
            "trial call clocks",
        )
    r.update(
        candidate=link[0],
        candidate_sha=link[1],
        input_identity=case.identity,
        full=True,
        trace_and_regression=not pr["control"]["bits_different"],
    )
    trial, ref = phase_pair.compare(home, pr, case, case.start, r)
    verify(len(r["phase_states"]) == 101 and r["legacy"]["reference"] == case.legacy["daily"], "complete baseline")

    def candidate():
        if r["phase_beyond"]:
            raise domain.OutOfDomain(domain.Event("pair", "phase_state"))
        return trial, r

    def reference():
        result = case.full()
        np.testing.assert_array_equal(result.days, ref)
        return result

    decision, events = domain.route(case.identity, candidate, reference)
    verify((decision.engine == "compact") == (not domain.pair_events(r) and not r["phase_beyond"]), "trial gate")
    a, b = (v[364::365, 2:4] for v in (trial.days, ref))
    diff = a - b
    rolling = diff[4:] - np.vstack((np.zeros((1, 2)), diff[:-5]))
    r.update(
        selected=decision.engine,
        events=[asdict(v) for v in events],
        selection=store.saved(folder / "selected.npz", dict(days=decision.days)),
        d7=eco_handoff.budget(ref, trial.days, r),
        net=(diff[-1] - diff[34]).tolist(),
        five_year_max=np.abs(rolling).max(axis=0).tolist(),
    )


def readback(folder, r, case, link, cache_dir):
    """Only the original full-span decision can authorize this disposable reader test."""
    pair = folder.parent / link[0]
    receipt = phase_reader.admitted(pair, link[1], case.site)
    home = folder.parent / receipt["candidate"]
    pr = store.sealed(home, receipt["candidate_sha"])[0]
    r.update(pair=link, checks={}, d9_published=False)
    for y in (1995, 2010):
        sample, fields = phase_reader.example(case, pair, link[1], last=y)
        r["checks"][str(y)] = phase_reader.check_example(sample, fields)
        del fields
    data, batch = consumer.reader(case.db)
    expected = eco_handoff.fingerprint(sample)
    with tempfile.TemporaryDirectory(prefix="trial-read-", dir=cache_dir.parent) as tmp:
        path = Path(tmp)
        request = consumer.probe(path, case, link[1], pr, home)
        packed = data(path, request)
        verify(batch(packed) == batch(sample) == expected["sha"], "actual D9 arguments")
        np.testing.assert_array_equal(
            packed.obs, source.pkg.read_npz(pair / "selected.npz", receipt["selection"])["days"][:, :6]
        )
        checks = cache.compare_batch(packed, sample)
    verify(not path.exists(), "temporary provider")
    r.update(reader_passed=True, actual=expected, reader=consumer.D9_CODE, batch=checks)


def run(args, record):
    db, ledger = registry.check_source(args, record)
    s = args.case
    case = Trial(db, s, ledger)
    record.update(
        **forward.metadata(case),
        last_clock=876000,
        room=native.budget(),
        diagnostic=True,
        prior_pair=TRIALS[s],
        reference=case.pins["native"],
        products="unregistered_trial",
    )
    initial = record.copy()
    pr, record["physical"] = unified.subrun(args, initial, "physical", produce, case)
    record["instrumentation"] = pr["control"]["bits_different"]
    pair, record["pair"] = unified.subrun(args, initial, "pair", audit_pair, case, record["physical"])
    ok = pair["selected"] == "compact"
    record.update(
        selected=pair["selected"],
        events=pair["events"],
        passed=ok,
        selection=pair["selection"],
        daily=pair["daily"],
        invalid_years=pair["invalid_years"],
        extra_profile_exceedances=pair["phase_beyond"],
        reader_passed=False,
    )
    if ok:
        read, record["reader"] = unified.subrun(args, initial, "reader", readback, case, record["pair"], args.cache)
        record["reader_passed"] = read["reader_passed"]
    db.finish()
    print(
        s,
        record["selected"],
        record["daily"]["over_days"],
        record["invalid_years"],
        record["reader_passed"],
        flush=True,
    )


if __name__ == "__main__":
    experiment.execute(run, cases=TRIALS)

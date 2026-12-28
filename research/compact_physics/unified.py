"""One cold-start Compact path with whole-site native fallback.

The command selects only a registered station. No thermal mode, model
weights or replacement initial state may be supplied. The physical run
is sealed before opening the reference packets for comparison.
"""

from argparse import Namespace
from dataclasses import asdict
from time import perf_counter, process_time

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import hybrid_run
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import domain, experiment, phase_long, phase_pair, phase_reader, phase_window, scope
from .evidence import open_case


def timed(fn, *args, **kwargs):
    start, cpu = perf_counter(), process_time()
    value = fn(*args, **kwargs)
    return value, dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu)


def preflight(case):
    events, weather = case.forcing()
    if case.site not in scope.PANEL and case.site not in scope.ATLAS:
        events.append(domain.Event("pair", "outside_unified_panel"))
    return events, weather


def fallback(case, folder, events, record):
    """The independent native series must start at the original clock and have one establishment."""

    def unused():
        raise AssertionError("a preflight rejection cannot start or resume Compact")

    result, reasons = domain.route(case.identity, unused, case.full, events)
    record.update(
        selected=result.engine,
        events=[asdict(e) for e in reasons],
        passed=False,
        selection=store.saved(folder / "selected.npz", dict(days=result.days)),
    )
    return result


def subrun(args, base, name, fn, *inputs):
    folder = args.output / name
    folder.mkdir()
    sub = dict(base, stage=name)
    _, time = timed(fn, folder, sub, *inputs)
    sub.update(time)
    experiment.write(folder, sub)
    return sub, [name, store.sealed(folder)[1]]


def run(args, record):
    """Decide eligibility for the nominal daily live-carbon product only.

    The separate subdaily, derivative and parameter experiments are never
    promoted by the station's daily/state pass or by a successful reader.
    """
    verify(args.case in scope.CASES, "campaign mismatch")
    case, record["open"] = timed(open_case, args.root, args.case)
    if args.case in scope.ATLAS:
        case.annotate(record)
    verify(case.ref["runtime"] == record["runtime"] and case.ref["physics"] == record["physics"], "reference runtime")
    record.update(
        site=args.case,
        identity=case.identity,
        inputs=case.pins["input"],
        reference=case.pins["native"],
        campaign_table=case.table_sha,
        arm="base",
        usda=case.weather["njsc"],
        through=2010,
        first_clock=1,
        last_clock=876000,
        registered=False,
        training_ready=False,
        product="nominal_daily_live_carbon",
        subdaily_processes_qualified=False,
        derivatives_qualified=False,
        legacy_teacher_replacement_qualified=False,
        fields=list(hybrid_run.FIELDS),
    )
    (events, record["weather"]), record["screen"] = timed(preflight, case)
    initial = record.copy()
    if events:
        fallback(case, args.output, events, record)
        return

    def produce(folder, sub):
        (pilot, start, days), sub["load"] = timed(phase_window.prepare, args.root, args.case, sub, last=2010)
        verify(case.identity == pilot.identity, "site changed during preflight")
        phase_long.produce(folder, sub, pilot, start, days)
        if args.case in scope.ATLAS:
            from .atlas.forward import signed

            sub["signed"] = signed(folder, sub, start, days)
            verify(sub["signed"]["passed"] and sub["signed"]["days"] == 18250, "signed carbon ledger")
            pilot.db.finish()

    try:
        candidate, record["physical"] = subrun(args, initial, "physical", produce)
    except domain.OutOfDomain as err:
        # A domain exit may leave diagnostic files but never a candidate seal.
        verify(not (args.output / "physical/complete.json").exists(), "unexpected complete prefix")
        fallback(case, args.output, [err.event], record)
        return
    record["execution"] = {
        mode: {k: row[k] for k in ("simulate_wall_s", "simulate_cpu_s", "build_wall_s", "build_cpu_s")}
        for mode, row in candidate["runs"].items()
    }
    record["load"] = candidate["load"]
    record["instrumentation"] = candidate["control"]["bits_different"]

    def audit(folder, sub, link, fn):
        fn(Namespace(root=args.root, case=args.case, output=folder, candidate=link), sub)

    pair, record["pair"] = subrun(args, initial, "pair", audit, record["physical"], phase_pair.run)
    record.update(
        selected=pair["selected"],
        events=pair["events"],
        selection=pair["selection"],
        passed=pair["selected"] == "compact",
        daily=pair["daily"],
        invalid_years=pair["invalid_years"],
        extra_profile_exceedances=pair["phase_beyond"],
        pair_s=pair["wall_s"],
    )
    if record["passed"]:
        reader, record["reader"] = subrun(args, initial, "reader", audit, record["pair"], phase_reader.run)
        record.update(reader_s=reader["wall_s"], reader_passed=reader["reader_passed"])
    else:
        record.update(reader_passed=False)
    if args.case in scope.ATLAS:
        case.db.finish()


def _selection(folder, pin):
    verify(isinstance(pin, str) and len(pin) == 64, "pinned station report required")
    r, _ = store.sealed(folder, pin)
    source = folder
    if "pair" in r:
        name, digest = r["pair"]
        verify(name == "pair", "pair folder")
        source = folder / name
        pair, _ = store.sealed(source, digest)
        verify(
            r["physical"] == [pair["candidate"], pair["candidate_sha"]] and pair["candidate"] == "physical",
            "station physical link",
        )
        physical, _ = store.sealed(folder / "physical", pair["candidate_sha"])
        verify(
            physical["identity"] == r["identity"]
            and physical["site"] == r["site"]
            and physical["arm"] == r["arm"] == "base",
            "station identity",
        )
        for k in ("site", "identity", "inputs", "reference", "selected", "selection", "events"):
            verify(pair[k] == r[k], "inconsistent station selection: " + k)
        if r["selected"] == "compact":
            phase_reader.admitted(source, digest, r["site"])
            verify(r["reader_passed"] and r["reader"][0] == "reader", "missing labels")
            reader, _ = store.sealed(folder / "reader", r["reader"][1])
            verify(
                reader["pair"] == r["pair"]
                and reader["reader_passed"]
                and reader["identity"] == r["identity"]
                and reader["site"] == r["site"]
                and reader["inputs"] == r["inputs"],
                "wrong label identity",
            )
    verify(
        r["selected"] in ("compact", "full_jax")
        and r["passed"] == (r["selected"] == "compact")
        and (not r["events"]) == r["passed"]
        and ("pair" in r or not r["passed"]),
        "wrong routing",
    )
    return source, r


def selected(folder, pin):
    """Read the complete daily series only. Do not infer subdaily or gradient qualification."""
    source, r = _selection(folder, pin)
    days = pkg.read_npz(source / "selected.npz", r["selection"])["days"]
    result = domain.Series(r["selected"], r["identity"], r["first_clock"], r["last_clock"], days)
    result.check(r["selected"], r["identity"])
    return result


def example(root, folder, pin, *, last):
    """Cold research Example for exactly the requested prefix. Never read process targets from fallback."""
    source, r = _selection(folder, pin)
    verify(r["selected"] == "compact", "full-JAX station has no released process labels")
    case = open_case(root, r["site"])
    return phase_reader.example(case, source, r["pair"][1], last=last)[0]


def main():
    experiment.execute(run, cases=scope.CASES)

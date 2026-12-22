from collections import namedtuple
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from research.monthly_coarse_graining import bridge_direction_reference as ref

Site = namedtuple("Site", "arjv")
Fast = namedtuple("Fast", "humrel qsurf")
Plant = namedtuple("Plant", "lai veget vcmax temp_growth carbon")
State = namedtuple("State", "clock fast plant")
Days = namedtuple("Days", "end_clock new_year")
SITE = "001.0-001.0"


class Source:
    def __init__(self, case, folder, row):
        self.c = case
        self.paths = {(SITE, 6): ("existing", folder, folder, row)}
        self.rows = {SITE: row}

    def case(self, site, years):
        assert site == SITE and years == 6
        return self.c


def annual():
    return [
        dict(
            year=y,
            days=365,
            sums=dict(GPP=0.0, NPP=0.0, resp_maint=0.0, resp_growth=0.0),
            endpoint=dict(AGB=0.0, BGB=0.0),
            means=dict(GPP=0.0, NPP=0.0, AGB=0.0, BGB=0.0, resp_maint=0.0, resp_growth=0.0),
            zero_gpp=365,
        )
        for y in ref.YEARS
    ]


def fake_daily(case):
    n = len(case.days.end_clock)
    a = case.state.plant
    daily = dict(
        clock=np.asarray(case.days.end_clock),
        obs=np.zeros((n, 6)),
        carbon=dict(valid=np.ones(n, dtype=bool), live_carbon=np.full(n, a.carbon[:12].sum())),
    )
    labels = dict(
        humrel=np.full((n, 48), case.state.fast.humrel),
        qsurf=np.full((n, 48), case.state.fast.qsurf),
        growth=np.full((n, 48), 0.5),
        gpp=np.zeros((n, 48)),
        active=np.zeros((n, 48), dtype=bool),
        gsmean=np.zeros((n, 48)),
        temp_sol=np.full((n, 48), 280.0),
        stempdiag=np.full((n, 48, 11), 280.0),
        shumdiag=np.full((n, 48, 11), 0.4),
        next_humrel=np.full(n, case.state.fast.humrel),
        next_qsurf=np.full(n, case.state.fast.qsurf),
        carbon=np.tile(a.carbon, (n, 1)),
        **{k: np.full(n, getattr(a, k)) for k in ("lai", "veget", "vcmax", "temp_growth")},
    )
    return daily, labels


def fake_audit(fields, initial, final, offset, year):
    np.testing.assert_array_equal(fields["clock"], int(initial.clock) + 48 * np.arange(1, ref.DAYS + 1))
    assert int(final.clock) == fields["clock"][-1] and offset == 0 and year == ref.YEARS[0]
    return dict(
        closure=dict.fromkeys(ref.CLOSURES, 0.0),
        annual=annual(),
        last_clock=int(final.clock),
        min_soil_K=280.0,
    )


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """A complete, miniature original source package and case. No real data or transition."""
    # Report the synthetic worker's affinity without changing the test runner's CPUs.
    monkeypatch.setattr(psutil.Process, "cpu_affinity", lambda self: [20])
    monkeypatch.setattr(ref, "DAYS", 3)
    monkeypatch.setattr(ref, "BASE", Path("direction"))
    monkeypatch.setattr(ref, "audit", fake_audit)
    root = tmp_path
    folder = root / "original"
    case_folder = folder / "cases" / SITE
    label_folder = folder / "labels" / SITE
    weather_folder = case_folder / "weather"
    for p in (weather_folder, label_folder, folder / "receipts"):
        p.mkdir(parents=True)
    params = np.array([50.0, 0.25, 0.2, 8.0])
    arjv = np.array(2.75)
    body = dict(
        format=1,
        bundle=dict(
            physics=ref.PHYSICS,
            package="package",
            site_code=SITE,
            panel_selection="panel",
            deck="deck",
            config="config",
            start=dict(initial_clock=ref.CLOCK, parameter_readback=params.tolist()),
        ),
    )
    body["initial"] = ref.package.save_npz(
        case_folder / "initial.npz", {"params": params, "site.arjv": arjv, "column.clock": np.array(ref.CLOCK)}
    )
    weather = dict(
        years=[dict(year=y) for y in ref.YEARS],
        counts=[365] * 6,
        inputs={k: body["bundle"][k] for k in ("physics", "deck", "config", "start")},
        forcing=ref.package.save_npz(weather_folder / "atmosphere.npz", {"example": np.zeros(1)}),
    )
    ref.write(weather_folder / "run.json", weather)
    body["weather"] = ref.sha(weather_folder / "run.json")
    ref.write(case_folder / "case.json", body)
    origin = dict(
        case=ref.sha(case_folder / "case.json"),
        initial=body["initial"],
        weather=body["weather"],
        forcing=weather["forcing"],
        bundle=body["bundle"],
        mode="control",
    )
    admitted = dict(
        site=SITE,
        group="train",
        status="admitted",
        selection_sha256=body["bundle"]["panel_selection"],
        case_sha256=origin["case"],
        initial_sha256=origin["initial"],
        weather_sha256=origin["weather"],
        atmosphere_sha256=origin["forcing"],
        checks=dict(parameters=params.tolist()),
    )
    admission = folder / "receipts" / f"{SITE}.json"
    ref.write(admission, admitted)
    case = ref.shared_data.Case(
        Site(arjv),
        State(
            np.array(ref.CLOCK),
            Fast(np.array(0.4), np.array(0.01)),
            Plant(np.array(1.0), np.array(0.7), np.array(20.0), np.array(298.0), np.ones(21)),
        ),
        params,
        Days(ref.CLOCK + 48 * np.arange(1, ref.DAYS + 1), np.array([True, False, False])),
        origin,
    )
    d, z = fake_daily(case)
    fields = ref.package.flatten(d)
    fields.update(z)
    base = ref.package.save_npz(label_folder / "base.npz", fields)
    old = dict(
        format=1,
        origin=origin,
        days=ref.DAYS,
        source=ref.scripts(ref.PHYSICAL_SOURCE),
        script=ref.scripts(("daily_labels",)),
        arms=dict(base=dict(sha=base, multipliers=[1.0] * 4, parameters=params.tolist(), annual=annual())),
    )
    ref.write(label_folder / "run.json", old)
    row = dict(
        site=SITE,
        status="admitted",
        case_receipt=ref.sha(admission),
        case=origin["case"],
        report=ref.sha(label_folder / "run.json"),
        arms=dict(base=base),
    )
    data = Source(case, folder, row)
    runtime = dict(backend="cpu", x64=True, disable_jit=False, source_sha256="package")
    contract = dict(
        protocol=ref.PLAN_SHA,
        selection="selected",
        source=ref.scripts(ref.SOURCES),
        physics=ref.PHYSICS,
        runtime=runtime,
        new=[SITE],
        diagnostic=[SITE],
        fit=[],
        inputs={SITE: ref.declared_input(root, data, SITE)},
    )
    ids = dict(cpu=20, physics=ref.PHYSICS, backend="cpu", precision="float64", command=["synthetic"])
    stamp = "contract"
    output = ref.folder_of(root)
    source = ref.source_input(root, contract["inputs"][SITE], SITE)
    return SimpleNamespace(
        root=root, case=case, data=data, contract=contract, source=source, ids=ids, stamp=stamp, output=output
    )


class Compiler:
    def __init__(self):
        self.calls = 0

    def get(self, values):
        self.calls += 1
        return "synthetic", dict(reused=self.calls > 1)


def install_execution(monkeypatch, tiny, *, science=None, technical=None, zero_failure=False):
    def execute(exe, changed, state, actual, days):
        assert exe == "synthetic"
        np.testing.assert_array_equal(changed.arjv, tiny.case.site.arjv)
        np.testing.assert_array_equal(state.clock, tiny.case.state.clock)
        np.testing.assert_array_equal(days.end_clock, tiny.case.days.end_clock)
        params = np.asarray(actual)
        name = next(
            a for a in ref.ARMS if np.array_equal(params, tiny.case.params * np.asarray(ref.directions.ARMS[a]))
        )
        if name == technical:
            raise OSError("synthetic driver I/O")
        d, z = fake_daily(tiny.case)
        if name == "base" and zero_failure:
            z["growth"][0, 0] = 0.75
        if name == science:
            # The actual native validator must reject GPP at an inactive step.
            z["gpp"][0, 0] = 1.0
        end = tiny.case.state._replace(clock=days.end_clock[-1])
        return (end, (d, z)), dict(cpu_s=0.0, wall_s=0.0)

    monkeypatch.setattr(ref, "execute", execute)


def run_attempt(tiny, number=1):
    compiler = Compiler()
    receipt = ref.process_attempt(
        tiny.output,
        tiny.root,
        tiny.contract,
        tiny.stamp,
        SITE,
        tiny.data,
        compiler,
        psutil.Process(),
        tiny.ids,
        number,
    )
    return receipt, compiler


def test_frozen_roster_is_a_disjoint_pilot_and_four_shards():
    sites = [f"site{i:02}" for i in range(46)]
    contract = dict(new=sites, diagnostic=sites[:8], fit=sites[8:])
    assert ref.roster(contract, "pilot") == sites[:1]
    batches = [ref.roster(contract, "batch", i) for i in range(4)]
    assert [len(x) for x in batches] == [12, 11, 11, 11]
    assert sorted(sum(batches, [])) == sites[1:]
    assert ref.role(contract, sites[7]) == "diagnostic"
    assert ref.role(contract, sites[8]) == "fit"
    with pytest.raises(ValueError, match="outside"):
        ref.role(contract, "out-of-domain")


def test_source_identity_and_fixed_arjv(tiny):
    source = tiny.source
    np.testing.assert_array_equal(source["parameters"], tiny.case.params)
    assert source["arjv"] == 2.75
    for name in ref.ARMS:
        _, _, arm = ref.directions.intervene(tiny.case.site, tiny.case.params, name)
        ref.check_parameters(arm, source, name)
        with pytest.raises(AssertionError):
            ref.check_parameters(dict(arm, arjv=arm["arjv"] + 0.1), source, name)
        with pytest.raises(ValueError, match="multipliers"):
            ref.check_parameters(dict(arm, multipliers=[0.8] * 4), source, name)


def test_complete_labels_public_reader_and_seal(tiny, monkeypatch):
    install_execution(monkeypatch, tiny)
    receipt, compiler = run_attempt(tiny)
    assert compiler.calls == len(ref.ARMS)
    assert receipt["status"] == "admitted"
    assert tuple(receipt["arms"]) == tuple(ref.ARMS)
    assert not receipt["failures"] and not receipt["unattempted"] and not receipt["unverified"]
    row = ref.site_summary(tiny.root, tiny.output, tiny.contract, tiny.stamp, SITE, rehash=True)
    assert row["role"] == "diagnostic" and row["status"] == "admitted"
    record = dict(sites={SITE: row})
    for name in ref.ARMS:
        params, fields = ref.read(tiny.root, record, SITE, name, tiny.case)
        np.testing.assert_array_equal(params, tiny.case.params * np.asarray(ref.directions.ARMS[name]))
        np.testing.assert_array_equal(fields["clock"], tiny.case.days.end_clock)
    checked = ref.verify_site(tiny.root, tiny.contract, tiny.stamp, tiny.data, SITE, row)
    assert all(r["status"] == "checked" for r in checked["attempts"][0]["arms"].values())
    monkeypatch.setattr(ref, "frozen_contract", lambda *_: (tiny.contract, tiny.stamp))
    for phase, shard in [("pilot", None), *(("batch", i) for i in range(4))]:
        ref.collect_worker(
            SimpleNamespace(root=tiny.root, output=tiny.output, cpu=20, phase=phase, shard=shard),
            tiny.data,
            tiny.contract,
            tiny.stamp,
            psutil.Process(),
            tiny.ids,
            (process_time(), perf_counter()),
        )
    args = SimpleNamespace(root=tiny.root, output=tiny.output)
    report, digest = ref.finalize(
        args,
        tiny.contract["runtime"],
        tiny.data,
        tiny.contract,
        tiny.stamp,
        psutil.Process(),
        tiny.ids,
        (process_time(), perf_counter()),
    )
    assert ref.sealed(tiny.root, tiny.contract["runtime"], tiny.data)[1] == digest
    assert report["summary"]["admitted"] == 1
    assert report["summary"]["label_arms"] == len(ref.ARMS)
    assert report["collection_costs"]["invocations"] == 5
    args.cpu = 20
    ref.verification(
        args,
        tiny.contract["runtime"],
        tiny.data,
        tiny.contract,
        tiny.stamp,
        psutil.Process(),
        tiny.ids,
        (process_time(), perf_counter()),
    )
    verification = tiny.output / "verification" / "attempt-0001"
    checked = ref.read_json(verification / "complete.json")
    assert checked["run"] == ref.sha(verification / "run.json")
    assert ref.read_json(verification / "run.json")["teacher"] == digest


def test_native_science_failure_does_not_retry_or_admit(tiny, monkeypatch):
    install_execution(monkeypatch, tiny, science="resp_minus")
    receipt, compiler = run_attempt(tiny)
    assert compiler.calls == len(ref.ARMS)
    assert receipt["status"] == "physical_failed"
    assert receipt["failures"]["resp_minus"]["phase"] == "native audit"
    assert len(receipt["arms"]) == len(ref.ARMS) - 1
    args = SimpleNamespace(root=tiny.root, output=tiny.output)
    prior = ref.process_site(args, tiny.contract, tiny.stamp, SITE, tiny.data, compiler, psutil.Process(), tiny.ids)
    assert prior["status"] == "physical_failed" and compiler.calls == len(ref.ARMS)
    with pytest.raises(ValueError, match="pilot"):
        ref.require_pilot(tiny.root, tiny.output, tiny.contract, tiny.stamp)


def test_technical_retry_keeps_original_successes_and_failed_attempt(tiny, monkeypatch):
    install_execution(monkeypatch, tiny, technical="resp_plus")
    first, _ = run_attempt(tiny)
    assert first["status"] == "technical_failed"
    assert first["failures"]["resp_plus"]["phase"] == "physical transition"
    assert tuple(first["arms"]) == ("base", "resp_minus")
    folder = ref.attempt_paths(tiny.output, SITE)[0]
    first_digest = ref.sha(folder / "attempt.json")
    install_execution(monkeypatch, tiny)
    args = SimpleNamespace(root=tiny.root, output=tiny.output)
    ref.process_site(args, tiny.contract, tiny.stamp, SITE, tiny.data, Compiler(), psutil.Process(), tiny.ids)
    row = ref.site_summary(tiny.root, tiny.output, tiny.contract, tiny.stamp, SITE, rehash=True)
    assert row["status"] == "admitted" and len(row["attempts"]) == 2
    assert row["attempts"][0]["receipt"] == first_digest
    assert ref.sha(folder / "attempt.json") == first_digest
    assert row["attempts"][0]["status"] == "technical_failed"


def test_receipt_checks_role_params_and_payload_hash(tiny, monkeypatch):
    install_execution(monkeypatch, tiny)
    run_attempt(tiny)
    folder = ref.attempt_paths(tiny.output, SITE)[0]
    record = ref.read_json(folder / "run.json")
    receipt = ref.read_json(folder / "attempt.json")
    expected = ref.header(tiny.contract, tiny.stamp, SITE, 1)
    wrong = dict(expected, role="fit")
    with pytest.raises(ValueError, match="manifest"):
        ref.validate_run(record, wrong, tiny.contract, tiny.source, receipt["files"])
    record["arms"]["alloc_plus"]["parameters"][2] += 0.01
    with pytest.raises(AssertionError):
        ref.validate_run(record, expected, tiny.contract, tiny.source, receipt["files"])

    # A same-byte-length edit to a retained raw array is detected by the full
    # independent verification, while the cheap receipt-only path stays cheap.
    npz = folder / "base.npz"
    value = bytearray(npz.read_bytes())
    value[-1] ^= 1
    npz.write_bytes(value)
    ref.inspect_attempt(folder, expected, tiny.contract, tiny.source)
    with pytest.raises(ValueError, match="digest"):
        ref.inspect_attempt(folder, expected, tiny.contract, tiny.source, rehash=True)


def test_failed_zero_control_keeps_diagnostic_and_refuses_pilot(tiny, monkeypatch):
    install_execution(monkeypatch, tiny, zero_failure=True)
    receipt, compiler = run_attempt(tiny)
    assert receipt["status"] == "physical_failed" and compiler.calls == len(ref.ARMS)
    assert receipt["failures"]["base"]["phase"] == "zero change"
    assert "base" not in receipt["arms"] and "base-diagnostic.npz" in receipt["files"]
    row = ref.site_summary(tiny.root, tiny.output, tiny.contract, tiny.stamp, SITE, rehash=True)
    result = ref.verify_site(tiny.root, tiny.contract, tiny.stamp, tiny.data, SITE, row)
    assert len(result["attempts"][0]["arms"]) == len(ref.ARMS) - 1
    with pytest.raises(ValueError, match="pilot"):
        ref.require_pilot(tiny.root, tiny.output, tiny.contract, tiny.stamp)


def test_interrupted_attempt_is_preserved_before_same_input_retry(tiny, monkeypatch):
    folder = tiny.output / "sites" / SITE / "attempt-0001"
    folder.mkdir(parents=True)
    expected = ref.header(tiny.contract, tiny.stamp, SITE, 1)
    start = dict(header=expected, identity=tiny.ids, environment=ref.ENV, affinity=[20])
    ref.write(folder / "start.json", start)
    ref.write(folder / "run.json", ref.new_record(tiny.ids, tiny.contract, tiny.stamp, SITE, 1))
    old_run = ref.sha(folder / "run.json")
    install_execution(monkeypatch, tiny)
    args = SimpleNamespace(root=tiny.root, output=tiny.output)
    ref.process_site(args, tiny.contract, tiny.stamp, SITE, tiny.data, Compiler(), psutil.Process(), tiny.ids)
    row = ref.site_summary(tiny.root, tiny.output, tiny.contract, tiny.stamp, SITE, rehash=True)
    interrupted = ref.read_json(folder / "attempt.json")
    assert interrupted["interrupted"] and interrupted["status"] == "technical_failed"
    assert interrupted["report"] == old_run and interrupted["cpu_s"] is None
    assert row["status"] == "admitted" and len(row["attempts"]) == 2

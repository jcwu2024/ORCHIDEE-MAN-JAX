from collections import namedtuple
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from research.monthly_coarse_graining import bridge_enrich_reference as ref
from research.monthly_coarse_graining.compact_driver import Atmosphere, Days

Site = namedtuple("Site", "arjv")
Fast = namedtuple("Fast", "humrel qsurf")
Plant = namedtuple("Plant", "lai veget vcmax temp_growth carbon")
State = namedtuple("State", "clock fast plant")
SITE = "001.0-001.0"


def make_days(annual):
    n = len(annual) * 365
    shape = (n, 48)
    co2 = np.repeat(np.asarray(annual, dtype=np.float64), 365 * 48).reshape(shape)
    air = Atmosphere(*(np.full(shape, i + 1.0) for i in range(len(Atmosphere._fields) - 1)), co2)
    return Days(air, np.zeros((*shape, 13)), np.arange(n) % 365 == 0, ref.CLOCK + 48 * np.arange(1, n + 1))


def test_changed_days_changes_only_shared_co2_and_rejects_bad_annual_inputs():
    days = make_days([318.57, 322.48])
    source = {"co2": [318.57, 322.48]}
    actual = ref.changed_days(days, 1.2)
    np.testing.assert_array_equal(actual.air.ccanopy, days.air.ccanopy * 1.2)
    np.testing.assert_array_equal(ref.changed_days(days, 1.0).air.ccanopy, days.air.ccanopy)
    proof = ref.exposure(days, actual, 1.2, source)
    assert proof == ref.expected_exposure(source, 1.2)
    assert actual.met is days.met and actual.air.qair is days.air.qair
    np.testing.assert_array_equal(ref.annual_co2(days), source["co2"])
    with pytest.raises(ValueError, match="multiplier"):
        ref.changed_days(days, 1.3)
    invalid = days.air.ccanopy.copy()
    invalid[1, 0] += 1.0
    with pytest.raises(AssertionError):
        ref.changed_days(days._replace(air=days.air._replace(ccanopy=invalid)), 1.2)


def test_roster_uses_frozen_fit_order_and_exact_two_pilots(monkeypatch):
    first, second = ref.PILOTS
    fit = [first, *(f"fit{i:02}" for i in range(37))]
    others = [second, *(f"diag{i:02}" for i in range(19))]
    long = others[1:9]
    data = SimpleNamespace(rows=dict.fromkeys(fit + others))
    monkeypatch.setattr(
        ref.plan, "selection", lambda *_: (dict(fit=fit, diagnostic=[second], extended=long), ref.SELECTION)
    )
    # B23 selection only uses frozen station names, never outcomes or weather.
    spec, proof = ref.selection(None, None, data)
    assert proof == ref.SELECTION and spec["fit"] == fit and ref.roster(spec, "pilot") == list(ref.PILOTS)
    assert [len(ref.roster(spec, "batch", i)) for i in range(4)] == [14] * 4
    assert sorted(sum([ref.roster(spec, "batch", i) for i in range(4)], [])) == sorted(
        set(spec["sites"]) - set(ref.PILOTS)
    )
    assert len(spec["long"]) == 8 and len(spec["short"]) == 12
    assert ref.expected_runs("fit") == ((1.0, "base"), *((1.2, arm) for arm in ref.ARMS))
    assert ref.expected_runs("diagnostic") == ((1.0, "base"), (1.1, "base"), (1.2, "base"))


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


def native_arrays(case, growth=0.5):
    n = len(case.days.end_clock)
    plant = case.state.plant
    daily = dict(
        clock=case.days.end_clock,
        obs=np.zeros((n, 6)),
        carbon=dict(valid=np.ones(n, dtype=bool), live_carbon=np.full(n, plant.carbon[:12].sum())),
    )
    z = dict(
        humrel=np.full((n, 48), case.state.fast.humrel),
        qsurf=np.full((n, 48), case.state.fast.qsurf),
        growth=np.full((n, 48), growth),
        gpp=np.zeros((n, 48)),
        active=np.zeros((n, 48), dtype=bool),
        gsmean=np.zeros((n, 48)),
        temp_sol=np.full((n, 48), 280.0),
        stempdiag=np.full((n, 48, 11), 280.0),
        shumdiag=np.full((n, 48, 11), 0.4),
        next_humrel=np.full(n, case.state.fast.humrel),
        next_qsurf=np.full(n, case.state.fast.qsurf),
        carbon=np.tile(plant.carbon, (n, 1)),
        **{key: np.full(n, getattr(plant, key)) for key in ("lai", "veget", "vcmax", "temp_growth")},
    )
    return daily, z


def fake_audit(fields, initial, final, offset, year):
    np.testing.assert_array_equal(fields["clock"], int(initial.clock) + 48 * np.arange(1, ref.DAYS + 1))
    assert int(final.clock) == fields["clock"][-1] and offset == 0 and year == ref.YEARS[0]
    return dict(
        closure=dict.fromkeys(ref.CLOSURES, 0.0), annual=annual(), last_clock=int(final.clock), min_soil_K=280.0
    )


class Data:
    def __init__(self, case, folder, row):
        self.value = case
        self.paths = {(SITE, 6): ("synthetic", folder, folder, row)}
        self.rows = {SITE: row}

    def case(self, site, years):
        assert site == SITE and years == 6
        return self.value


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    # Keep the source's physical/numeric and label-reader guards. Substitute
    # a deterministic one-year transition for the checked native six-year run.
    # Synthetic receipts describe one simulated logical CPU, independent of
    # the runner's real affinity. Never repin pytest or other tests.
    monkeypatch.setattr(psutil.Process, "cpu_affinity", lambda self: [19])
    monkeypatch.setattr(ref, "DAYS", 365)
    monkeypatch.setattr(ref.old, "DAYS", 365)
    monkeypatch.setattr(ref, "BASE", Path("enrich"))
    monkeypatch.setattr(ref, "audit", fake_audit)
    origin = dict(case="source-case", mode="control", forcing="source-forcing", bundle={"package": "package"})
    params = np.array([50.0, 0.25, 0.2, 8.0])
    case = SimpleNamespace(
        site=Site(np.array(2.75)),
        state=State(
            np.array(ref.CLOCK),
            Fast(np.array(0.4), np.array(0.01)),
            Plant(np.array(1.0), np.array(0.7), np.array(20.0), np.array(298.0), np.ones(21)),
        ),
        params=params,
        days=make_days([318.57]),
        origin=origin,
    )
    folder = tmp_path / "original"
    target = folder / "labels" / SITE
    target.mkdir(parents=True)
    daily, z = native_arrays(case)
    fields = ref.package.flatten(daily)
    fields.update(z)
    base_sha = ref.package.save_npz(target / "base.npz", fields)
    original = dict(
        format=1,
        origin=origin,
        days=ref.DAYS,
        source=ref.scripts(ref.old.PHYSICAL_SOURCE),
        script=ref.scripts(("daily_labels",)),
        arms=dict(base=dict(sha=base_sha, multipliers=[1.0] * 4, parameters=params.tolist(), annual=annual())),
    )
    ref.write(target / "run.json", original)
    row = dict(site=SITE, arms={"base": base_sha}, report=ref.sha(target / "run.json"))
    data = Data(case, folder, row)
    source = dict(
        origin=origin,
        parameters=params.tolist(),
        arjv=float(case.site.arjv),
        original=dict(report=row["report"], daily=base_sha, parameters=params.tolist(), name="base", annual=annual()),
        co2=[318.57],
    )
    runtime = dict(backend="cpu", x64=True, disable_jit=False, source_sha256="package")
    spec = dict(
        protocol=ref.PLAN_SHA,
        selection=ref.SELECTION,
        runtime=runtime,
        physics=ref.PHYSICS,
        source=ref.scripts(ref.SOURCES),
        inputs={SITE: {"synthetic": True}},
        sites=[SITE],
        fit=[],
        diagnostic=[SITE],
        long=[],
        short=[SITE],
        pilots=[SITE],
    )
    monkeypatch.setattr(ref, "source_input", lambda *_: source)
    stamp = "test-contract"
    monkeypatch.setattr(ref, "frozen_contract", lambda *_: (spec, stamp))
    return SimpleNamespace(
        root=tmp_path,
        output=ref.folder_of(tmp_path),
        case=case,
        data=data,
        source=source,
        spec=spec,
        stamp=stamp,
        ids=dict(cpu=19, physics=ref.PHYSICS, backend="cpu", precision="float64", command=["synthetic"]),
    )


class Compiler:
    def __init__(self):
        self.calls = 0

    def get(self, values):
        self.calls += 1
        return "synthetic", dict(reused=self.calls > 1)


def install_execution(monkeypatch, tiny, *, science=None, technical=None, zero_shift=0.0):
    def execute(exe, site, state, params, days):
        assert exe == "synthetic"
        np.testing.assert_array_equal(site.arjv, tiny.case.site.arjv)
        np.testing.assert_array_equal(state.clock, ref.CLOCK)
        np.testing.assert_array_equal(days.end_clock, tiny.case.days.end_clock)
        factor = next(
            f for f in ref.FACTORS.values() if np.array_equal(days.air.ccanopy, tiny.case.days.air.ccanopy * f)
        )
        name = next(
            arm for arm in ref.ARMS if np.array_equal(params, tiny.case.params * np.asarray(ref.native.ARMS[arm]))
        )
        key = ref.arm_key(factor, name)
        if key == technical:
            raise OSError("synthetic I/O failure")
        daily, z = native_arrays(tiny.case, growth=0.5 if factor == 1 else 0.5 + factor - 1)
        if key == ref.CONTROL:
            z["growth"][0, 0] += zero_shift
        if key == science:
            z["gpp"][0, 0] = 1.0
        end = tiny.case.state._replace(clock=days.end_clock[-1])
        return (end, (daily, z)), dict(cpu_s=0.0, wall_s=0.0)

    monkeypatch.setattr(ref, "execute", execute)


def make_args(tiny, phase="pilot", shard=None):
    return SimpleNamespace(root=tiny.root, output=tiny.output, cpu=19, phase=phase, shard=shard)


def attempt(tiny, number=1):
    compiler = Compiler()
    receipt = ref.process_attempt(
        make_args(tiny), tiny.spec, tiny.stamp, SITE, tiny.data, compiler, psutil.Process(), tiny.ids, number
    )
    return receipt, compiler


def summary(tiny):
    return ref.site_summary(tiny.root, tiny.output, tiny.spec, tiny.stamp, SITE, rehash=True)


def test_fit_five_arms_and_full_independent_seal(tiny, monkeypatch):
    tiny.spec.update(fit=[SITE], diagnostic=[], short=[])
    install_execution(monkeypatch, tiny)
    item, compiler = attempt(tiny)
    assert compiler.calls == 6 and item["status"] == "admitted" and item["zero_control"]
    assert not item["unattempted"] and not item["unverified"]
    assert tuple(item["arms"]["1.2"]) == ref.ARMS and "1.1" not in item["arms"]
    assert "c100-base-diagnostic.npz" not in item["files"]  # Exact control keeps no redundant array.
    row = summary(tiny)
    assert row["role"] == "fit" and row["group"] == "fit"
    for arm in ref.ARMS:
        params, fields = ref.read(tiny.root, row, tiny.case, 1.2, arm)
        np.testing.assert_array_equal(params, tiny.case.params * np.asarray(ref.native.ARMS[arm]))
        np.testing.assert_array_equal(fields["growth"], 0.5 + 1.2 - 1)
    for phase, shard in [("pilot", None), *(("batch", i) for i in range(4))]:
        ref.collect(
            make_args(tiny, phase, shard),
            tiny.spec,
            tiny.stamp,
            tiny.data,
            psutil.Process(),
            tiny.ids,
            (process_time(), perf_counter()),
        )
    stage = make_args(tiny, "finalize")
    record, key = ref.finalize(
        stage, tiny.spec, tiny.stamp, tiny.data, psutil.Process(), tiny.ids, (process_time(), perf_counter())
    )
    assert record["summary"]["zero_controls"] == 1 and record["summary"]["new_labels"] == 5
    with pytest.raises(ValueError, match="verification"):
        ref.sealed(tiny.root, tiny.spec["runtime"], tiny.data)
    ref.verification(
        make_args(tiny, "verify"),
        tiny.spec,
        tiny.stamp,
        tiny.data,
        psutil.Process(),
        tiny.ids,
        (process_time(), perf_counter()),
    )
    rows, proof = ref.sealed(tiny.root, tiny.spec["runtime"], tiny.data)
    assert rows[SITE] == row and proof["teacher"] == key and proof["selection"] == ref.SELECTION
    assert proof["verification"] == ref.sha(tiny.output / "verification/attempt-0001/run.json")


def test_scientific_partial_is_retained_and_successful_arm_is_readable(tiny, monkeypatch):
    install_execution(monkeypatch, tiny, science="c110-base")
    item, compiler = attempt(tiny)
    assert item["status"] == "physical_failed" and item["zero_control"] and compiler.calls == 3
    assert item["failures"]["c110-base"]["phase"] == "native audit"
    row = summary(tiny)
    assert "1.1" not in row["arms"] and tuple(row["arms"]["1.2"]) == ("base",)
    params, _ = ref.read(tiny.root, row, tiny.case, 1.2, "base")
    np.testing.assert_array_equal(params, tiny.case.params)
    with pytest.raises(ValueError, match="did not complete"):
        ref.read(tiny.root, row, tiny.case, 1.1, "base")
    ref.process_site(make_args(tiny), tiny.spec, tiny.stamp, SITE, tiny.data, compiler, psutil.Process(), tiny.ids)
    assert compiler.calls == 3 and len(ref.old.attempt_paths(tiny.output, SITE)) == 1


@pytest.mark.parametrize("shift, admitted", [(2e-9, True), (2e-7, False)])
def test_nonexact_zero_retains_data_and_independent_readback(tiny, monkeypatch, shift, admitted):
    install_execution(monkeypatch, tiny, zero_shift=shift)
    item, _ = attempt(tiny)
    assert item["zero_control"] is admitted
    assert item["status"] == ("admitted" if admitted else "physical_failed")
    assert "c100-base-diagnostic.npz" in item["files"]
    row = summary(tiny)
    verified = ref.verify_site(tiny.root, tiny.spec, tiny.stamp, tiny.data, SITE, row)
    check = verified["attempts"][0]["zero"]
    assert check["status"] == "checked" and check["certified"] is admitted and not check["exact"]


def test_technical_retry_and_reject_wrong_factor_or_raw_hash(tiny, monkeypatch):
    install_execution(monkeypatch, tiny, technical="c120-base")
    item, _ = attempt(tiny)
    assert item["status"] == "technical_failed" and item["zero_control"]
    prior = summary(tiny)["receipt"]
    install_execution(monkeypatch, tiny)
    ref.process_site(make_args(tiny), tiny.spec, tiny.stamp, SITE, tiny.data, Compiler(), psutil.Process(), tiny.ids)
    row = summary(tiny)
    assert row["status"] == "admitted" and row["attempts"][0]["receipt"] == prior
    swapped = dict(row, arms={"1.2": row["arms"]["1.1"]})
    with pytest.raises(ValueError, match="concentration or label proof"):
        ref.read(tiny.root, swapped, tiny.case, 1.2, "base")
    folder = tiny.root / row["folder"]
    path = folder / "c120-base.npz"
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="changed"):
        ref.read(tiny.root, row, tiny.case, 1.2, "base")
    with pytest.raises(ValueError, match="digest"):
        summary(tiny)


def test_source_binds_original_five_arms_and_effective_co2_switches(tmp_path, monkeypatch):
    original = tmp_path / "original"
    weather = original / "cases" / SITE / "weather"
    labels = original / "labels" / SITE
    bundle = original / "bundles" / SITE
    for p in (weather, labels, bundle):
        p.mkdir(parents=True)
    deck = bundle / "used_run.def"
    deck.write_text("DOWNREGULATION_CO2 = n\nRIVER_ROUTING = n\n", encoding="utf8")
    co2 = [318.57, 319.2, 320.0, 321.1, 322.1, 322.48]
    ref.write(weather / "run.json", dict(years=[dict(co2=x) for x in co2]))
    params = np.array([50.0, 0.25, 0.2, 8.0])
    arms = {
        k: dict(
            sha="ordinary-" + k,
            parameters=(params * np.asarray(ref.native.ARMS[k])).tolist(),
            multipliers=list(ref.native.ARMS[k]),
        )
        for k in ref.ARMS
    }
    ref.write(labels / "run.json", dict(arms=arms))
    source = dict(
        origin=dict(
            weather=ref.sha(weather / "run.json"),
            bundle={"deck": ref.sha(deck), "site_code": SITE, "start": {"site": SITE}},
        ),
        arjv=2.75,
        parameters=params.tolist(),
    )
    declared = dict(
        case_folder="original",
        label_folder="original",
        report=ref.sha(labels / "run.json"),
        arms={k: v["sha"] for k, v in arms.items()},
    )
    monkeypatch.setattr(ref.old, "source_input", lambda *_: source)
    actual = ref.source_input(tmp_path, declared, SITE)
    assert actual["co2"] == co2 and actual["ordinary"] == arms
    assert actual["co2_flags"] == {"DOWNREGULATION_CO2": False, "RIVER_ROUTING": False, "routing_active": False}
    deck.write_text("DOWNREGULATION_CO2 = n\nRIVER_ROUTING = y\n", encoding="utf8")
    source["origin"]["bundle"]["deck"] = ref.sha(deck)
    actual = ref.source_input(tmp_path, declared, SITE)
    assert actual["co2_flags"] == {"DOWNREGULATION_CO2": False, "RIVER_ROUTING": True, "routing_active": False}
    source["origin"]["bundle"]["start"]["site"] = "other"
    with pytest.raises(ValueError, match="one station"):
        ref.source_input(tmp_path, declared, SITE)
    source["origin"]["bundle"]["start"]["site"] = SITE
    deck.write_text("DOWNREGULATION_CO2 = y\nRIVER_ROUTING = n\n", encoding="utf8")
    source["origin"]["bundle"]["deck"] = ref.sha(deck)
    with pytest.raises(ValueError, match="disabled downregulation"):
        ref.source_input(tmp_path, declared, SITE)

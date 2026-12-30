"""Boundary tests for the independent physical entry and native controls.

No local trajectory or XLA compilation.
"""

import copy

import pytest

from research.compact_physics.physical import inputs, reference


def test_reference_requires_same_control():
    site = next(iter(reference.PINS))
    case = dict(
        site=site,
        njsc=1,
        date0=715765,
        role="train",
        weather=[dict(snow=0) for _ in range(50)],
        effective=dict(VCMAX25=65),
        executed=dict(VCMAX25=65),
    )
    full = dict(input=copy.deepcopy(case), key=site, through=2010)
    reference.verify_origin(site, case, full)
    for delta in [
        dict(role="test"),
        dict(date0=715766),
        dict(executed=dict(VCMAX25=66)),
        dict(weather=case["weather"][:-1]),
        dict(njsc=2),
    ]:
        with pytest.raises(ValueError, match="unmatched"):
            reference.verify_origin(site, case | delta, full)
    with pytest.raises(ValueError, match="unmatched"):
        reference.verify_origin(site, case, full | dict(through=2009))
    full["input"]["weather"][-1]["snow"] = 1
    with pytest.raises(ValueError, match="unmatched"):
        reference.verify_origin(site, case, full)


def test_population_checks_bytes_before_decode(tmp_path):
    (tmp_path / "population.json").write_text("{}", encoding="ascii")
    with pytest.raises(ValueError):
        inputs.population(tmp_path)


def test_real_calendar_midnight_and_water_features():
    from types import SimpleNamespace

    import numpy as np

    from research.compact_physics.physical import core, packets

    np.testing.assert_array_equal(core.day_number([1, 47, 48, 17519, 17520, 17521]), [1, 1, 2, 361, 1, 1])
    rain = np.zeros((2, 48))
    snow = rain.copy()
    rain[0, 5] = 0.009
    snow[1, 6] = 0.012
    m = np.zeros((*rain.shape, 13))
    m[..., 7] = rain / 1800
    m[..., 8] = snow / 1800
    d = SimpleNamespace(met=m, air=SimpleNamespace(precip_rain=rain, ccanopy=rain + 365.0), precip_snow=snow)
    out = packets.atmosphere(d)
    np.testing.assert_array_equal(out["weather"][..., 7], np.log1p(m[..., 7] * 1800))
    np.testing.assert_array_equal(out["weather"][..., 13], np.log1p(snow))
    np.testing.assert_array_equal(out["Snowf"], m[..., 8])
    d.precip_snow = rain.copy()
    with pytest.raises(AssertionError):
        packets.atmosphere(d)


def test_no_legacy_or_guessed_phase_fields():
    from research.compact_physics import activity
    from research.compact_physics.physical import packets

    legacy = {"column.v" + str(i): i for i in range(45)}
    with pytest.raises(ValueError):
        packets.state_parts(legacy)
    extra = (
        {"liquid", "frozen"}
        | {"active." + k for k in activity.AltCalcDocResult._fields}
        | {"pack." + k for k in activity.snow.Pack._fields}
    )
    full = legacy | dict.fromkeys(extra, 1)
    assert len(packets.state_parts(full)) == 25
    for k in extra:
        with pytest.raises(ValueError):
            packets.state_parts({name: v for name, v in full.items() if name != k} | {"pack.guess": 1})


def test_tiny_loss_requires_the_actual_gone_transition():
    import numpy as np

    from research.compact_physics.physical.water import explain

    x = dict(
        soil_balance=0.0,
        snow_balance=-1e-6,
        combined_balance=-1e-6,
        canopy_balance=0.0,
        gone_in_snowrho=np.full(3, 200.0),
        gone_in_snowdz=np.full(3, 5e-9 / 3),
        gone_out_snowrho=np.full(3, 200.0),
        gone_out_snowdz=np.zeros(3),
        gone_out_snowliq=np.zeros(3),
        gone_out_snowmelt=0.0,
        snowfall=1e-6,
        previous_snow=0.0,
        melt=0.0,
        snow_mass=0.0,
        vevapsno=0.0,
    )
    assert explain(x, {}) == "thin_snow"
    for delta in [
        dict(melt=1e-14),
        dict(snow_mass=1e-9),
        dict(snowfall=0.0),
        dict(gone_in_snowdz=np.full(3, 5.0e-9)),
        dict(combined_balance=0.0),
        dict(soil_balance=np.nan),
    ]:
        with pytest.raises(ValueError):
            explain(x | delta, {})


def test_placement_never_removes_a_physical_role():
    from research.compact_physics.physical.panel import BUDGET, FULL, RESERVED, order

    pop = {str(i): dict(njsc=i % 5 + 1) for i in range(669)}
    n, seconds, width = FULL
    assert n == 24 and width == 4 and seconds * n + RESERVED <= BUDGET
    results = [order(list(pop), pop, n, r) for r in range(n)]
    assert len({s[0] for s in results}) == n and all(len(s) == len(set(s)) == 669 for s in results)
    with pytest.raises(ValueError):
        order(["0", "0"], pop, n, 1)


def test_envelope_can_only_raise_required_files_and_space():
    from types import SimpleNamespace

    from research.compact_physics.supply import quota

    body = (f"Disk quotas for usr liwei (uid 10341):\n  {quota.HEADER}\n{quota.RT}\n  8 0 0 - 9 0 0 -").encode()
    r = quota.snapshot(body, 100, b"Block grace time: 2w; Inode grace time: 2w\n")

    def f(a, b):
        disk = SimpleNamespace(f_bavail=quota.RUN["kib"], f_frsize=1024, f_favail=2000, f_files=3000)
        return quota.capacity(r, body, now=100, horizon=300, disk=disk, minimum=dict(kib=a, entries=b))

    assert f(1, 1)["kib"]["project_budget"] == quota.RUN["kib"]
    with pytest.raises(ValueError, match="filesystem entries"):
        f(1, 2001)
    with pytest.raises(ValueError, match="filesystem kib"):
        f(1 + quota.RUN["kib"], 1)


def test_probe_uses_the_real_midnight_and_next_read():
    import numpy as np

    from research.compact_physics.physical.inlets import picked
    from research.compact_physics.physical.probe import WANTED

    clocks = picked(WANTED, 17520)
    assert len(clocks) == len(set(clocks)) == 1162
    assert {18635, 31739, 31835, 31877, 31878, 31920, 31921}.issubset(clocks)
    assert picked([365], 17520)[-1] == 35040
    assert picked([300], 17520)[[0, -2, -1]].tolist() == [31873, 31920, 31921]
    for days in ([1], [2, 2], [301, 300], [366], []):
        with pytest.raises(ValueError):
            picked(np.array(days), 17520)


def test_inlet_comparison_rejects_wrong_arm_and_clock():
    from research.compact_physics.physical.probe import CONTROL, validate_weather

    params = [60.0, 1.0e-6, 0.39, 100.0]
    effective = dict(VCMAX25=params[0])
    common = dict(site=CONTROL, njsc=1, arjv=2.5, parameters=params)
    cold = dict(
        **common,
        before=effective,
        after=effective,
        deck_sha256="d",
        forcing_sha256="f",
        co2=300.0,
        first_forcing={},
        year=1961,
        initial_clock=0,
        last_clock=17520,
        endpoint=dict(biomass=1.2),
    )
    nxt = dict(cold, year=1962, initial_clock=17520, last_clock=35040, initial=1.2)
    src = dict(
        **common,
        executed=effective,
        effective=effective,
        role="train",
        deck="d",
        date0=715765,
        weather=[dict(year=y, original_sha="f", first_forcing={}, co2=300.0) for y in (1961, 1962)],
    )
    validate_weather(cold, nxt, src)
    for k, v in {
        "initial_clock": 17519,
        "initial": 0,
        "first_forcing": {"rain": "other"},
        "deck_sha256": "e",
        "after": {},
        "njsc": 4,
    }.items():
        with pytest.raises(ValueError):
            validate_weather(cold, dict(nxt, **{k: v}), src)
    with pytest.raises(ValueError):
        validate_weather(cold, nxt, dict(src, role="test"))


def test_midnight_requires_the_real_first_interval_and_previous_ice():
    import numpy as np

    from research.compact_physics.physical import windows
    from research.monthly_coarse_graining.compact_carbon import CompactCarbonState

    layer = np.arange(33, dtype=float).reshape((3, 11))
    pools = np.arange(63, dtype=float).reshape((3, 21))
    plant = CompactCarbonState(np.roll(pools, 1, axis=0), *(np.ones(3) for _ in range(10)))
    d = dict(
        fast=np.ones(3),
        plant=plant,
        inundation=np.ones(3),
        liquid=np.roll(layer, 1, axis=0),
        active=np.zeros(3),
        pack=np.ones(3),
    )
    extra = {"selected": np.array([1, 1, 2]), "before": d}
    edge = dict(liquid=layer, carbon=pools, frozen=(layer + 1) / 50.0)
    prev = windows.midnight(extra, edge, 1, 96)
    np.testing.assert_array_equal(prev.frozen, edge["frozen"][0])
    np.testing.assert_array_equal(prev.column.plant.carbon, pools[0])
    assert int(prev.clock) == 96
    for i, k in ((0, 48), (2, 144), (1, 97), (1, 17520)):
        with pytest.raises(ValueError):
            windows.midnight(extra, edge, i, k)
    with pytest.raises(AssertionError):
        windows.midnight(extra, dict(edge, liquid=layer + 1), 1, 96)


def test_daily_hook_takes_full_pre_day_state_with_actual_absolute_clock(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from research.compact_physics.physical import inlets

    def callback(fn, *args, ordered):
        assert ordered
        fn(*args)

    monkeypatch.setattr(inlets, "jnp", np)
    monkeypatch.setattr(
        inlets,
        "jax",
        SimpleNamespace(
            debug=SimpleNamespace(callback=callback),
            tree=SimpleNamespace(map=lambda fn, x: fn(x)),
            lax=SimpleNamespace(cond=lambda active, yes, no: yes() if active else no()),
        ),
    )
    visits = []
    monkeypatch.setattr(inlets, "slow", lambda x: x.day_only)
    table = {}

    def run(**kw):
        visits.append(kw["day_index"])
        return kw["previous_state"]

    tap = inlets.daily_hook(np.array([31873]), table, run)
    for k in (31824, 31872):
        previous = SimpleNamespace(source_clock_runtime=SimpleNamespace(last_applied_istp=k), day_only=np.array([k, 7]))
        assert tap(previous_state=previous, day_index=2) is previous
        previous.day_only[:] = 0
    assert visits == [2, 2] and list(table) == [31873]
    np.testing.assert_array_equal(table[31873], [31872, 7])


def test_reader_binds_execution_version_and_aggregate_budget():
    from research.compact_physics.global_validation import inventory
    from research.compact_physics.physical import harvest, panel

    batch = dict(label="panel-01", pilot=False, job="17806060", ranks=24, code="a" * 40)
    manifest = dict(
        producer=batch["code"],
        reader="b" * 40,
        sources=[batch],
        plan=inventory.PLAN,
        incomplete=False,
        used=panel.BUDGET - 2400,
        preflight=dict(label="roll-sample-01", sha="0" * 64),
    )
    harvest.permit(manifest, "b" * 40, False)
    for changes in (
        dict(used=panel.BUDGET - 2399),
        dict(reader="d" * 40),
        dict(sources=[batch, batch]),
        dict(producer="e" * 40),
        dict(sources=[]),
        dict(preflight=dict(label="../other", sha="0" * 64)),
        dict(sources=[dict(batch, pilot=True)]),
    ):
        with pytest.raises(ValueError):
            harvest.permit(dict(manifest, **changes), "b" * 40, False)


def test_reader_reductions_do_not_change_water_votes_or_permit_large_errors():
    import numpy as np

    from research.compact_physics.physical import harvest
    from research.compact_physics.source_water import contract, ledger

    ref = {k: ledger.describe(np.array([1e-11, -2e-12, 1e-10])) for k in contract.CHANNELS}
    ref.update(strict=True, warnings=0)
    again = copy.deepcopy(ref)
    x = again["soil_balance"]
    x["signed"] = np.nextafter(x["signed"], 0.0)
    assert harvest.compare_water(ref, again).keys() == {"soil_balance.signed"}
    for key, value in [("count", 1), ("signed", 0.0), ("warning_signed", 1e-25), ("maximum", 0.0), ("absolute", 1.0)]:
        alt = copy.deepcopy(ref)
        alt["soil_balance"][key] = value
        with pytest.raises(ValueError):
            harvest.compare_water(ref, alt)
    with pytest.raises(ValueError):
        harvest.compare_water(ref, dict(again, strict=False))


def test_reader_incomplete_never_replaces_a_physical_exit(tmp_path):
    from research.compact_physics.physical import harvest
    from research.compact_physics.renewal import records

    site = "001.0-071.0"
    plan = dict(sites={site: dict(isolation="train")})
    batch = dict(label="panel-01", pilot=False, job="100", ranks=1, code="a" * 40)
    (tmp_path / "panel-01").mkdir()
    with pytest.raises(ValueError):
        harvest.pick(tmp_path, [site], [batch], plan)
    evidence, _ = harvest.pick(tmp_path, [site], [batch], plan, incomplete=True)
    assert evidence[site] == []
    for job, label in [("100", "panel-01"), ("101", "panel-02")]:
        dest = tmp_path / label / "train" / site
        dest.mkdir(parents=True)
        records.write(
            dest / "seal.json",
            records.encode(dict(status="physical_exit", key=site, role="train", rank=0, code=batch["code"])),
        )
    seen, _ = harvest.pick(tmp_path, [site], [batch], plan)
    assert not seen[site][0]["exit_read"]
    with pytest.raises(ValueError, match="unjustified retry"):
        harvest.pick(tmp_path, [site], [batch, dict(batch, label="panel-02", job="101")], plan, incomplete=True)


def test_observation_covers_old_failures_without_switching_the_physics():
    from research.compact_physics.physical import observe

    cuts = observe.cuts()
    dry = cuts[observe.DRY]
    snow = cuts[observe.SNOW]
    assert len(set(dry)) == 25 and len(snow) == 3
    assert 22632 in dry and 3795 in snow
    assert [x // 48 + 1 for x in snow] == [79, 80, 127]
    assert len({k % 48 for k in dry}) == 1 and all(k % 48 for k in dry + snow)


def test_journal_requires_signed_unbroken_prefix_even_with_unfinished_tail(tmp_path, monkeypatch):
    import hashlib
    import json

    from research.compact_physics.physical import focus

    name = tmp_path / "years.jsonl"
    rows = [dict(year=1961 + i, prior=i or None, digests=[i + 1] * 13, final=i + 1) for i in range(24)]

    def write():
        data = b"".join((json.dumps(row) + "\n").encode() for row in rows)
        name.write_bytes(data + b"unsealed")
        return hashlib.sha256(data).hexdigest()

    pins = {focus.DRY: write()}
    monkeypatch.setattr(focus, "PINS", pins)
    assert focus.journal(name, focus.DRY) == rows
    rows[19]["prior"] = 555
    token = write()
    with pytest.raises(ValueError, match="prefix"):
        focus.journal(name, focus.DRY)
    pins[focus.DRY] = token
    with pytest.raises(ValueError, match="broken"):
        focus.journal(name, focus.DRY)


def test_same_input_variants_keep_underlying_arm_and_exchange_one_layer_group():
    from collections import namedtuple

    from research.compact_physics.physical import differential

    Row = namedtuple("Row", "fast liquid plant inundation")
    Fast = namedtuple("Fast", "soil humrel")
    Water = namedtuple("Water", "soil")
    Layer = namedtuple("Layer", "mc us roots")

    def row(x):
        return Row(Fast(Water(Layer(x, x + 1, x + 2)), x + 3), x + 4, x + 5, x + 6)

    a, b = row(0), row(20)
    # The original common perturbations have their own structural controls.
    from unittest.mock import patch

    with patch.object(differential, "VARIANTS", lambda *_: ()):
        variants = dict(differential.variants(a, b))
    assert variants["profile_mc"].liquid == b.liquid
    assert variants["profile_mc"].fast.soil.soil == Layer(20, 1, 2)
    assert variants["profile_roots_reverse"].fast.soil.soil == Layer(20, 21, 2)
    assert variants["profile_us"].fast.soil.soil == Layer(0, 21, 2)
    assert variants["profile_us"].liquid == a.liquid
    assert variants["profile_mc_reverse"].fast.humrel == b.fast.humrel
    assert a == row(0) and b == row(20)


def test_shared_sweep_requires_same_state_weather_and_deck(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from research.compact_physics.physical import observe

    called = []

    def visit(*args, **kwargs):
        called.append(1)
        return None, len(called)

    def window(folder, log, start, days, clock, deck):
        policy = SimpleNamespace(deck=deck, source=True)
        return observe.annual.kernel(start["site"], start["prior"], start["params"], days, log, water_audit=policy)

    monkeypatch.setattr(observe.annual, "kernel", visit)
    monkeypatch.setattr(observe.windows, "cut_control", window)
    cut = observe.shared_replay()
    start = dict(site=object(), params=object(), prior=np.array([1.0]))
    days = np.array([1.0, 2.0])
    log = {}
    assert cut(None, log, start, days, 1, "a") == cut(None, log, start, days, 2, "a") == (None, 1)
    assert log["reused_annual_observation"] == 1
    start["prior"][0] = 4
    assert cut(None, {}, start, days, 3, "a") == (None, 2)
    days[1] = 0
    assert cut(None, {}, start, days, 4, "a") == (None, 3)
    assert cut(None, {}, start, days, 5, "b") == (None, 4)
    assert observe.annual.kernel is visit


def test_layer_diagnosis_uses_both_neighbors_and_integrates_column():
    import numpy as np

    from research.compact_physics.physical import route_audit

    dz = np.r_[0.0, 2.0 ** np.arange(10)]
    m = np.full((2, 11), 0.045)
    m[1, 7] += 1.0e-6
    sums = route_audit.volume(m, dz)
    assert sums[0].sum() == pytest.approx(dz.sum() * 0.045)
    assert sums[1, 6] - sums[0, 6] == pytest.approx(1e-6 * dz[7] / 8)
    assert np.array_equal(np.nonzero(sums[0] != sums[1])[0], [6, 7, 8])
    assert route_audit.first([101, 102], [False, True]) == 102
    assert route_audit.first([101, 102], [False, False]) is None


def test_native_annual_restoration_requires_both_clock_anchors_and_all_bytes():
    from types import SimpleNamespace

    import numpy as np

    from jax_orchidee.driver.source_clock import SourceClockBinding
    from research.compact_physics.physical import annual_layout as layout

    def byte(n):
        return np.frombuffer(np.int64(n).tobytes(), dtype=np.uint8)

    fields = {"leaf0": byte(17519), "leaf370": byte(35040), "leaf371": byte(0), "leaf372": byte(17521)}
    setup = SimpleNamespace(
        forcing_year=1962, binding=SourceClockBinding("fixture", "noleap", 715765.0, 1800.0, 715765, 0.0, 17520)
    )
    r = layout.runtime(fields, 1962, setup)
    assert int(r.last_applied_istp) == 35040
    for key in fields:
        with pytest.raises(ValueError, match="clock"):
            layout.runtime(dict(fields, **{key: byte(44)}), 1962, setup)
    with pytest.raises(ValueError, match="structure"):
        layout.recover({"leaf_count": 373}, fields, r, 1962, "unused")


def test_repeated_year_schema_holds_no_numerical_state():
    from types import SimpleNamespace

    import numpy as np

    from research.compact_physics.physical import annual_layout as layout

    def sample(x):
        return SimpleNamespace(fields_by_component={"flux": {"rain": np.array([x]), "days": {"x": np.array([x + 1])}}})

    assert layout.describe(sample(3.14)) == layout.describe(sample(61.2))
    assert layout.describe(sample(1)) != layout.describe(sample(1.0))


def test_reject_unrecognized_checkpoint_class_and_hash(tmp_path):
    import hashlib
    import pickle

    from research.compact_physics.physical import host_packets

    file = tmp_path / "not-a-state.pkl"
    buf = pickle.dumps(complex(1, 1))
    file.write_bytes(buf)
    with pytest.raises(ValueError, match="checksum"):
        host_packets.read(file, "0" * 64)
    with pytest.raises(pickle.UnpicklingError, match="unexpected"):
        host_packets.read(file, hashlib.sha256(buf).hexdigest())


def test_host_reference_numeric_protocol5_and_role_isolation(tmp_path):
    import io
    import pickle

    import numpy as np

    from research.compact_physics.physical import archive_view, host_packets

    a = np.arange(42, dtype=np.float64).reshape(6, 7)
    np.testing.assert_array_equal(host_packets.Reader(io.BytesIO(pickle.dumps(a, protocol=5))).load(), a)
    group = {"items": {"physical": {"role": "test"}}, "release": False}
    with pytest.raises(ValueError, match="isolation"):
        archive_view.read_group(group, tmp_path, "test", "physical")
    with pytest.raises(ValueError, match="isolation"):
        archive_view.read_group(group, tmp_path, "train", "physical")


def test_window_observation_retains_a_failed_label_and_a_subthreshold_mask():
    import numpy as np

    from research.compact_physics.physical import window_review as w

    samples = {
        ("s", 1): dict(
            istp=np.array([49]),
            Snowf=np.array([0.0]),
            shumdiag=np.array([[0.0, 0.2]]),
            roots=np.zeros((1, 2)),
            us=np.zeros((1, 2)),
            rootsink=np.zeros((1, 2)),
        )
    }
    base = dict(site="s", k="49", step="1", level="1", native="1e-16", compact="0")
    result = w.trace(samples, [base], True)[0]
    assert result["sign_change"] and not result["above"] and result["us"] == 0
    cell = dict(
        base,
        level="2",
        field="shumdiag",
        native="0.21",
        compact="0.2",
        same_gap="0",
        self_gap="0",
        limit=str(1e-8 + 1e-10 * 0.21),
    )
    assert w.trace(samples, [cell], False)[0]["above"]
    with pytest.raises(ValueError, match="phase"):
        w.trace(samples, [dict(cell, step="2")], False)
    with pytest.raises(ValueError, match="changed"):
        w.trace(samples, [dict(cell, compact="0.19")], False)
    with pytest.raises(ValueError, match="gate"):
        w.trace(samples, [dict(cell, limit="1e-5")], False)


def test_full_ledger_and_partial_references_have_different_rights():
    import numpy as np

    from research.compact_physics.physical import pairs

    full = np.zeros((18250, 6))
    candidate = np.zeros((18250, 10))
    exact = pairs.six(full, candidate)
    assert exact["all_six"] and not exact["matched"]
    candidate[1, 0] = 1e-17
    hit = pairs.six(full, candidate)
    assert not hit["all_six"] and hit["over"] == 0 and hit["zero_mismatch"] == 1
    full[1, 0] = -1e-17
    flip = pairs.six(full, candidate)
    assert flip["signs"] == 1 and flip["zero_mismatch"] == 0 and not flip["all_six"]


def test_paper_annual_gate_does_not_release_endpoints_or_reconstruct_1995():
    import numpy as np

    from research.compact_physics.physical import score

    a = np.ones((50, 4))
    ends = np.stack([np.arange(50), 2 * np.arange(50)], axis=-1).astype(float)
    true_end = ends[-2:].copy()
    true_end[0, 0] += 2
    info, old = score.totals("s", "test", a, ends, a, true_end)
    assert info["paper"] and not old and info["AGB_gain15"] == 15 and info["BGB_gain49"] == 98
    assert info["paper_g1_AGB_final"] == 2 and info["paper_g1_AGB_sign_count"] == 1
    assert "paper_g15_AGB_final" not in info
    change = ends.copy()
    change[34, 0] += 1.25
    diff = score.curve(ends, change)
    assert diff["g15_AGB_final"] == 1.25 and diff["end_AGB_peak"] == 1.25 and diff["end_AGB_worst"] == 1995
    with pytest.raises(ValueError, match="history role"):
        score.totals("s", "test", a, ends, a, true_end, (a, ends, {}))


def test_global_evidence_marks_changed_and_unseen_water_events():
    from research.compact_physics.physical import score

    zero = dict(reason="thin_snow", soil_balance=0.0, snow_balance=-1e-6, combined_balance=-1e-6)
    now = [dict(zero, k=k) for k in (1, 48, 17521)]
    before = {1: [0.0, -1e-6, -1e-6], 48: [0.0, -2e-6, -2e-6], 49: [0.0, -1e-6, -1e-6]}
    v = list(score.water("s", "train", now, before))
    assert [r["old"] for r in v] == ["equal", "changed", "absent", "new"]
    assert [r["step"] for r in v] == [1, 48, 1, 1] and v[-1]["year"] == 1962
    with pytest.raises(ValueError, match="warning"):
        list(score.water("s", "train", now + now, before))


def test_global_evidence_refuses_incomplete_results_before_paper_scoring():
    from collections import defaultdict
    from types import SimpleNamespace

    from research.compact_physics.physical import verification

    record = {"njsc": 1, "isolation": "train", "latitude": 0, "longitude": 0}
    refs = SimpleNamespace(plan={"sites": {"s": record}}, keys=set())
    table = defaultdict(list)
    item = dict(status="short", through=2009, exit_read=True, attempts=[], error="timeout")
    verification.entries(
        "s", item, {}, {}, refs, {"s": ("train", None, None, True)}, {}, {}, {}, {}, table, {}, "train"
    )
    s = table["sites"][0]
    assert (
        not s["complete"]
        and s["paper"] is None
        and s["strict_water"] is None
        and s["pair"] is None
        and not s["teacher"]
    )


def test_generic_column_requires_driver_not_station_identifiers():
    import inspect

    import numpy as np

    from research.compact_physics.physical import core, independent

    d = {k: np.ones((365, 48)) for k in independent.WEATHER}
    d.update({k: np.ones(shape) for k, shape in independent.STATIC.items()})
    d.update(istp=np.arange(1, 17521).reshape(365, 48), new_year=np.arange(365) == 0)
    assert independent.validate_forcing(d) == 1
    assert independent.simulate is core.simulate
    assert list(inspect.signature(independent.prepare).parameters) == ["context", "forcing"]
    assert inspect.signature(independent.simulate).parameters["mode"].default == "strict"
    with pytest.raises(ValueError, match="extra"):
        independent.validate_forcing(dict(d, site="141.0-075.0"))
    with pytest.raises(ValueError, match="missing"):
        independent.validate_forcing({k: v for k, v in d.items() if k != "precip_snow"})
    with pytest.raises(ValueError, match="salinity"):
        independent.validate_forcing(dict(d, salinity=np.array([np.nan])))
    with pytest.raises(ValueError, match="tide"):
        independent.validate_forcing(dict(d, tide_height=np.ones((1, 583))))
    with pytest.raises(AssertionError):
        independent.validate_forcing(dict(d, istp=d["istp"] + 48))
    d["ccanopy"][11, 42] = 390.3
    with pytest.raises(ValueError, match="CO2"):
        independent.validate_forcing(d)


def test_dry_statement_replay_separates_observed_exit_and_solve(monkeypatch):
    import numpy as np

    from research.compact_physics.physical import source_control as literal

    cfg = dict(
        njsc=1,
        materials=dict(mcr=0.045, mcw_mineral=0.045, mcf_mineral=0.0493, mcs_mineral=0.43, pcent=0.8),
        flags=dict(dyn_nroot_larix=True, NEW_WATSTRESS=False),
        dz_mm=np.arange(11),
    )
    data = dict(
        tri=np.full((1, 11), 0.04), mc=np.full((1, 11), 0.045), liquid=np.full((1, 11), 0.045), under=np.array([True])
    )
    roots = np.zeros((1, 11))
    roots[0, 1] = 1.0
    calls = []

    def mock_run(cmd, input, timeout):
        calls.append(np.fromstring(input.decode().splitlines()[-1], sep=" "))
        return b"0 " * 69

    monkeypatch.setattr(literal.profile_check, "grid", lambda p: None)
    monkeypatch.setattr(literal.subprocess, "check_output", mock_run)
    for flag in (True, False):
        out = literal.fortran("stub", cfg, data, roots, smooth=flag)
        assert out["roots"].shape == (1, 11)
    assert len(calls) == 4
    for p, s in ((0, True), (2, False)):
        row = calls[p]
        np.testing.assert_array_equal(row, calls[p + 1])
        assert bool(row[0]) == s and row[1] == 1
        np.testing.assert_array_equal(row[2:13], data["tri" if s else "mc"][0])
        np.testing.assert_array_equal(row[-11:], roots[0])
    with pytest.raises(ValueError, match="layer inputs"):
        literal.fortran("stub", cfg, dict(data, tri=np.ones((1, 11))), roots, smooth=True)


def test_dry_probe_counts_support_separately_from_tolerance():
    import numpy as np

    from research.compact_physics.physical import event_detail as ev

    tests, events = [], []
    ev.register(
        tests,
        {},
        events,
        np.array([[0.0, 0.0, 1.0]]),
        np.array([[1e-16, 1e-8, 1.0000002]]),
        "roots",
        np.array([122658]),
    )
    assert tests[0]["over"] == 1
    assert tests[0]["positive_switch"] == tests[0]["exact_zero_diff"] == 2
    assert len(events) == 3 and events[1]["index_1based"] == "2"
    a = np.zeros((365, 6))
    b = np.zeros_like(a)
    a[0, 0] = 1.0e-16
    a[0, 1] = -1.0
    a[3, 1] = 1.0
    b[2, 0] = -2.0e-15
    row, flip = ev.flux_summary(a, b)
    assert flip.sum() == row["positive_switch"] == 1 and row["zero_switch"] == 2
    assert row["C_negative"] == 1 and row["switch_npp"] == -1 and row["all_npp"] == 0


def test_trace_uses_source_supply_threshold_but_lpj_positive_test():
    from collections import defaultdict

    import numpy as np

    from research.compact_physics.physical import native_trace

    data = {
        name: dict(
            clock=np.array([17569, 17570]), humrel=np.array([1.0e-8, 0.0]), exit_humrel=np.zeros(2), gpp=np.zeros(2)
        )
        for name in ("F", "C", "B")
    }
    data["C"]["humrel"][0] = 1.00000001e-8
    data["F"]["humrel"][1] = 1.0e-17
    data["F"]["gpp"][1] = 1.0e-17
    result = defaultdict(list)
    native_trace.gates(result, {"key": "probe", "year": 1962}, data)
    read, charge = result["turns"]
    assert read["humrel_diff"] and not read["gpp_diff"]
    assert not charge["humrel_diff"] and charge["gpp_diff"]
    assert charge["day"] == 2 and charge["step"] == 2


def test_trace_rejects_missing_or_duplicated_actual_keys():
    from research.compact_physics.physical import native_trace

    p = {"VCMAX25": 50.0}
    m = {"effective": p, "executed": p, "flags": {"CHECK_CWRR": False}}
    deck = b"VCMAX25__00014=50\nCHECK_CWRR=FALSE\nDT_SECHIBA=1800\nNVM=14\nATM_CO2=320\nTIDES=FALSE\nCHECK_CWRR2=FALSE\nREAD_TIDE=TRUE\nREAD_SALINITY=TRUE\n"
    assert native_trace.settings(deck, m, 320.0)["TIDES"] is False
    for corrupt in (
        deck + b"CHECK_CWRR=FALSE\n",
        deck.replace(b"VCMAX25", b"VCMAX"),
        deck.replace(b"TIDES=FALSE", b"TIDES=TRUE"),
    ):
        with pytest.raises(ValueError):
            native_trace.settings(corrupt, m, 320.0)
    with pytest.raises(ValueError, match="root input"):
        native_trace.read_181([b" RS_ROOT_IN 1 4 1 11 T"], 1983)


def test_metric_limits_distinguish_outliers_from_trajectory():
    import numpy as np

    from research.compact_physics.physical import metrics

    ref = np.ones(50)
    v = ref.copy()
    v[4] += 0.0011
    inside = metrics.series(v, ref)
    assert inside["annual_ok"] == 49 and inside["series_ok"] and inside["corr"] is None
    wide = metrics.series(ref + 0.001005, ref)
    assert wide["annual_ok"] == 50 and not wide["series_ok"] and wide["diagnostic_ok"] == 0
    dist = metrics.stats([-1, 1])
    assert dist["mean"] == 0 and dist["peak_abs"] == dist["mae"] == 1
    with pytest.raises(ValueError, match="50 original"):
        metrics.series(v, ref[:1])
    with pytest.raises(ValueError, match="nonfinite"):
        metrics.stats([np.nan])


def test_denominator_includes_incomplete_and_water_is_separate():
    from research.compact_physics.physical import metrics

    row = dict(
        complete="True",
        C108="False",
        read="True",
        paper="True",
        annual="200",
        series="4",
        warnings="1",
        strict_water="False",
        teacher="False",
        pair="False",
        reference_columns="6",
    )
    second = dict(row, C108="True", strict_water="True", warnings="0", series="3", paper="False", pair="")
    incomplete = dict(complete="False", C108="True", read="False")
    a = metrics.cohort("whole", "all", [row, second, incomplete])
    assert (a["n"], a["complete"], a["all200"], a["all4"]) == (3, 2, 2, 1)
    assert (a["strict_water"], a["paper"], a["both"], a["C108"]) == (1, 1, 0, 2)
    assert (a["only_compact"], a["only_C108"], a["matched"], a["detailed"], a["teacher"]) == (1, 1, 0, 0, 0)
    with pytest.raises(ValueError, match="vote"):
        metrics.cohort("whole", "all", [dict(row, paper="")])


def test_numeric_match_with_incompatible_first_weather_and_partial_are_not_pairs():
    from research.compact_physics.physical import metrics

    base = dict(site="probe", role="train", platform="Windows", source="existing")
    checks = dict(daily=True, annual=True, carbon=True, root_mask=True)
    end = dict(
        base,
        columns=10,
        matched=False,
        release=False,
        engine="tree",
        deck_filter=False,
        compatibility=["a"],
        reference="R",
        states=dict(values=47113, mask=0, state_events=[]),
        daily=dict(zero_mismatch=0),
        numeric=True,
        checks=checks,
        first_weather_differences={"2010": ["swdown"]},
        use_budget=dict(biomass=True, processes=True),
    )
    row = dict(
        base,
        columns="10",
        matched="False",
        numeric="True",
        weather_years="1",
        digest="R",
        zero_mismatch="0",
        **{k: str(v) for k, v in checks.items()},
    )
    p = metrics.pair_row(row, end)
    assert not p["first_weather"] and p["numeric"] and not p["matched"]
    s = metrics.pair_row(dict(row, columns="6"), dict(end, columns=6, partial=dict(all_six=True)))
    assert s["partial"] and not s["matched"]
    total = next(metrics.pair_summary([p, s]))
    assert total["matched"] == 0 and total["n"] == total["numeric"] == 1
    with pytest.raises(ValueError, match="pair rule"):
        metrics.pair_row(dict(row, matched="True"), dict(end, matched=True))
    with pytest.raises(ValueError, match="aggregate check"):
        metrics.pair_row(row, dict(end, site="different"))


def test_metric_readback_rejects_stale_and_cross_group_rows(tmp_path):
    from research.compact_physics.physical import metrics

    path = tmp_path / "sites.tsv"
    rows = [dict(role="train", site="a", pair="")]
    token = metrics.write_table(path, rows)
    stamp = dict(sites=dict(sha=token, rows=1))
    assert metrics.read(tmp_path, stamp, "train") == ({"sites": rows}, {})
    with pytest.raises(ValueError, match="role"):
        metrics.read(tmp_path, stamp, "dev")
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed table"):
        metrics.read(tmp_path, stamp, "train")


def test_standalone_required_branches_and_geometry_are_explicit():
    from research.compact_physics.physical import independent as model

    wanted = dict(
        STOMATE_OK_STOMATE="TRUE",
        READ_TIDE="y",
        READ_SALINITY="TRUE",
        CANOPY_MULTILAYER="FALSE",
        newaltcalc="FALSE",
        SPINUP_ANALYTIC="FALSE",
        CH4_CALCUL="FALSE",
        NVM="14",
        ITIMETIDE="584",
        NLAI="20",
        DT_SECHIBA="1800",
        DT_STOMATE="86400",
    )
    proof = model.validate_path(wanted)
    assert proof["READ_TIDE"] and not proof["newaltcalc"] and proof["NLEAFAGES"] == 4
    assert model.validate_path(dict(wanted, NLEAFAGES="4")) == proof
    for k, v in proof.items():
        bad = str(not v) if type(v) is bool else str(v + 0.25)
        with pytest.raises(ValueError, match=k):
            model.validate_path(dict(wanted, **{k: bad}))
        if k != "NLEAFAGES":
            with pytest.raises(ValueError, match=k):
                model.validate_path({n: q for n, q in wanted.items() if n != k})


def test_standalone_guards_and_campaign_share_one_simulator():
    from inspect import signature

    from research.compact_physics.physical import core, independent

    assert independent.simulate is core.simulate
    assert tuple(signature(independent.prepare).parameters) == ("context", "forcing")
    assert signature(independent.simulate).parameters["mode"].default == "strict"


def test_december_net_growth_uses_next_year_and_excludes_reserve():
    import numpy as np

    from research.compact_physics.physical import retained

    # A 1 gC/m2 increase in fine root and an equal amount in reserves.
    days = np.zeros((50 * 365, 10))
    pools = np.zeros((50, 12))
    pools[35:, [5, 7]] = 1.0
    jan = 35 * 365
    days[jan:, [3, 6]] = [0.02, 2.0]
    days[jan, 0:2] = 2.0
    days[jan - 1, 0:2] = 42.0  # Outside the measured interval.
    row = retained.gains(days, pools, 1995, 2010)
    assert row["AGB"] == 0 and row["BGB"] == 0.02 and row["ROOT"] == 1 and row["CARBRES"] == 1
    assert row["live"] == row["NPP"] == 2 and row["ledger_residual"] == 0
    with pytest.raises(ValueError, match="ordered"):
        retained.gains(days, pools, 1960, 2010)
    days[jan, 0] = 3.0
    with pytest.raises(ValueError, match="carbon"):
        retained.gains(days, pools, 1995, 2010)


def test_physical_inventory_is_a_snapshot_not_a_process_rate():
    import numpy as np

    from research.compact_physics.physical import retained

    states = [{k: np.zeros(1) for k in retained.SLOTS} for _ in range(3)]
    states[1]["DOC"][0] = 2
    records = {r["field"]: r for r in retained.inventory(states, [1962, 1963, 1964])}
    assert records["DOC"]["nonzero_decembers"] == 1
    assert records["DOC"]["changed_decembers"] == 2 and records["DOC"]["compact"] == "not_in_carry"
    assert records["resp_hetero"]["nonzero_decembers"] == 0
    assert records["turnover_daily"]["compact"] == "daily_sum_only"


@pytest.mark.parametrize(
    "old,current,label",
    (
        (None, None, "incomplete"),
        (True, None, "incomplete"),
        (False, None, "incomplete"),
        (None, True, "recovered_pass"),
        (None, False, "recovered_fail"),
        (True, True, "remained"),
        (True, False, "regressed"),
        (False, False, "both_failed"),
        (False, True, "improved"),
    ),
)
def test_changed_scope_never_credits_old_value(old, current, label):
    from research.compact_physics.physical.decisions import change

    assert change(old, current) == label


def test_annual_summary_retains_non_completion_water_and_c108_denominators():
    from research.compact_physics.physical import decisions as d

    rows = [
        dict(
            role="train",
            prior="leaf_floor",
            old_platform="",
            old=old,
            latest=new,
            water=water,
            C108=c108,
            delta=d.change(old, new),
            latitude=lat,
            rain_mm_year=rain,
        )
        for old, new, water, c108, lat, rain in (
            (True, None, None, True, 0, 0),
            (None, True, False, False, -10, 500),
            (False, False, True, True, 20, 1000),
            (True, True, True, True, 4, 2000),
        )
    ]
    out = list(d.strata(rows))
    item = out[0]
    assert item["complete"] == 3 and item["incomplete"] == 1 and item["new_pass"] == 2
    assert item["water"] == 2 and item["paper_and_water"] == 1
    assert item["only_c108"] == item["only_compact"] == item["recovered_pass"] == 1
    assert [r["n"] for r in out if r["factor"] == "rain_mm_year"] == [1, 1, 1, 1]
    assert [r["n"] for r in out if r["factor"] == "abs_latitude"] == [2, 1, 1]


def test_stopping_early_never_acquires_reference_or_paper_result():
    from research.compact_physics.physical import decisions as d

    cols = dict(site="one", role="test", usda="2", latitude="-21", longitude="101")
    old = dict(cols, integrated="False", first_reason="soil_balance", compact_host="Linux", rain_mm_yr="660")
    row = dict(
        cols,
        complete="False",
        prior="soil_balance",
        teacher="False",
        release="False",
        gradient="False",
        assimilation="False",
        C108="True",
        status="physical_exit",
        through="1963",
        annual="",
        series="",
        reference_available="False",
        read="True",
        exit_reason="unrecognized_water",
    )
    item = d.comparison(row, old, {}, None, None, None)
    report = d.brief(row, item, None)
    assert report["退出原因"] == "unrecognized_water"
    assert report["本次论文"] == report["严格水账"] == ""
    assert report["本期完整JAX配对"] == "仅独立物理"
    for key in ("reference_available", "release", "teacher", "gradient", "assimilation"):
        with pytest.raises(ValueError):
            d.comparison(dict(row, **{key: "True"}), old, {}, None, None, None)
    with pytest.raises(ValueError):
        d.comparison(row, old, {}, {"kind": "C108"}, None, None)


def test_prior_control_checks_inputs_and_all_dynamic_signatures():
    from copy import deepcopy

    from research.compact_physics.physical import regression

    payload = dict(weather=list(range(1961, 2011)), tide="tide")
    files = {k: dict(fields=n, arrays=k) for k, n in regression.SIZES.items()}
    previous = dict(input=dict(payload, old_k=50, previous="stop", group="water"), files=files)
    current = dict(input=dict(payload, days_digest="supplemental"), files=deepcopy(files))
    assert regression.compare(current, previous)["equal"]
    for k in regression.SIZES:
        case = deepcopy(current)
        case["files"][k]["arrays"] += "changed"
        verdict = regression.compare(case, previous)
        assert not verdict[k] and not verdict["equal"] and verdict["inputs"]
    current["input"]["tide"] = "other"
    check = regression.compare(current, previous)
    assert not check["equal"] and check["changed_inputs"] == "tide"
    del current["input"]["tide"]
    with pytest.raises(ValueError, match="schema"):
        regression.compare(current, previous)


def test_positive_gpp_switch_is_distinct_from_exact_zero_and_flux_error():
    import numpy as np

    from research.compact_physics.physical import daily_check

    original = np.zeros((4, 4))
    changed = original.copy()
    original[:, 0] = [-2e-9, 1e-9, -1e-9, 2e-9]
    changed[:, 0] = [0, -1e-9, -2e-9, 0]
    changed[:, 1] = [0, 2, 1, -2]
    row = daily_check.partition(changed, original)
    assert row["zero_switch"] == 2 and row["first_zero"] == 1
    assert row["positive_switch"] == row["other_positive_only"] == 2 and row["first_positive"] == 2
    assert row["npp_signed_different"] == 0 and row["npp_abs_different"] == 4 and row["npp_signed_same"] == 1
    assert row["npp_abs"] == 5 and row["npp_signed"] == 1 and row["first_flux"] == 2
    row = daily_check.partition(original, original)
    assert row["first_positive"] is row["first_flux"] is row["first_zero"] is None
    assert row["positive_switch"] == row["zero_switch"] == row["npp_abs"] == 0
    with pytest.raises(ValueError, match="shape"):
        daily_check.partition(original, original[:2])


def test_flux_paired_interval_begins_after_december_and_rejects_partial_records():
    import numpy as np

    from research.compact_physics.physical import daily_check as d

    full = np.zeros((18250, 10))
    current = full.copy()
    current[35 * 365 - 1, :2] = [1, 0.5]
    current[35 * 365, 0] = 0.02
    pair = dict(
        site="local",
        role="train",
        platform="Linux",
        columns="10",
        weather_years="0",
        matched="False",
        compact_paper="True",
        native_paper="False",
        zero_mismatch="2",
        over_days="2",
    )
    both, last = list(d.timed("local", "train", current, full, pair))
    assert both["days"] == 18250 and both["positive_switch"] == 2
    assert last["days"] == 5475 and last["positive_switch"] == 1 and last["first_zero"] == 1
    assert both["npp_signed"] == 0.5 and last["npp_signed"] == 0.0
    for key, value in (("role", "test"), ("columns", "6"), ("zero_mismatch", "0")):
        with pytest.raises(ValueError):
            list(d.timed("local", "train", current, full, dict(pair, **{key: value})))


def test_coverage_distinguishes_selected_stations_and_same_site_error():
    import numpy as np

    from research.compact_physics.physical import effects

    # 15 vs 13 on the same sites. The independent paper population mean is 10.
    x = np.array([[13.0, 11.0], [17.0, 15.0]])
    v = effects.stock_error("test", "end_AGB", x, np.array([4.0, 11.0, 15.0]))
    assert v["n"] == 2 and v["difference_all"] == 5 and v["mean"] == 2 and v["composition"] == 3
    assert v["over1"] == 2 and v["over5"] == 0 and not v["opposite"]
    x = np.array([[-0.01, 0.1], [0.0, -0.1]])
    row = effects.stock_error("test", "g1_BGB", x, x[:, 1])
    assert row["opposite"] == 1 and row["different_sign"] == 2


def test_1995_state_read_does_not_count_other_endpoint_or_root_mask():
    from research.compact_physics.physical import effects

    errors = [
        dict(year=y, when=tag, fields={"x": dict(beyond=n)})
        for y, tag, n in [(1995, "jan", 2), (1995, "dec", 3), (1996, "jan", 4), (1996, "dec", 5)]
    ]
    p = dict(
        site="x",
        role="train",
        platform="Linux",
        first_weather_differences={},
        daily=dict(zero_mismatch=0),
        checks=dict(daily=True, annual=False),
        matched=False,
        states=dict(values=47113, over=14, failed=errors, mask=1),
    )
    bound = effects.boundary(p)
    assert bound["dec1995"] == 3 and bound["jan1996"] == 4 and bound["overlap"]
    assert bound["all_time_over"] == 14 and bound["root_mask_changes"] == 1
    p["states"]["failed"] = errors[:1]
    with pytest.raises(ValueError, match="counts"):
        effects.boundary(p)


def test_physical_followup_counts_exact_layer_differences_separately_from_fluxes():
    import numpy as np

    from research.compact_physics.physical import followup

    n = 5
    a = np.zeros((n, 10))
    b = a.copy()
    a[1, 0] = 1e-12
    b[2, 0] = -1e-12
    a[3, 4] = 0.1
    a[4, 2] = 1e-8
    h = dict(active_roots=np.ones(n), growth_water=np.zeros(n), uncut=np.ones(n, bool))
    d = {
        "ledger.active_roots": np.array([0, 1, 1, 1, 1]),
        "carbon.growth_water": np.array([0, 1e-10, 1e-8, 0.1, 0]),
        "carbon.maintenance_uncut": np.ones(n, bool),
    }
    _, masks = followup.split_days(a, b, h, d)
    assert np.flatnonzero(masks["root_count"]).tolist() == [0]
    assert np.flatnonzero(masks["numeric"]).tolist() == [3]
    assert np.flatnonzero(masks["positive"]).tolist() == [1]
    assert np.flatnonzero(masks["zero"]).tolist() == [1, 2]
    assert np.flatnonzero(masks["growth"]).tolist() == [3]
    assert not masks["stock"].any() and not masks["coefficient_flag"].any()
    with pytest.raises(ValueError, match="daily fields"):
        followup.split_days(a, b, dict(h, uncut=np.ones((n, 1))), d)


def test_physical_followup_rejects_missing_fields_and_preserves_signed_zero():
    import numpy as np

    from research.compact_physics.physical import followup

    a = {"x": np.zeros((2, 11))}
    b = {"x": a["x"].copy(), "extra": np.zeros(1)}
    assert not list(followup.differences(a, b))
    b["x"][0, -1] = -0.0
    [r] = followup.differences(a, b)
    assert r["count"] == 1 and r["index"] == "0,10" and r["peak"] == 0
    assert np.signbit(r["new"]) and not np.signbit(r["old"])
    with pytest.raises(ValueError, match="missing projected"):
        list(followup.differences(b, a))
    with pytest.raises(ValueError, match="x"):
        list(followup.differences(a, {"x": np.zeros(22)}))


def test_physical_followup_requires_original_weather_every_year_and_authorized_role():
    from research.compact_physics.physical import followup as f

    paper = dict(deck="a", parameter_readback=[1.0] * 4, arjv=2.0)
    both = dict.fromkeys(f.COMMON, "same")
    earlier = dict(
        **both,
        candidate=f.LEGACY,
        status="completed",
        paper=paper,
        training=False,
        release=False,
        isolation="dev",
        years=[],
    )
    inputs = dict(**both, deck="a", parameters=[1.0] * 4, arjv=2.0, weather=[])
    now = dict(key="same", role="dev", input=inputs, status="complete", validated_days=18250)
    for year in range(1961, 2011):
        day = dict(year=year, first_forcing=str(year), co2=301)
        inputs["weather"].append(dict(**day, original_sha="r", raw="w", half="h"))
        earlier["years"].append(dict(**day, forcing_sha256="r", raw_hash="w", half_hash="h"))
    f.inputs(earlier, now, "same", "dev")
    with pytest.raises(ValueError, match="physical scope"):
        f.inputs(dict(earlier, isolation="test"), dict(now, role="test"), "same", "test")
    inputs["weather"][35]["half"] = "different"
    with pytest.raises(ValueError, match="weather 1996"):
        f.inputs(earlier, now, "same", "dev")


def test_physical_followup_keeps_first_switch_and_net_gain_after_year_boundary():
    import numpy as np

    from research.compact_physics.physical import followup as f

    n = 18250
    z = np.zeros(n)
    k = 48 * np.arange(1, n + 1)
    cut = 35 * 365
    active = np.ones(n, dtype=bool)
    d = {
        "clock": k,
        "obs": np.zeros((n, 6)),
        "ledger.active_roots": z,
        "carbon.growth_water": z,
        "carbon.maintenance_uncut": active,
        "carbon.live_carbon": z,
        "carbon.death": z,
        "carbon.turnover": z,
    }
    x = f.bridge_cold_run.ledger(d, 10.0)
    h = dict(
        days=x,
        bits=np.zeros((n, 48), dtype=np.uint32),
        clock=k,
        active_roots=z,
        growth_water=z,
        uncut=active,
        supply_first=z,
        supply_end=z,
    )
    x[cut - 1, 2] = 2
    x[cut, 0] = 1e-12
    x[-1, 2] = 3
    counts, detail, annual = f.inspect_days(h, d, 10.0, {})
    assert counts["AGB_delta15"] == 1 and counts["positive_date"] == "1996-001"
    assert counts["first_numeric_fields"] == "AGB" and counts["numeric_days"] == 2
    assert annual[34]["AGB_end_delta"] == 2 and annual[35]["positive_days"] == 1
    assert {r["k"] for r in detail if r["offset"] == 0} == {613200, 613248}


def test_offline_gates_keep_scalar_and_series_distinct_and_fail_closed(tmp_path):
    from research.compact_physics.physical import recheck

    # Absolute tolerance can pass while relative error on a near-zero series fails.
    assert recheck.audit([1e-5] * 50, [0.0] * 50) == (50, 0)
    # A spike can fail one value while the 50-year series still passes both tests.
    assert recheck.audit([1.002] + [1.0] * 49, [1.0] * 50) == (49, 1)
    with pytest.raises(AssertionError):
        recheck.audit([float("nan")] * 50, [1.0] * 50)
    path = tmp_path / "wrong-index"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError):
        recheck.checked(path, recheck.CHECK)

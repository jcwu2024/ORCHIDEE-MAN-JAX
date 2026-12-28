"""Read-only archive and gate fixtures. No JIT or registered station inputs."""

import io
import tarfile
from copy import deepcopy

import numpy as np
import pytest

from research.compact_physics.supply import annual_archive as aa
from research.compact_physics.supply import annual_report as review


def tar(items):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as f:
        for name, content in items:
            info = tarfile.TarInfo(name)
            if content is None:
                info.type = tarfile.SYMTYPE
                info.linkname = "other"
                f.addfile(info)
            else:
                info.size = len(content)
                f.addfile(info, io.BytesIO(content))
    buf.seek(0)
    return tarfile.open(fileobj=buf, mode="r:")


@pytest.mark.parametrize(
    "entries",
    [
        [("sites/station", b"a"), ("sites/station", b"x")],
        [("sites/link", None)],
        [("../files", b"v")],
        [("/tmp/no", b"")],
    ],
)
def test_no_duplicate_or_external_archive_members(entries):
    with tar(entries) as f, pytest.raises(ValueError, match="unsafe or duplicate"):
        aa.members(f)


def test_archive_result_integrity_includes_undeclared_files_and_hashes():
    p = "sites/a/attempt-1/result/"
    with tar([(p + "x", b"ok"), (p + "nested/y", b"test")]) as f:
        files = aa.members(f)
        m = {"x": [2, aa.sha(b"ok")], "nested/y": [4, aa.sha(b"test")]}
        aa.check_manifest(f, files, p, m)
        with pytest.raises(ValueError, match="missing or extra"):
            aa.check_manifest(f, files, p, {"x": m["x"]})
        with pytest.raises(ValueError, match="damaged"):
            aa.check_manifest(f, files, p, dict(m, x=[2, aa.sha(b"no")]))


def test_worker_report_must_belong_to_one_submission():
    key = aa.paired.SITES[0]
    item = f"sealed {key} {'a' * 64} research_pair_passed release=False\n".encode()
    for count in (1, 2):
        files = [("submit-01.txt", b"Submitted batch job 10\n"), ("paired-10.out", item * count)]
        with tar(files) as f:
            with pytest.raises(ValueError, match="different submission"):
                aa.sealed_log(f, "30")
            if count == 1:
                assert aa.sealed_log(f, "10") == {key: ("a" * 64, "research_pair_passed")}
            else:
                with pytest.raises(ValueError, match="duplicate"):
                    aa.sealed_log(f, "10")


def test_arrival_time_distinct_from_annual_end_and_phase():
    ok = dict(beyond=0, failed={}, max_scaled=0.0, worst="ok")
    issue = dict(beyond=1, failed={"x": {"beyond": 1}}, max_scaled=1.2, worst="x")
    pair = dict(origin=dict(step1=ok, day1=ok), annual={y: dict(january=ok, state=ok) for y in aa.YEARS})
    pair["annual"]["1995"]["state"] = issue
    assert review.boundaries(pair)["phase_beyond"] is None
    pair["phase_states"] = {"jan-1996": issue}
    check = review.boundaries(pair)
    assert check["beyond"] == 2 and check["phase_beyond"] == 1
    assert check["join"]["1996"]["january"]["beyond"] == 0
    assert sorted(check["failures"]) == ["1995/state", "phase/jan-1996"]


def observations():
    rows = {}
    for i, y in enumerate(aa.YEARS):
        rows[y] = dict(
            n=17520,
            values=11 * 17520,
            nonzero=700,
            disabled_with_flow=0,
            exact_count=10001,
            area_range=[1.0, 1.0],
            transpir_mm=1.0,
            readback=dict(first=i * 17520 + 1, last=(i + 1) * 17520, transpot_mm=-0.5),
            layer_residual=0.0,
            grid_residual=0.0,
            energy_factors=dict(
                actual_mm=1.0, potential_mm=-0.5, max_product_error=0.0, negative=2, distinct_at_zero=1
            ),
            layers_mm=[1.0] + [0.0] * 10,
            errors=dict(column=1e-11),
            root_proxy=dict(above_1e_minus_8=10),
            wrong_time=dict(above_1e_minus_8=20),
            gate_disagrees=0,
            max_supply_gap=0.0,
            compressed=123,
        )
    return dict(observed=rows)


def test_signs_clock_grid_and_area_are_not_replaced_by_annual_sums():
    supply = observations()
    stats = review.water(supply)
    assert stats["negative_potential"] == 100 and stats["potential_mm"] == -25 and sum(stats["layers_mm"]) == 50
    assert stats["exact_layer_values"] == 500050 and stats["nonzero_steps"] == 35000
    assert stats["root_proxy_exceedances"] == 500 and stats["wrong_time_exceedances"] == 1000
    for change in (dict(area_range=[0.0, 1.0]), dict(grid_residual=1e-12), dict(errors=dict(column=1e-8))):
        other = deepcopy(supply)
        other["observed"]["1996"].update(change)
        with pytest.raises(ValueError, match="uptake"):
            review.water(other)
    supply["observed"]["1996"]["readback"]["first"] -= 1
    with pytest.raises(ValueError, match="uptake"):
        review.water(supply)


def test_native_late_growth_uses_december_1995_and_cannot_hide_a_zero_mismatch():
    ref = np.zeros((18250, 10))
    trial = ref.copy()
    trial[35 * 365 - 1, 2] = 5e-9
    trial[35 * 365, 0] = 1e-12
    trial[-1, 2] = -1e-9
    daily = aa.audit.ten(ref, trial)
    assert daily["over_days"] == 0 and daily["zero_mismatch"] == 1 and not daily["passed"]
    st = review.phase_pair.growth(ref, trial)
    assert st["windows"]["late"]["net_change_bias"][0] == -1e-9 - 5e-9
    assert st["windows"]["full"]["net_change_bias"][0] == -1e-9


def test_separate_blocks_recover_1995_96_and_detect_a_one_step_shift():
    from types import SimpleNamespace as Obj

    def encode(**fields):
        buf = io.BytesIO()
        np.savez_compressed(buf, **fields)
        return buf.getvalue()

    states = {}
    raw = {}
    for year in (1994, 1995, 1996):
        weights = np.arange(11, dtype=float) + (year - 1994)
        soil = Obj(roots=weights, us=weights / 1000, mc=weights / 100)
        fast = Obj(soil=Obj(soil=soil), qsurf=year / 100.0, humrel=year / 1000.0)
        col = Obj(fast=fast, plant=Obj(carbon=weights))
        states[year] = Obj(clock=(year - 1960) * 17520, column=col)
    for year, block, offset in ((1995, 1995, 1460), (1996, 2000, 0)):
        end = states[year].column
        start = states[year - 1].column
        soil = end.fast.soil.soil
        z = dict(clock=np.zeros(1825, dtype=int), transpir=np.ones((1825, 48)))
        z["clock"][offset : offset + 365] = states[year - 1].clock + 48 * np.arange(1, 366)
        for key in ("humrel", "qsurf"):
            z[key] = np.full((1825, 48), getattr(start.fast, key))
            z["next_" + key] = np.full(1825, getattr(end.fast, key))
        for key, val in (("roots", soil.roots), ("moisture", soil.mc), ("us", soil.us), ("carbon", end.plant.carbon)):
            z[key] = np.tile(val, (1825, 1))
        raw[f"labels/labels-{block}.npz"] = encode(**z)
        sink = np.zeros((365, 48, 11))
        sink[..., 1] = 1.0
        raw[f"supply/flux-{year}.npz"] = encode(rootsink=sink, area=np.ones((365, 48)), transpot=np.ones((365, 48)))
    cross = dict(
        december=states[1995].column.fast.soil.soil.roots,
        previous_us=states[1995].column.fast.soil.soil.us,
        january=states[1996].column.fast.soil.soil.roots,
    )
    check = aa.restore_boundary(raw.__getitem__, cross, states)
    assert check["1995"]["last"] == 613200 and check["1996"]["first"] == 613201
    assert check["1996"]["max_grid"] == 0.0
    z["clock"][0] -= 1
    raw["labels/labels-2000.npz"] = encode(**z)
    with pytest.raises(AssertionError):
        aa.restore_boundary(raw.__getitem__, cross, states)


def test_export_keeps_all_three_baselines_and_emits_50_distinct_rows():
    x = np.arange(100, dtype=float).reshape(50, 2)
    a = {"annual": {y: {"over_days": 1} for y in aa.YEARS}, "year_end": (x + 2).tolist()}
    b = deepcopy(a)
    b["year_end"][34][0] = 0.0
    rows = list(review.growth_rows({"sites": {"trial": dict(native_year_end=x.tolist(), old=a, new=b)}}))
    assert len(rows) == 50 and rows[0]["new_agb_increment"] == 2
    assert rows[34]["clock"] == 613200 and rows[35]["year"] == "1996"
    assert rows[35]["old_agb_increment"] == rows[35]["native_agb_increment"] == 2
    assert rows[35]["new_agb_increment"] == rows[35]["new_agb"] == 72
    assert rows[-1]["clock"] == 876000 and rows[-1]["new_over_days"] == 1


def test_small_archive_prefix_excludes_later_years_without_ignoring_signed_zero():
    old = {"x": np.zeros(730)}
    long = {"x": np.zeros(1825)}
    long["x"][730] = 2
    long["x"][0] = -0.0
    result = aa.prefix_delta(old, long, "labels/labels-1962.npz")
    assert result["bits_different"] == 1 and result["different"] == 0
    assert result["values"] == 730
    with pytest.raises(ValueError, match="prefix length"):
        aa.prefix_delta({"x": np.zeros(729)}, long, "plain/daily.npz")
    with pytest.raises(ValueError, match="schema"):
        aa.prefix_delta(old, long, "supply/flux-1962.npz")


def test_second_checkout_may_only_reuse_the_exact_seven_seals():
    def lines(key, sites):
        return "".join(f"{key} {s} {'1' * 64} research_pair_passed release=False\n" for s in sites).encode()

    orig = aa.paired.SITES[:-1]
    previous = [
        ("submit-01.txt", f"Submitted batch job {aa.JOB}\n".encode()),
        (f"paired-{aa.JOB}.out", lines("sealed", orig)),
    ]
    complete = {f"sites/{s}/test": None for s in aa.paired.SITES}
    latest = {f"sites/{aa.INTERRUPTED}/test": None}
    normal = lines("reused", orig) + lines("sealed", [aa.INTERRUPTED])
    for wrong in [
        normal.replace(b"1" * 64, b"0" * 64, 1),
        normal.replace(b"reused", b"sealed", 1),
        lines("reused", orig),
    ]:
        retry = [
            ("submit-02.txt", f"Submitted batch job {aa.RECOVERY}\n".encode()),
            (f"paired-{aa.RECOVERY}.out", wrong),
        ]
        with tar(previous) as old, tar(retry) as new, pytest.raises(ValueError, match="unexpected reuse"):
            aa.recovery_records(old, complete, new, latest)


def test_interrupted_tree_cannot_be_relabelled_or_spliced(monkeypatch):
    prefix = f"sites/{aa.INTERRUPTED}/"
    original = prefix + "attempt-a/"
    fresh = prefix + "attempt-b/"
    proof = dict(attempt=fresh.rstrip("/"), job=aa.RECOVERY, timing={"files": 370})
    monkeypatch.setattr(aa, "START", aa.sha(b"origin"))
    data = [(original + "start.json", b"origin"), (original + "result/1", b"a")]
    retry = [(fresh + "start.json", b"origin")] + [(fresh + f"result/{j}", b"a") for j in range(370)]
    with tar(data) as old, tar(retry) as new:
        files, second = aa.members(old), aa.members(new)
        stats = aa.reattempt(old, files, new, second, proof)
        assert not stats["initial_sealed"] and stats["equal_files"] == 1 and len(stats["different"]) == 369
        with pytest.raises(ValueError, match="interrupted"):
            aa.reattempt(old, {**files, original + "complete.json": None}, new, second, proof)
        with pytest.raises(ValueError, match="interrupted"):
            aa.reattempt(old, files, new, second, dict(proof, attempt=original.rstrip("/")))


def test_failed_day_examples_do_not_roll_backwards_or_shift_the_noleap_calendar():
    series = np.arange(730).reshape(730, 1)
    rows = review.daily_examples(
        series, series + 1, series + 2, [dict(passed=False, first_failed_day=1, extreme_day=366)]
    )
    assert [v["clock"] for v in rows] == [48, 96, 17520, 17568, 17616]
    assert (rows[3]["year"], rows[3]["doy"]) == (1962, 1)
    assert rows[3]["native"] == [365] and rows[3]["old"] == [366] and rows[3]["new"] == [367]
    assert not review.daily_examples(series, series, series, [dict(passed=True)])

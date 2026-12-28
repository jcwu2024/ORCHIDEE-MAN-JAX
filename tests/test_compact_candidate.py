"""The readiness report is a research artifact, not the enrollment policy."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.compact_physics.readiness import decision, panel, residual, windows


def row(cause="included", exit_reason="", ran=""):
    return dict(site="A", d9=cause, new_exit=exit_reason, compact_2010=ran, input_pin="i")


def daily():
    return dict(
        site="A", days="18250", fields="10", continuous_labels="False", daily_bytes_sha="r" * 64, reference="ref"
    )


def example():
    return dict(
        site="A",
        engine="compact",
        pair="passed",
        inputs="i",
        reference="ref",
        signs="0",
        daily_failures="0",
        zero_mismatches="0",
        annual_failures="0",
        phase_beyond="0",
        control_bits="0",
        d7_stocks="True",
        d7_processes="True",
        batch="b" * 64,
        targets="15",
    )


@pytest.mark.parametrize("cause", ["warm_profile", "negative_gpp", "included"])
def test_old_decisions_or_unpaired_completion_never_authorize(cause):
    assert decision.classify(row(cause), {}, {})[:2] == ("pending", "untested")
    assert decision.classify(row(cause, ran="1"), {}, {})[:2] == ("pending", "forward_only")
    assert decision.classify(row(cause), {}, daily())[:2] == ("full_daily", "untested")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("snow_input", "forcing"),
        ("leaf_floor", ""),
        ("soil_balance", ""),
        ("prior", ""),
        ("warm_profile", "soil_at_or_below_zero"),
        ("warm_profile", "leaf_floor"),
    ],
)
def test_unresolved_boundaries_need_independent_reference(old, new):
    assert decision.classify(row(old, new), {}, {})[0] == "isolate"
    assert decision.classify(row(old, new), {}, daily())[0] == "full_daily"


def test_original_gate_is_not_even_sufficient_without_reader():
    assert decision.classify(row("prior"), example(), daily())[0] == "compact_labels"
    for k, v in dict(
        batch="",
        targets="14",
        control_bits="1",
        annual_failures="1",
        zero_mismatches="1",
        signs="1",
        phase_beyond="1",
        pair="failed",
        d7_stocks="False",
        d7_processes="False",
    ).items():
        with pytest.raises(ValueError, match="gates"):
            decision.classify(row(), {**example(), k: v}, daily())
    with pytest.raises(ValueError, match="unbound"):
        decision.classify(row(), example(), {})
    with pytest.raises(ValueError, match="unbound"):
        decision.classify(row(), example(), dict(daily(), site="B"))


def test_fallback_cannot_mint_labels_or_use_a_prefix():
    f = dict(example(), engine="full_jax", pair="failed", fallback_guard="True")
    assert decision.classify(row(), f, daily())[0] == "full_daily"
    with pytest.raises(ValueError, match="guard|leaked"):
        decision.classify(row(), dict(f, fallback_guard="False"), daily())
    with pytest.raises(ValueError, match="longitudinal"):
        decision.classify(row(), f, dict(daily(), days="730"))
    with pytest.raises(ValueError, match="longitudinal"):
        decision.classify(row(), f, dict(daily(), continuous_labels="True"))


def test_duplicate_id_or_wrong_denominator_is_rejected():
    data = [
        dict(site=str(i), action="pending", compact="untested", daily_ref="", last_update=str(int(i < 363)))
        for i in range(451)
    ]
    assert decision.summaries(data)["0"]["actions"]["pending"] == 88
    with pytest.raises(ValueError, match="denominator"):
        decision.summaries(data[:-1] + [dict(data[-1], last_update="1")])
    with pytest.raises(ValueError, match="complete roster"):
        decision.summaries(data[:-1] + [data[0]])


def test_consumer_needs_signed_ledger_and_correct_issuer():
    common = dict(site="A", inputs="i", identity="q")
    read = dict(
        common,
        reader=panel.consumer.D9_CODE,
        actual=dict(fields=158, values=43475274, sha="code"),
        d9_published=False,
        old=dict(index="key", batch="past"),
    )
    signed = dict(passed=True, days=18250, counts=dict(invalid=0))
    old = dict(index="key", train_batch_hash="past")
    assert panel.validate_consumer(common, read, signed, old) == "code"
    with pytest.raises(ValueError, match="signed ledger"):
        panel.validate_consumer(common, read, dict(signed, passed=False), old)
    with pytest.raises(ValueError, match="historical identity"):
        panel.validate_consumer(common, read, signed, dict(old, index="changed"))


def test_no_path_escape_before_receipt(tmp_path):
    with pytest.raises(ValueError, match="invalid experiment link"):
        panel.link(tmp_path, ["trial-1/../../trial-1", "f" * 64], "trial-")


def test_residual_limit_is_strict_and_first_failed_day_stops_evidence():
    led = NS(**{k: np.zeros(4) for k in residual.LIMITS}, heat_min=np.full(4, 291.0))
    d = NS(ledger=led, clock=np.arange(1, 5) * 48)
    assert residual.first(d, None)["day"] is None
    led.soil[:] = [0, 1e-8, 4e-5, np.nan]
    check = residual.first(d, residual.ERROR)
    assert check["day"] == 2 and check["largest_soil"] == 1e-8 and check["through"] == 96
    with pytest.raises(ValueError, match="unexpected"):
        residual.first(d, None)


def test_exchange_inlet_is_not_the_exit():
    n = 1825
    v = np.linspace(0, 1, n * 48 + 1)
    exits = v[1:].reshape(n, 48)
    fields = {k: v[:-1].reshape(n, 48) for k in ("humrel", "qsurf")}
    fields.update(
        clock=48 * np.arange(1, n + 1),
        next_humrel=exits[:, -1],
        next_qsurf=exits[:, -1],
        growth=exits,
        roots=np.ones((n, 11)),
        moisture=np.ones((n, 11)),
        gpp=np.zeros((n, 48)),
        obs=np.zeros((n, 6)),
        stempdiag=np.ones((n, 48, 11)),
        shumdiag=np.ones((n, 48, 11)),
    )
    canopy = dict.fromkeys(("lai", "veget", "vcmax", "temp_growth"), 0.0)
    fields.update({k: np.zeros(n) for k in canopy})
    fields.update({str(k): None for k in range(54 - len(fields))})
    days = NS(end_clock=fields["clock"], new_year=np.arange(n) % 365 == 0)
    incoming = NS(fast=NS(qsurf=0.0, humrel=0.0), plant=NS(**canopy))
    sample = NS(
        target=NS(humrel=exits, qsurf=exits, growth=exits, shumdiag=fields["shumdiag"], stempdiag=fields["stempdiag"]),
        plant=days.new_year[:, None],
        roots=fields["roots"],
        moisture=fields["moisture"],
    )
    assert windows.clock_check(fields, sample, days, incoming)["last"] == 87600
    sample.target.qsurf = fields["qsurf"]
    with pytest.raises(AssertionError):
        windows.clock_check(fields, sample, days, incoming)


def test_only_absent_unscreened_history_can_use_the_verified_d9_plan():
    from research.compact_physics.readiness import registry

    row = dict(site="A", role="train", njsc="1", historical_role="B", block_roles="C", longitude="X", latitude="Y")
    plan = dict(
        site="A",
        candidate_split="train",
        njsc="1",
        arm="base",
        years="1961-2010",
        arjv_mode="fixed_at_base",
        **{k + "_mult": "1" for k in registry.AXES},
    )
    past = dict(row, reference_njsc="", static_status="not_screened")
    assert registry.nominal(row, past, plan) == ""
    assert registry.nominal(row, dict(past, reference_njsc="1"), plan) == "1"
    for wrong in (dict(past, reference_njsc="4"), dict(past, static_status="static_pass"), dict(past, site="B")):
        with pytest.raises(ValueError, match="conflict"):
            registry.nominal(row, wrong, plan)
    for wrong in (dict(plan, njsc="4"), dict(plan, vcmax25_mult="1.1"), dict(plan, arm="test")):
        with pytest.raises(ValueError, match="scope"):
            registry.nominal(row, past, wrong)


def test_view_denies_any_cross_engine_substitution(monkeypatch, tmp_path):
    from research.compact_physics.readiness import view

    rows = {s: dict(action=s, full_view="0", process_view=str(int(s == "compact_labels"))) for s in decision.ACTIONS}
    monkeypatch.setattr(view.source, "roster", lambda: rows)
    monkeypatch.setattr(view, "routes", lambda root, pin: ({}, rows))
    for site in rows:
        if site != "full_daily":
            with pytest.raises(ValueError, match="assigned daily"):
                view.reference_days(tmp_path, None, site)
        if site != "compact_labels":
            for end in (1995, 2010):
                with pytest.raises(ValueError, match="no qualified"):
                    view.sample(tmp_path, None, site, last=end)
    with pytest.raises(ValueError, match="scope"):
        view.sample(tmp_path, None, "unseen", last=2010)
    with pytest.raises(ValueError, match="horizon"):
        view.sample(tmp_path, None, "compact_labels", last=2000)


def test_diagnostic_soil_rejection_is_distinct_from_no_attempt():
    f = dict(example(), engine="full_jax", pair="screen_failed", fallback_guard="True")
    assert decision.classify(row(), f, daily())[:2] == ("full_daily", "screen_failed")
    assert decision.classify(row(), dict(f, pair="not_run"), daily())[:2] == ("full_daily", "outside_panel")
    with pytest.raises(ValueError, match="invalid negative"):
        decision.classify(row(), dict(f, pair="passed"), daily())


def test_solver_audit_distinguishes_drainage_and_correction():
    from research.compact_physics.readiness import soil_terms

    # Algebraic fixture. No model calls. Dr falls to zero but a nonzero error remains.
    x = np.array([0.1, 0.25])
    a = dict(e=np.array([0.0, -1.0]), f=np.array([1.0, 3.0]), g=np.array([1.0, 0.0]), rhs=np.array([0.35, 0.65]), x=x)
    np.testing.assert_allclose(soil_terms.equation(**a), 0, atol=1e-15)
    with pytest.raises(ValueError, match="tridiagonal"):
        soil_terms.equation(**dict(a, e=np.ones(2)))
    q = 2**-25
    z = np.zeros_like(x)
    p = dict(
        free=1,
        mask=1,
        dt=1 / 48,
        ice=z,
        liquid=x - q,
        mc=x - q,
        a=48.0,
        b=-48 * (x[-1] + q),
        sink=z,
        top=-q,
        bin=8,
        mcr=0.045,
        used=x[-1],
        k=48 * q,
        k_eval=48 * q,
        k_floor=q,
        tri=x,
        initial_drain=q,
        check=2 * q,
        correction=-q,
        corrected=0,
        tmci=x.sum() - 2 * q,
        tmcf=x.sum(),
        after_liquid=x,
        after_routing=x,
        final=x,
        runoff0=0,
        runoff=0,
        drain=0,
        **a,
    )
    d = soil_terms.audit(p, np.ones(2), q)
    assert d["rejected"] and d["exhausted"] and d["implicit_drain"] == -q
    assert d["ledger_minus_implicit"] == d["equation_error"] == d["check_error"] == 0
    with pytest.raises(ValueError, match="warm mineral"):
        soil_terms.audit(dict(p, ice=np.ones_like(x)), np.ones(2), q)


def test_result_summary_requires_both_views_and_bound_signatures():
    from research.compact_physics.readiness import summary

    x = dict(diagnostic="pin", example_batch="batch", strict="passed", process_view="1")
    view = dict(conditional="single", joint="batch")
    check = dict(conditional=dict(values=1389261, fields=16), joint=dict(values=1742634, fields=158))
    r = dict(source="pin", all_50=view, first_35=view, first_two=dict(check=check))
    summary.confirm("A", x, r)
    with pytest.raises(ValueError, match="incomplete"):
        summary.confirm("A", x, dict(r, first_35=dict(joint="batch")))
    with pytest.raises(ValueError, match="incomplete"):
        summary.confirm("A", x, dict(r, all_50=dict(view, joint="different")))


def test_raw_check_keeps_named_daily_carbon_and_diagnostic_half_hours_separate():
    from research.compact_physics.readiness import raw

    obs = ("gpp", "npp", "agb", "bgb", "resp_maint", "resp_growth")
    data = {k: np.zeros((2, 48)) for k in raw.EXTRA}
    data["obs"] = np.arange(12).reshape(2, 6).astype(float) - 1
    data.update({"carbon." + k: data["obs"][:, i].copy() for i, k in enumerate(obs)})
    schema = dict(OBS=obs, validate_block=lambda z, n, x: x)
    assert raw.validate(schema, data, 2, {"humrel": 0.5}) == {"humrel": 0.5}
    with pytest.raises(AssertionError):
        raw.validate(schema, dict(data, obs=abs(data["obs"])), 2, {})
    with pytest.raises(ValueError, match="diagnostic"):
        raw.validate(schema, dict(data, transpir=np.zeros(2)), 2, {})

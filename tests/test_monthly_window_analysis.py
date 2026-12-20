import numpy as np
import pytest

from research.monthly_coarse_graining import window_analysis as wa


def test_complete_common_and_removed_station():
    q = wa.paired({"a": 1, "b": 8, "c": 2, "lost": 4}, {"a": 3, "b": 2, "c": 1, "new": 7})
    assert q["n"] == 3 and q["lost"] == ["lost"] and q["gained"] == ["new"]
    assert q["before"]["n"] == 3 and q["available"][0]["n"] == 4 and q["after"]["mean"] == 2
    assert q["improved"] == 2 and q["worse"] == 1
    assert q["delta"]["min_site"] == "b" and q["before"]["max_site"] == "b"
    assert q["unstable"] and q["leave_one_out"]["b"] == 0.5
    assert wa.paired({}, {"new": 1})["relative_pct"] is None


def test_no_eligibility_by_dropping_a_difficult_site():
    def lower(n):
        return wa.paired(dict.fromkeys(range(n), 1.0), dict.fromkeys(range(n), 0.9))

    metrics = {k: lower(7) for k in ("A", "D", "B")}
    assert wa.decision(metrics, lower(8))["eligible"]
    assert not wa.decision(metrics, lower(7))["eligible"]
    assert not wa.decision({**metrics, "D": lower(6)})["eligible"]
    assert not wa.decision({**metrics, "B": wa.paired({}, {})})["eligible"]
    worse = wa.paired(dict.fromkeys(range(7), 1.0), dict.fromkeys(range(7), 1.01))
    assert not wa.decision({**metrics, "A": worse})["eligible"]


def test_threshold_and_lost_sign():
    def sample(delta):
        return {
            "s": {
                "arm": {
                    v: dict(
                        physical=1.0, threshold=0.5, informative=v != "AGB", predicted=delta, same_direction=delta > 0
                    )
                    for v in wa.OBS
                }
            }
        }

    audit = wa.signals(sample(1.0), sample(-1.0))
    assert audit["eligible"] == audit["before"] == 5 and not audit["after"]
    assert {r["kind"] for r in audit["errors"]} == {"lost"}
    with pytest.raises(ValueError):
        wrong = sample(1.0)
        wrong["s"]["arm"]["NPP"]["physical"] = 5
        wa.signals(sample(1.0), wrong)


def test_mean_of_site_means_not_pooled_errors():
    def model(err):
        rows = {}
        for site, z in enumerate((err, 2 * err)):
            variables = dict.fromkeys(wa.OBS, z)
            score = dict(
                A=z,
                B=z,
                D=z,
                selection=11 * z,
                trajectory={"base": variables, "param": variables},
                response={"param": variables},
                signals={},
            )
            rows[str(site)] = {"strict": dict(status="ok", B=z, score=score)}
        return dict(roster={}, sites=rows)

    pair = wa.development(model(0.5), model(0.25), "strict")
    assert pair["metrics"]["D"]["relative_pct"] == -50
    assert pair["channels"]["B"]["NPP"]["before"]["mean"] == 0.75


def test_signed_final_stock_and_additional_site_are_separate():
    def data(t):
        site = {}
        for name, val in (("a", t), ("b", t * 2), ("extra", 100.0)):
            period = dict(T=val, components=dict.fromkeys(wa.OBS, val), stock_end_error=dict(AGB=-val, BGB=val))
            values = {k: period for k in wa.PRIMARY}
            values["annual"] = [period] * 48
            site[name] = dict(reference="same", parameters=[1], backends={"signed": dict(status="ok", periods=values)})
        return dict(sites=site, physical={})

    result = wa.time_windows(data(2), data(1), "signed", ("a", "b"), "extra")
    assert result["periods"]["future24"]["before"]["mean"] == 3
    assert result["annual"]["2010"]["delta"]["mean"] == -1.5
    assert result["additional"]["before"]["mean"] == 100
    assert result["end"]["AGB"]["absolute"]["delta"]["mean"] == -1.5
    assert result["end"]["AGB"]["signed"]["delta"]["mean"] == 1.5


def test_costs_count_actual_days_not_epochs():
    clock = {"cpu_s": 0.2, "wall_s": 0.3}

    def sample(y):
        return dict(years=y, loss=1.0, stats=[0.0] * 9, **dict.fromkeys(("loading", "transfer", "execution"), clock))

    rows = [
        dict(epoch=1, examples=[sample(24), sample(6)], norm=1.1, **clock),
        dict(epoch=1, examples=[sample(6)], norm=1.0, **clock),
    ]
    fit = dict(mode="extended", history=rows, peak_mib=3, contract={"total_years": 36}, **clock)
    costs = wa.costs(fit)
    assert costs["by_batch"]["6+24"]["clipped"] == 1 and costs["by_batch"]["6"]["clipped"] == 0
    assert np.isclose(costs["parts_s"]["cpu_s"]["loading"], 0.6)
    with pytest.raises(ValueError):
        wa.costs({**fit, "contract": {"total_years": 18}})

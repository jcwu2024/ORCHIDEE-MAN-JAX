import copy

import pytest

from research.monthly_coarse_graining import seed_assess as assess


def metadata(variant, seed=43, task="core29"):
    count = assess.capacity.COUNTS[task]
    sites = [f"mock{i}" for i in range(count)]
    rows = [dict(site=s, status="admitted") for s in sites]
    if task == "core29":
        rows.extend(dict(site=f"failed{i}", status="excluded") for i in range(3))
    return dict(
        variant=variant,
        task=task,
        mode="short",
        control=False,
        network=assess.network(variant, seed),
        parameters=assess.COUNTS[variant],
        completed=assess.capacity.STEPS[task],
        physics=assess.long.long_panel.PHYSICS,
        arms=list(assess.weak_directions.FIT_ARMS),
        roster=dict(group="train", rows=rows),
        contract=dict(seed=seed, years=dict.fromkeys(sites, 6), protocol="repeat-protocol"),
    )


@pytest.mark.parametrize("variant", tuple(assess.COUNTS))
def test_registered_repeat_scope_for_both_seeds_and_cohorts(variant):
    for seed in assess.SEEDS:
        for task in assess.TASKS:
            meta = metadata(variant, seed, task)
            for kind in ("validation", "long"):
                assert len(assess.training_sites(meta, kind)) == assess.capacity.COUNTS[task]
            assert meta["network"]["seed"] == seed
            assert meta["network"]["memory"] == (96 if variant == "m96" else 48)
            assert ("variant" in meta["network"]) == (variant in assess.architecture.VARIANTS)


def test_reject_control_seed17_extended_wrong_shape_and_wrong_roster():
    with pytest.raises(ValueError, match="repeat-seed candidate"):
        assess.network("control", 43)
    with pytest.raises(ValueError, match="repeat-seed candidate"):
        assess.network("m48", 17)
    meta = metadata("timescale")
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(dict(meta, control=True), "validation")
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(dict(meta, mode="extended"), "long")
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(dict(meta, parameters=75504), "validation")
    with pytest.raises(ValueError, match="registered final"):
        assess.training_sites(dict(meta, network=assess.network("attention", 43)), "validation")
    wrong = copy.deepcopy(meta)
    wrong["roster"]["rows"].pop()
    with pytest.raises(ValueError, match="training roster"):
        assess.training_sites(wrong, "long")
    wrong = copy.deepcopy(meta)
    wrong["contract"]["years"]["mock0"] = 24
    with pytest.raises(ValueError, match="six-year"):
        assess.training_sites(wrong, "long")


@pytest.mark.parametrize("variant", ("m48", "m96", "attention", "timescale"))
def test_fingerprints_preserve_the_corresponding_predictor_family(variant):
    meta = metadata(variant, seed=71)
    ck = dict(network=meta["network"], weights="mock-weight", report="mock-fit", step=meta["completed"])
    actual = assess.fingerprints(ck, meta["physics"])
    expected = (
        assess.architecture.fingerprints(ck, meta["physics"])
        if variant in assess.architecture.VARIANTS
        else assess.capacity.fingerprints(ck, meta["physics"])
    )
    assert actual == expected
    assert actual["candidate"]["fit"]["network"]["seed"] == 71
    assert actual["signed_candidate"]["fit"]["network"] == meta["network"]


def synthetic_receipt(variant="attention", kind="validation"):
    meta = metadata(variant, seed=43)
    ck = dict(network=meta["network"], weights="mock-weight", report="mock-fit", step=meta["completed"])
    ident, source, protocol = dict(backend="cpu", x64=True), {"seed_fit": "source"}, "repeat-protocol"
    record = dict(
        format=1,
        status="complete",
        kind=kind,
        variant=variant,
        seed=43,
        task=meta["task"],
        mode=meta["mode"],
        network=meta["network"],
        parameters=meta["parameters"],
        fit=ck,
        source=source,
        protocol=protocol,
        physics=meta["physics"],
        training_roster=meta["roster"],
        training_windows=meta["contract"]["years"],
        group="validation" if kind == "validation" else "train",
        obs=list(assess.OBS),
        backend="cpu",
        precision="float64",
        runtime=ident,
        environment=assess.ENV,
        **assess.fingerprints(ck, meta["physics"]),
    )
    return record, assess.capacity.seal(record, "mock-run"), meta, ck, ident, source, protocol


def test_receipt_rejects_seed_mixing_or_original_family_fingerprint():
    record, seal, meta, ck, ident, source, protocol = synthetic_receipt()
    assess.verify_receipt(record, "mock-run", seal, meta, ck, ident, source, protocol)
    wrong_seed = dict(record, seed=71)
    with pytest.raises(ValueError, match="assessment receipt"):
        assess.verify_receipt(wrong_seed, "mock-run", seal, meta, ck, ident, source, protocol)
    wrong_variant = dict(record, variant="timescale")
    with pytest.raises(ValueError, match="assessment receipt"):
        assess.verify_receipt(wrong_variant, "mock-run", seal, meta, ck, ident, source, protocol)
    wrong_source = dict(record, source={"other": "source"})
    with pytest.raises(ValueError, match="assessment receipt"):
        assess.verify_receipt(wrong_source, "mock-run", seal, meta, ck, ident, source, protocol)
    wrong_fingerprint = dict(record, **assess.capacity.fingerprints(ck, meta["physics"]))
    with pytest.raises(ValueError, match="forecast fingerprint"):
        assess.verify_receipt(wrong_fingerprint, "mock-run", seal, meta, ck, ident, source, protocol)


def test_validation_requires_empty_history_and_original_roster():
    roster = dict(group="validation", rows=[f"mock{i}" for i in range(8)])
    record = dict(roster=roster, plan="seed-protocol", historical={})
    assess.verify_development(record, roster, "seed-protocol")
    with pytest.raises(ValueError, match="repeated-seed prediction"):
        assess.verify_development(dict(record, historical={"strict": "old"}), roster, "seed-protocol")
    with pytest.raises(ValueError, match="development roster"):
        assess.verify_development(record, {"rows": roster["rows"][:-1]}, "seed-protocol")


def test_long_requires_fixed_denominator_roles_and_future_window():
    record, _, meta, _, _, _, _ = synthetic_receipt("m96", "long")
    original = metadata("m96")["roster"]
    record.update(
        roster=meta["roster"],
        reference_roster=original,
        windows={k: list(v) for k, v in assess.long.WINDOWS.items()},
        score_floor=list(assess.shared_score.FLOOR),
        sites={
            s: {
                "role": "main"
                if s in assess.long.MAIN
                else "additional"
                if s == assess.long.EXTRA
                else "original_physical_failure"
            }
            for s in assess.long.SITES
        },
    )
    assess.verify_long(record, meta, original)
    wrong = copy.deepcopy(record)
    wrong["sites"][assess.long.EXTRA]["role"] = "main"
    with pytest.raises(ValueError, match="diagnostic denominator"):
        assess.verify_long(wrong, meta, original)
    wrong = copy.deepcopy(record)
    wrong["windows"]["future24"] = [1986, 2010]
    with pytest.raises(ValueError, match="roster and windows"):
        assess.verify_long(wrong, meta, original)
    wrong = copy.deepcopy(record)
    wrong["sites"].pop(assess.long.OLD_FAILURE)
    with pytest.raises(ValueError, match="roster and windows"):
        assess.verify_long(wrong, meta, original)

from research.monthly_coarse_graining.multisoil_params_v2 import (
    ALL_PATTERNS,
    AXES,
    HELDOUT_PATTERNS,
    TRAIN_PATTERNS,
    balance_rows,
    build_core,
    build_supplemental,
    joint_history_rows,
    legacy_overlap,
    representative_sites,
    unique_plan_key,
    validate_plan_uniqueness,
)


def _rows():
    rows = []
    for index in range(669):
        rows.append(
            {
                "site": f"{index:03d}.0-{index // 360:03d}.0",
                "longitude": str(-179 + (index % 360)),
                "latitude": str(-89 + (index % 180)),
                "block_lon_index": "0",
                "block_lat_index": "0",
                "block_roles": "",
                "historical_role": "",
                "reference_njsc": "2",
                "njsc": str((index % 5) + 1),
                "candidate_split": "train" if index < 451 else ("dev" if index < 519 else "test"),
                "static": "pass",
                "base": "untested",
                "perturb": "untested",
                "full50": "untested",
            }
        )
    return rows


def test_core_axis_signs_are_balanced_and_not_locked_together():
    rows = _rows()
    plan = build_core(rows)
    assert len(plan) == 451 * 5
    vectors = {}
    for row in plan:
        if row["arm"] == "base":
            continue
        axis = next(a for a, field, _ in AXES if row[field] != "1")
        sign = 1 if float(row[next(field for a, field, _ in AXES if a == axis)]) > 1 else -1
        vectors.setdefault(row["site"], {})[axis] = sign
    patterns = {"".join("+" if vectors[s][a] > 0 else "-" for a, _, _ in AXES) for s in vectors}
    assert len(patterns) >= 10
    table = balance_rows(rows)
    global_axes = [r for r in table if r["row_type"] == "axis" and r["stratum"] == "ALL/ALL/ALL"]
    assert all(abs(int(r["imbalance"])) <= 1 for r in global_axes)
    stratum_axes = [r for r in table if r["row_type"] == "axis" and r["stratum"] != "ALL/ALL/ALL"]
    assert all(abs(int(r["imbalance"])) <= 1 for r in stratum_axes)


def test_joint_train_and_combo_holdout_are_complete_disjoint_and_unseen():
    rows = _rows()
    extras = build_supplemental(rows)
    n_reps = len(representative_sites(rows))
    assert len(ALL_PATTERNS) == 16
    assert len(TRAIN_PATTERNS) == 12
    assert len(HELDOUT_PATTERNS) == 4
    assert len(extras["joint_train"]) == n_reps * 12
    assert len(extras["joint_holdout"]) == n_reps * 4
    train_patterns = {r["arm"].removeprefix("joint_") for r in extras["joint_train"]}
    held_patterns = {r["arm"].removeprefix("joint_") for r in extras["joint_holdout"]}
    assert train_patterns == set(TRAIN_PATTERNS)
    assert held_patterns == HELDOUT_PATTERNS
    assert not train_patterns & held_patterns
    assert all(all(r[field] != "1" for _, field, _ in AXES) for r in extras["joint_holdout"])
    assert all(r["notes"] == "held_out_from_training_and_normalization" for r in extras["joint_holdout"])
    assert len(extras["opposite_single"]) == n_reps * 4


def test_all_plan_keys_are_unique_and_opposite_single_only_fills_missing_sign():
    rows = _rows()
    core = build_core(rows)
    extras = build_supplemental(rows)
    total = validate_plan_uniqueness(core, extras)
    assert total == len(core) + sum(map(len, extras.values()))
    keys = [unique_plan_key(r) for r in core]
    keys.extend(unique_plan_key(r) for plans in extras.values() for r in plans)
    assert len(keys) == len(set(keys))
    broken = dict(extras)
    broken["opposite_single"] = [*extras["opposite_single"], dict(core[0])]
    try:
        validate_plan_uniqueness(core, broken)
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate site/parameter/ARJV key was accepted")


def test_old_three_axis_slow_arms_are_not_claimed_as_unseen():
    # Legacy slow arms hold VCMAX25 at base and move C/ALLOC/RESIDENCE together.
    legacy = {("1", ".85", ".90", ".90"), ("1", "1.15", "1.10", "1.10")}
    held = set()
    magnitudes = (1.10, 1.15, 1.10, 1.10)
    for pattern in HELDOUT_PATTERNS:
        values = tuple(
            f"{magnitude if sign == '+' else 2.0 - magnitude:.2f}" for sign, magnitude in zip(pattern, magnitudes)
        )
        held.add(values)
    assert held.isdisjoint(legacy)
    history = joint_history_rows()
    assert len(history) == 16
    assert {r["pattern"] for r in history if r["role"] == "joint_training"} == set(TRAIN_PATTERNS)
    assert {r["pattern"] for r in history if r["role"] == "unseen_combo_validation"} == HELDOUT_PATTERNS
    assert {r["exact_historical_470_exposure"] for r in history} == {"no"}


def test_static_legacy_overlap_is_an_upper_bound_not_reuse(tmp_path):
    rows = _rows()
    for row in rows[:78]:
        row["full50"] = "pass"
    design = tmp_path / "design.tsv"
    sites = [r["site"] for r in rows[:20]]
    design.write_text("site\textra\n" + "".join(f"{site}\t1\n" for site in sites), encoding="utf-8")
    core = build_core(rows)
    extras = build_supplemental(rows)
    metrics = {r["metric"]: int(r["value"]) for r in legacy_overlap(rows, core, extras, design)}
    assert metrics["old_rows"] == 470
    assert 0 < metrics["candidate_site_arm_vector_overlaps"] < 470
    assert metrics["sites_with_any_overlap"] == 78
    assert metrics["arjv_linked_overlaps"] == 0
    assert metrics["candidate_site_arm_vector_overlaps"] == (
        metrics["core_parameter_vector_overlaps"] + metrics["opposite_single_overlaps"]
    )
    assert metrics["joint_train_overlaps"] == metrics["joint_holdout_overlaps"] == 0

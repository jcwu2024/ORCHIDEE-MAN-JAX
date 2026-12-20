from research.monthly_coarse_graining import expand_selection as selection


def test_extra_order_excludes_complete_independent_and_prior_blocks():
    # A training block is denser, a previous site shares one training block,
    # and every held-out block contains a second otherwise eligible station.
    groups = {
        "train": ["191.0-091.0", "201.0-091.0", "211.0-091.0"],
        "validation": ["221.0-091.0"],
        "test": ["231.0-091.0"],
    }
    confirmation = ["241.0-091.0"]
    excluded = ["213.0-091.0"]
    candidates = (
        groups["train"]
        + groups["validation"]
        + groups["test"]
        + confirmation
        + excluded
        + [
            "193.0-091.0",
            "195.0-091.0",
            "203.0-091.0",
            "205.0-091.0",
            "215.0-091.0",
            "223.0-091.0",
            "233.0-091.0",
            "243.0-091.0",
            "197.0-091.0",
        ]
    )
    screened = [dict(site=site, failures=["snow"] if site == "197.0-091.0" else []) for site in candidates]
    result, forbidden = selection.extra_order(screened, groups, excluded, confirmation)
    assert set(result) == {"193.0-091.0", "195.0-091.0", "203.0-091.0", "205.0-091.0"}
    assert len(set(map(selection.block, result[:2]))) == 2
    assert not set(map(selection.block, result)) & forbidden
    assert result == selection.extra_order(list(reversed(screened)), groups, excluded, confirmation)[0]


def test_source_candidate_table_is_frozen():
    assert selection.sha(selection.CANDIDATES) == selection.CANDIDATES_SHA
    assert selection.COUNT == 31
    assert selection.PILOT_COUNT == 4

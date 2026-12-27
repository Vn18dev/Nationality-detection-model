"""Unit tests for the routing rules in config.py.

Each predicted group must show and hide the correct result fields.
"""

from config import GROUP_ROUTES, RACE_TO_GROUP

EXPECTED_FIELDS = {
    "Indian": {"emotion", "age", "dress_colour"},
    "United States": {"emotion", "age"},
    "African": {"emotion", "dress_colour"},
    "Other": {"group", "emotion"},
}


def test_group_routes_match_spec():
    for group, expected in EXPECTED_FIELDS.items():
        assert group in GROUP_ROUTES, f"Missing route for group {group}"
        assert set(GROUP_ROUTES[group]) == expected, (
            f"Bad fields for {group}: {GROUP_ROUTES[group]}"
        )


def test_race_to_group_mapping():
    assert RACE_TO_GROUP["Indian"] == "Indian"
    assert RACE_TO_GROUP["Black"] == "African"
    assert RACE_TO_GROUP["White"] == "United States"
    assert RACE_TO_GROUP["Latino_Hispanic"] == "United States"
    assert RACE_TO_GROUP["East Asian"] == "Other"
    assert RACE_TO_GROUP["Southeast Asian"] == "Other"
    assert RACE_TO_GROUP["Middle Eastern"] == "Other"


def test_no_group_shows_every_field():
    all_fields = {"emotion", "age", "dress_colour", "group"}
    for group, fields in GROUP_ROUTES.items():
        assert set(fields) != all_fields, f"{group} shows all fields"

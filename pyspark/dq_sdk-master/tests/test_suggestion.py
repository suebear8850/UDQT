"""Unit tests for PySpark-based data_quality.suggestion."""

import json
import re
from datetime import datetime, timedelta, timezone

import pytest

from data_quality import DataQualityChecker
from data_quality import suggestion as sug


# -------- Helpers --------

def _df(spark, column, values, data_type="long"):
    """Create a single-column Spark DataFrame with an explicit schema."""
    escaped_column = column.replace("`", "``")

    return spark.createDataFrame(
        [(value,) for value in values],
        schema=f"`{escaped_column}` {data_type}",
    )


def _by_method(suggestions, method):
    """Select suggestions for one expectation method."""
    return [
        suggestion
        for suggestion in suggestions
        if suggestion["method"] == method
    ]


def _business_df(spark):
    """Small mixed-type dataset used by generation and round-trip tests."""
    return spark.createDataFrame(
        [
            (1, "active", 10),
            (2, "inactive", 20),
            (3, "pending", 30),
            (4, "active", 40),
            (5, "inactive", 50),
            (6, "pending", 60),
        ],
        schema="id long, status string, score long",
    )


def _suggestion(
    column,
    method,
    params=None,
    confidence=0.95,
    dimension="Validity",
):
    """Build a suggestion dictionary for conversion tests."""
    return {
        "column": column,
        "method": method,
        "params": {} if params is None else params,
        "confidence": confidence,
        "reason": "Test suggestion",
        "dimension": dimension,
    }


# -------- Completeness suggestions --------

def test_analyze_column_for_suggestions_completeness_low_nulls(spark):
    """A null rate below the configured threshold suggests not-null."""
    df = _df(spark, "x", [1, 2, 3, 4, 5, None])

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "x",
        {
            "null_rate_threshold": 0.2,
            "min_samples_for_suggestion": 3,
        },
    )

    not_null = _by_method(
        suggestions,
        "expect_column_values_to_not_be_null",
    )

    assert len(not_null) == 1
    assert not_null[0]["dimension"] == "Completeness"
    assert not_null[0]["confidence"] == pytest.approx(0.833)


def test_analyze_column_for_suggestions_completeness_high_nulls(spark):
    """
    Supply enough eligible samples so this tests the null-rate
    threshold rather than exiting on insufficient samples.
    """
    df = _df(spark, "x", [1, 2, 3] + [None] * 12)

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "x",
        {"null_rate_threshold": 0.05},
    )

    assert _by_method(
        suggestions,
        "expect_column_values_to_not_be_null",
    ) == []


# -------- Uniqueness suggestions --------

def test_analyze_column_for_suggestions_uniqueness_high(spark):
    df = _df(spark, "x", list(range(100)))

    suggestions = sug.analyze_column_for_suggestions(df, "x")
    unique = _by_method(
        suggestions,
        "expect_column_values_to_be_unique",
    )

    assert len(unique) == 1
    assert unique[0]["dimension"] == "Uniqueness"
    assert unique[0]["confidence"] == pytest.approx(1.0)


def test_analyze_column_for_suggestions_uniqueness_low(spark):
    df = _df(spark, "x", [1, 1, 1, 1, 1])

    suggestions = sug.analyze_column_for_suggestions(df, "x")

    assert _by_method(
        suggestions,
        "expect_column_values_to_be_unique",
    ) == []


# -------- Categorical suggestions --------

def test_analyze_column_for_suggestions_categorical(spark):
    df = _df(
        spark,
        "status",
        ["active", "inactive", "pending"] * 10,
        "string",
    )

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "status",
        {
            "min_samples_for_suggestion": 3,
            "categorical_max_distinct": 20,
            "categorical_coverage_threshold": 0.8,
        },
    )

    in_set = _by_method(
        suggestions,
        "expect_column_values_to_be_in_set",
    )

    assert len(in_set) == 1
    assert in_set[0]["dimension"] == "Validity"
    assert set(in_set[0]["params"]["allowed_values"]) == {
        "active",
        "inactive",
        "pending",
    }
    assert in_set[0]["confidence"] == pytest.approx(0.95)


def test_analyze_column_for_suggestions_categorical_high_cardinality(
    spark,
):
    df = _df(
        spark,
        "x",
        [f"value_{i}" for i in range(100)],
        "string",
    )

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "x",
        {"categorical_max_distinct": 20},
    )

    assert _by_method(
        suggestions,
        "expect_column_values_to_be_in_set",
    ) == []


# -------- Numeric range suggestions --------

def test_analyze_column_for_suggestions_numeric_range(spark):
    df = _df(spark, "score", [10, 20, 30, 40, 50])

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "score",
        {"min_samples_for_suggestion": 3},
    )

    ranges = _by_method(
        suggestions,
        "expect_column_values_to_be_in_range",
    )

    assert len(ranges) == 1
    assert ranges[0]["dimension"] == "Validity"

    params = ranges[0]["params"]

    # Observed range is 40; default padding is 4 on each side.
    assert params["min_val"] == pytest.approx(6.0)
    assert params["max_val"] == pytest.approx(54.0)


def test_analyze_column_for_suggestions_numeric_range_with_percentiles(
    spark,
):
    df = _df(spark, "score", list(range(100)) + [1000])

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "score",
        {"use_percentiles_for_ranges": True},
    )

    ranges = _by_method(
        suggestions,
        "expect_column_values_to_be_in_range",
    )

    assert len(ranges) == 1
    assert ranges[0]["params"]["max_val"] < 1000


# -------- Date range suggestions --------

def test_analyze_column_for_suggestions_date_range(spark):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    dates = [start + timedelta(days=i) for i in range(10)]
    df = _df(spark, "date", dates, "timestamp")

    suggestions = sug.analyze_column_for_suggestions(df, "date")

    date_ranges = _by_method(
        suggestions,
        "expect_column_values_to_be_in_date_range",
    )

    assert len(date_ranges) == 1
    assert date_ranges[0]["dimension"] == "Validity"

    params = date_ranges[0]["params"]

    assert params["min_date"].startswith("2024-01-01T")
    assert params["max_date"].startswith("2024-01-10T")


def test_analyze_column_for_suggestions_timeliness(spark):
    start = datetime.now(timezone.utc) - timedelta(days=30)
    dates = [start + timedelta(days=i) for i in range(10)]
    df = _df(spark, "date", dates, "timestamp")

    suggestions = sug.analyze_column_for_suggestions(df, "date")

    recent = _by_method(
        suggestions,
        "expect_column_values_to_be_recent",
    )

    assert len(recent) == 1
    assert recent[0]["dimension"] == "Timeliness"
    assert recent[0]["params"] == {
        "max_age_days": 365,
        "reference_date": None,
    }


def test_timestamp_range_suggestion_preserves_time_on_application(spark):
    dates = [
        datetime(2024, 1, 1, 9, 15, tzinfo=timezone.utc),
        datetime(2024, 1, 2, 12, 30, tzinfo=timezone.utc),
        datetime(2024, 1, 3, 18, 45, tzinfo=timezone.utc),
    ]
    df = _df(spark, "created_at", dates, "timestamp")

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "created_at",
    )
    date_ranges = _by_method(
        suggestions,
        "expect_column_values_to_be_in_date_range",
    )

    assert len(date_ranges) == 1
    assert "18:45:00" in date_ranges[0]["params"]["max_date"]

    checker = DataQualityChecker(df)
    checker.run_rules_from_json(
        sug.suggestions_to_json(date_ranges)
    )

    assert checker.results[0]["success_rate"] == pytest.approx(100.0)


# -------- Pattern detection --------

def test_pattern_detection_email(spark):
    emails = [
        "test@example.com",
        "user@domain.org",
        "admin@site.net",
        "info@test.com",
    ]
    df = _df(spark, "email", emails, "string")

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "email",
        {
            "min_samples_for_suggestion": 3,
            "pattern_detection_enabled": True,
            "pattern_match_threshold": 0.8,
        },
    )

    regex_suggestions = _by_method(
        suggestions,
        "expect_column_values_to_match_regex",
    )

    assert len(regex_suggestions) == 1

    pattern = regex_suggestions[0]["params"]["pattern"]

    assert "@" in pattern
    assert all(re.match(pattern, value) for value in emails)


def test_pattern_detection_uuid(spark):
    uuids = [
        "550e8400-e29b-41d4-a716-446655440000",
        "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        "6ba7b811-9dad-11d1-80b4-00c04fd430c8",
        "7ba7b812-9dad-11d1-80b4-00c04fd430c8",
    ]
    df = _df(spark, "id", uuids, "string")

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "id",
        {
            "min_samples_for_suggestion": 3,
            "pattern_detection_enabled": True,
            "pattern_match_threshold": 0.8,
        },
    )

    regex_suggestions = _by_method(
        suggestions,
        "expect_column_values_to_match_regex",
    )

    assert len(regex_suggestions) == 1

    pattern = regex_suggestions[0]["params"]["pattern"]

    assert all(re.match(pattern, value) for value in uuids)
    assert re.match(pattern, uuids[0].upper())


def test_pattern_detection_custom_id(spark):
    values = [f"CUST-{i:03d}" for i in range(20)]
    df = _df(spark, "customer_id", values, "string")

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "customer_id",
    )

    regex_suggestions = _by_method(
        suggestions,
        "expect_column_values_to_match_regex",
    )

    assert len(regex_suggestions) == 1

    pattern = regex_suggestions[0]["params"]["pattern"]

    assert all(re.match(pattern, value) for value in values)
    assert re.match(pattern, "cust-001")


def test_pattern_detection_disabled(spark):
    df = _df(
        spark,
        "email",
        ["a@example.com", "b@example.com", "c@example.com"],
        "string",
    )

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "email",
        {"pattern_detection_enabled": False},
    )

    assert _by_method(
        suggestions,
        "expect_column_values_to_match_regex",
    ) == []


# -------- Generate suggestions for multiple columns --------

def test_generate_suggestions_all_columns(spark):
    df = _business_df(spark)

    suggestions = sug.generate_suggestions(
        df,
        options={"min_samples_for_suggestion": 3},
    )

    assert suggestions
    assert {suggestion["column"] for suggestion in suggestions} == {
        "id",
        "status",
        "score",
    }


def test_generate_suggestions_specific_columns(spark):
    df = _business_df(spark)

    suggestions = sug.generate_suggestions(
        df,
        columns=["id", "status"],
        options={"min_samples_for_suggestion": 3},
    )

    assert suggestions
    assert {suggestion["column"] for suggestion in suggestions} == {
        "id",
        "status",
    }


def test_generate_suggestions_with_options(spark):
    df = _df(spark, "x", [1, 2, 3, None, None])

    suggestions_default = sug.generate_suggestions(
        df,
        columns=["x"],
        options={"min_samples_for_suggestion": 3},
    )
    suggestions_custom = sug.generate_suggestions(
        df,
        columns=["x"],
        options={
            "null_rate_threshold": 0.5,
            "min_samples_for_suggestion": 3,
        },
    )

    assert _by_method(
        suggestions_default,
        "expect_column_values_to_not_be_null",
    ) == []

    assert len(
        _by_method(
            suggestions_custom,
            "expect_column_values_to_not_be_null",
        )
    ) == 1


# -------- JSON conversion --------

def test_suggestions_to_json():
    suggestions = [
        _suggestion(
            "id",
            "expect_column_values_to_not_be_null",
            dimension="Completeness",
        ),
        _suggestion(
            "status",
            "expect_column_values_to_be_in_set",
            {"allowed_values": ["active", "inactive"]},
        ),
    ]

    json_rules = sug.suggestions_to_json(suggestions)

    assert json_rules == {
        "expect_column_values_to_not_be_null": [
            {"column": "id"}
        ],
        "expect_column_values_to_be_in_set": [
            {
                "column": "status",
                "allowed_values": ["active", "inactive"],
            }
        ],
    }

    # Conversion must not add "column" to the original params.
    assert suggestions[0]["params"] == {}
    assert "column" not in suggestions[1]["params"]


def test_suggestions_to_json_round_trip(spark):
    df = _business_df(spark)
    checker = DataQualityChecker(df)

    suggestions = checker.generate_suggestions(
        options={"min_samples_for_suggestion": 3}
    )

    assert suggestions

    json_rules = sug.suggestions_to_json(suggestions)

    assert isinstance(json_rules, dict)
    assert json_rules

    # Exercise an actual JSON serialization/deserialization round trip.
    restored_rules = json.loads(json.dumps(json_rules))

    checker2 = DataQualityChecker(df)
    checker2.run_rules_from_json(restored_rules)

    assert len(checker2.results) == len(suggestions)
    assert all(
        result["success_rate"] == pytest.approx(100.0)
        for result in checker2.results
    )


def test_suggestions_to_json_all_suggestion_types():
    email_pattern = (
        r"^[a-zA-Z0-9._%+-]+@"
        r"[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    )
    suggestions = [
        _suggestion(
            "id",
            "expect_column_values_to_not_be_null",
            dimension="Completeness",
        ),
        _suggestion(
            "id",
            "expect_column_values_to_be_unique",
            dimension="Uniqueness",
        ),
        _suggestion(
            "status",
            "expect_column_values_to_be_in_set",
            {"allowed_values": ["active", "inactive", "pending"]},
        ),
        _suggestion(
            "score",
            "expect_column_values_to_be_in_range",
            {"min_val": 0, "max_val": 100},
        ),
        _suggestion(
            "email",
            "expect_column_values_to_match_regex",
            {"pattern": email_pattern},
        ),
    ]

    json_rules = sug.suggestions_to_json(suggestions)

    assert set(json_rules) == {
        "expect_column_values_to_not_be_null",
        "expect_column_values_to_be_unique",
        "expect_column_values_to_be_in_set",
        "expect_column_values_to_be_in_range",
        "expect_column_values_to_match_regex",
    }

    assert json_rules["expect_column_values_to_not_be_null"] == [
        {"column": "id"}
    ]
    assert json_rules["expect_column_values_to_be_unique"] == [
        {"column": "id"}
    ]
    assert json_rules["expect_column_values_to_be_in_set"] == [
        {
            "column": "status",
            "allowed_values": ["active", "inactive", "pending"],
        }
    ]
    assert json_rules["expect_column_values_to_be_in_range"] == [
        {"column": "score", "min_val": 0, "max_val": 100}
    ]
    assert json_rules["expect_column_values_to_match_regex"] == [
        {"column": "email", "pattern": email_pattern}
    ]


def test_suggestions_to_json_empty_list():
    json_rules = sug.suggestions_to_json([])

    assert json_rules == {}
    assert isinstance(json_rules, dict)


def test_suggestions_to_json_multiple_same_method():
    suggestions = [
        _suggestion(
            "id",
            "expect_column_values_to_not_be_null",
            dimension="Completeness",
        ),
        _suggestion(
            "name",
            "expect_column_values_to_not_be_null",
            dimension="Completeness",
        ),
    ]

    json_rules = sug.suggestions_to_json(suggestions)
    configs = json_rules["expect_column_values_to_not_be_null"]

    assert len(configs) == 2
    assert {config["column"] for config in configs} == {"id", "name"}


# -------- Edge cases --------

def test_edge_cases_all_nulls(spark):
    df = _df(spark, "x", [None] * 10)

    assert sug.analyze_column_for_suggestions(df, "x") == []


def test_edge_cases_high_cardinality(spark):
    df = _df(
        spark,
        "x",
        [f"value_{i}" for i in range(1000)],
        "string",
    )

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "x",
        {"categorical_max_distinct": 20},
    )

    assert _by_method(
        suggestions,
        "expect_column_values_to_be_in_set",
    ) == []


def test_edge_cases_empty_dataframe(spark):
    df = _df(spark, "x", [])

    assert sug.generate_suggestions(df) == []


def test_edge_cases_single_value(spark):
    df = _df(spark, "x", [1] * 10)

    suggestions = sug.analyze_column_for_suggestions(df, "x")

    assert isinstance(suggestions, list)
    assert _by_method(
        suggestions,
        "expect_column_values_to_be_unique",
    ) == []
    assert _by_method(
        suggestions,
        "expect_column_values_to_be_in_range",
    ) == []


def test_edge_cases_missing_column(spark):
    df = _df(spark, "x", [1, 2, 3])

    assert sug.analyze_column_for_suggestions(
        df,
        "nonexistent",
    ) == []


def test_edge_cases_insufficient_samples(spark):
    df = _df(spark, "x", [1, 2])

    # The actual default minimum is 3, not 10.
    assert sug.DEFAULT_OPTIONS["min_samples_for_suggestion"] == 3
    assert sug.analyze_column_for_suggestions(df, "x") == []

    suggestions = sug.analyze_column_for_suggestions(
        df,
        "x",
        {"min_samples_for_suggestion": 2},
    )

    assert suggestions
    assert len(
        _by_method(
            suggestions,
            "expect_column_values_to_be_unique",
        )
    ) == 1
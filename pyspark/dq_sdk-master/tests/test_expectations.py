"""Unit tests for PySpark-based data_quality.expectations."""

from datetime import datetime, timezone

import pytest
from pyspark.sql.types import (
    LongType,
    StructField,
    StructType,
)

from data_quality import expectations as exp


def _df(spark, column, values, data_type="long"):
    """Build a single-column Spark DataFrame with an explicit schema."""
    escaped_column = column.replace("`", "``")

    return spark.createDataFrame(
        [(value,) for value in values],
        schema=f"`{escaped_column}` {data_type}",
    )


def _timestamp(day, month=1, year=2024):
    """Construct a timezone-aware test timestamp."""
    return datetime(year, month, day, tzinfo=timezone.utc)


# -------- Single-column: not null --------

def test_expect_column_values_to_not_be_null_pass(spark):
    df = _df(spark, "x", [1, 2, 3])
    results = []

    exp.expect_column_values_to_not_be_null(df, results, "x")

    assert len(results) == 1
    assert results[0]["column"] == "x"
    assert results[0]["rule"] == "not null"
    assert results[0]["success_rate"] == pytest.approx(100.0)
    assert results[0]["dimension"] == "Completeness"
    assert results[0]["details"] == {
        "total": 3,
        "passed": 3,
        "failed": 0,
    }


def test_expect_column_values_to_not_be_null_fail(spark):
    df = _df(spark, "x", [1, None, 3])
    results = []

    exp.expect_column_values_to_not_be_null(df, results, "x")

    assert len(results) == 1
    assert results[0]["success_rate"] == pytest.approx(2 / 3 * 100)
    assert results[0]["details"]["failed"] == 1


def test_expect_column_values_to_not_be_null_nan_is_missing(spark):
    df = _df(
        spark,
        "x",
        [1.0, float("nan"), None],
        "double",
    )
    results = []

    exp.expect_column_values_to_not_be_null(df, results, "x")

    assert results[0]["details"] == {
        "total": 3,
        "passed": 1,
        "failed": 2,
    }


# -------- Single-column: unique --------

def test_expect_column_values_to_be_unique_pass(spark):
    df = _df(spark, "x", [1, 2, 3])
    results = []

    exp.expect_column_values_to_be_unique(df, results, "x")

    assert len(results) == 1
    assert results[0]["rule"] == "unique"
    assert results[0]["dimension"] == "Uniqueness"
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_expect_column_values_to_be_unique_fail(spark):
    df = _df(spark, "x", [1, 1, 2])
    results = []

    exp.expect_column_values_to_be_unique(df, results, "x")

    assert len(results) == 1
    assert results[0]["success_rate"] == pytest.approx(100 / 3)
    assert results[0]["details"] == {
        "total": 3,
        "passed": 1,
        "failed": 2,
    }


def test_expect_column_values_to_be_unique_excludes_nulls(spark):
    df = _df(spark, "x", [1, 2, None, None])
    results = []

    exp.expect_column_values_to_be_unique(df, results, "x")

    assert results[0]["success_rate"] == pytest.approx(100.0)
    assert results[0]["details"] == {
        "total": 2,
        "passed": 2,
        "failed": 0,
    }


# -------- Single-column: in set --------

def test_expect_column_values_to_be_in_set_pass(spark):
    df = _df(spark, "status", ["a", "b", "a"], "string")
    results = []

    exp.expect_column_values_to_be_in_set(
        df, results, "status", ["a", "b"]
    )

    assert len(results) == 1
    assert results[0]["rule"] == "in allowed set"
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_expect_column_values_to_be_in_set_fail(spark):
    df = _df(spark, "status", ["a", "x", "b"], "string")
    results = []

    exp.expect_column_values_to_be_in_set(
        df, results, "status", ["a", "b"]
    )

    assert len(results) == 1
    assert results[0]["success_rate"] == pytest.approx(2 / 3 * 100)
    assert results[0]["details"]["failed"] == 1


@pytest.mark.parametrize(
    "allowed, expected_passed",
    [
        (["a"], 1),
        (["a", None], 2),
        ([], 0),
    ],
)
def test_expect_column_values_to_be_in_set_missing_handling(
    spark, allowed, expected_passed
):
    df = _df(spark, "status", ["a", None], "string")
    results = []

    exp.expect_column_values_to_be_in_set(
        df, results, "status", allowed
    )

    assert results[0]["details"]["passed"] == expected_passed
    assert results[0]["details"]["failed"] == 2 - expected_passed


# -------- Single-column: regex --------

def test_expect_column_values_to_match_regex_pass(spark):
    df = _df(spark, "code", ["A1", "A2", "A3"], "string")
    results = []

    exp.expect_column_values_to_match_regex(
        df, results, "code", r"^A\d$"
    )

    assert len(results) == 1
    assert results[0]["rule"] == "matches regex"
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_expect_column_values_to_match_regex_fail(spark):
    df = _df(spark, "code", ["A1", "B2", "A3"], "string")
    results = []

    exp.expect_column_values_to_match_regex(
        df, results, "code", r"^A\d$"
    )

    assert len(results) == 1
    assert results[0]["success_rate"] == pytest.approx(2 / 3 * 100)
    assert results[0]["details"]["failed"] == 1


def test_regex_excludes_null_empty_and_whitespace(spark):
    df = _df(
        spark,
        "code",
        ["A1", "B2", None, "", " \t\n"],
        "string",
    )
    results = []

    exp.expect_column_values_to_match_regex(
        df, results, "code", r"^A\d$"
    )

    assert results[0]["success_rate"] == pytest.approx(50.0)
    assert results[0]["details"] == {
        "total": 2,
        "excluded": 3,
        "passed": 1,
        "failed": 1,
        "pattern": r"^A\d$",
    }


def test_regex_no_eligible_values_is_not_applicable(spark):
    df = _df(spark, "code", [None, "", "   "], "string")
    results = []

    exp.expect_column_values_to_match_regex(
        df, results, "code", r"^A\d$"
    )

    assert results[0]["success_rate"] is None
    assert results[0]["details"]["total"] == 0
    assert results[0]["details"]["excluded"] == 3


# -------- Single-column: range --------

def test_expect_column_values_to_be_in_range_pass(spark):
    df = _df(spark, "score", [10, 20, 30])
    results = []

    exp.expect_column_values_to_be_in_range(
        df, results, "score", 0, 100
    )

    assert len(results) == 1
    assert "in range" in results[0]["rule"]
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_expect_column_values_to_be_in_range_fail(spark):
    df = _df(spark, "score", [10, 200, 30])
    results = []

    exp.expect_column_values_to_be_in_range(
        df, results, "score", 0, 100
    )

    assert len(results) == 1
    assert results[0]["success_rate"] == pytest.approx(2 / 3 * 100)
    assert results[0]["details"]["failed"] == 1


def test_numeric_range_includes_bounds_and_fails_missing(spark):
    df = _df(
        spark,
        "score",
        [0.0, 100.0, None, float("nan")],
        "double",
    )
    results = []

    exp.expect_column_values_to_be_in_range(
        df, results, "score", 0, 100
    )

    assert results[0]["details"] == {
        "total": 4,
        "passed": 2,
        "failed": 2,
        "range": (0, 100),
    }


# -------- Single-column: date range --------

def test_expect_column_values_to_be_in_date_range_pass(spark):
    df = _df(
        spark,
        "d",
        [_timestamp(1), _timestamp(15), _timestamp(31)],
        "timestamp",
    )
    results = []

    exp.expect_column_values_to_be_in_date_range(
        df, results, "d", "2024-01-01", "2024-02-01"
    )

    assert len(results) == 1
    assert results[0]["rule"] == "in date range"
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_expect_column_values_to_be_in_date_range_fail(spark):
    df = _df(
        spark,
        "d",
        [_timestamp(1), _timestamp(1, month=3)],
        "timestamp",
    )
    results = []

    exp.expect_column_values_to_be_in_date_range(
        df, results, "d", "2024-01-01", "2024-02-01"
    )

    assert len(results) == 1
    assert results[0]["success_rate"] == pytest.approx(50.0)


def test_date_range_excludes_invalid_and_missing_dates(spark):
    df = _df(
        spark,
        "d",
        ["2024-01-15", "invalid", None, "2024-03-01"],
        "string",
    )
    results = []

    exp.expect_column_values_to_be_in_date_range(
        df, results, "d", "2024-01-01", "2024-02-01"
    )

    assert results[0]["details"]["total"] == 2
    assert results[0]["details"]["passed"] == 1
    assert results[0]["details"]["failed"] == 1
    assert results[0]["success_rate"] == pytest.approx(50.0)


# -------- Multi-column --------

def test_expect_columns_values_to_not_be_null(spark):
    df = spark.createDataFrame(
        [(1, 4), (2, None), (3, 6)],
        schema="a long, b long",
    )
    results = []

    exp.expect_columns_values_to_not_be_null(
        df, results, ["a", "b"]
    )

    assert len(results) == 1
    assert results[0]["rule"] == "all not null"
    assert results[0]["column"] == "a, b"
    assert results[0]["details"]["columns"] == ["a", "b"]
    assert results[0]["details"]["failed"] == 1


def test_expect_columns_values_to_be_unique(spark):
    df = spark.createDataFrame(
        [(1, 10), (1, 10), (2, 20)],
        schema="a long, b long",
    )
    results = []

    exp.expect_columns_values_to_be_unique(
        df, results, ["a", "b"]
    )

    assert len(results) == 1
    assert results[0]["rule"] == "unique combination"
    assert results[0]["details"]["failed"] == 2
    assert results[0]["success_rate"] == pytest.approx(100 / 3)


def test_multi_column_unique_includes_null_combinations(spark):
    df = spark.createDataFrame(
        [(1, None), (1, None), (2, None)],
        schema="a long, b long",
    )
    results = []

    exp.expect_columns_values_to_be_unique(
        df, results, ["a", "b"]
    )

    assert results[0]["details"]["total"] == 3
    assert results[0]["details"]["passed"] == 1
    assert results[0]["details"]["failed"] == 2


@pytest.mark.parametrize(
    "allowed_values",
    [
        {"x": ["a", "b"], "y": [1, 2]},
        [["a", "b"], [1, 2]],
    ],
)
def test_expect_columns_values_to_be_in_sets(spark, allowed_values):
    df = spark.createDataFrame(
        [("a", 1), ("b", 2)],
        schema="x string, y long",
    )
    results = []

    exp.expect_columns_values_to_be_in_sets(
        df, results, ["x", "y"], allowed_values
    )

    assert len(results) == 1
    assert results[0]["rule"] == "all in allowed sets"
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_expect_columns_values_to_match_patterns(spark):
    df = spark.createDataFrame(
        [("A1", "1"), ("B2", "2")],
        schema="code string, id string",
    )
    results = []

    exp.expect_columns_values_to_match_patterns(
        df,
        results,
        ["code", "id"],
        {"code": r"^[AB]\d$", "id": r"^\d$"},
    )

    assert len(results) == 1
    assert results[0]["rule"] == "all match patterns"
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_multi_column_patterns_fail_nulls(spark):
    df = spark.createDataFrame(
        [("A1", "1"), (None, "2")],
        schema="code string, id string",
    )
    results = []

    exp.expect_columns_values_to_match_patterns(
        df,
        results,
        ["code", "id"],
        {"code": r"^A\d$", "id": r"^\d$"},
    )

    assert results[0]["details"]["total"] == 2
    assert results[0]["details"]["failed"] == 1
    assert results[0]["success_rate"] == pytest.approx(50.0)


def test_expect_columns_values_to_be_in_ranges(spark):
    df = spark.createDataFrame(
        [(10, 25), (20, 35)],
        schema="score long, age long",
    )
    results = []

    exp.expect_columns_values_to_be_in_ranges(
        df,
        results,
        ["score", "age"],
        {"score": (0, 100), "age": (0, 120)},
    )

    assert len(results) == 1
    assert results[0]["rule"] == "all in ranges"
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_two_expectations_append_two_results(spark):
    df = _df(spark, "x", [1, 2, 3])
    results = []

    exp.expect_column_values_to_not_be_null(df, results, "x")
    exp.expect_column_values_to_be_unique(df, results, "x")

    assert len(results) == 2


# -------- Timeliness --------

def test_expect_column_values_to_be_recent_pass(spark):
    df = _df(
        spark,
        "d",
        [_timestamp(1, month=6), _timestamp(2, month=6)],
        "timestamp",
    )
    results = []

    exp.expect_column_values_to_be_recent(
        df,
        results,
        "d",
        max_age_days=30,
        reference_date="2024-06-15",
    )

    assert len(results) == 1
    assert results[0]["dimension"] == "Timeliness"
    assert "recent within" in results[0]["rule"]
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_expect_column_values_to_be_recent_fail(spark):
    df = _df(
        spark,
        "d",
        [
            _timestamp(1, year=2020),
            _timestamp(1, month=6),
        ],
        "timestamp",
    )
    results = []

    exp.expect_column_values_to_be_recent(
        df,
        results,
        "d",
        max_age_days=30,
        reference_date="2024-06-15",
    )

    assert len(results) == 1
    assert results[0]["success_rate"] == pytest.approx(50.0)
    assert results[0]["details"]["failed"] == 1


def test_recent_missing_and_invalid_dates_fail(spark):
    df = _df(
        spark,
        "d",
        ["2024-06-01", "invalid", None],
        "string",
    )
    results = []

    exp.expect_column_values_to_be_recent(
        df,
        results,
        "d",
        max_age_days=30,
        reference_date="2024-06-15",
    )

    assert results[0]["details"]["total"] == 3
    assert results[0]["details"]["passed"] == 1
    assert results[0]["details"]["failed"] == 2


# -------- Accuracy --------

def test_expect_column_values_to_match_reference_pass(spark):
    df = _df(spark, "id", [1, 2, 3])
    results = []

    exp.expect_column_values_to_match_reference(
        df, results, "id", [1, 2, 3, 4]
    )

    assert len(results) == 1
    assert results[0]["dimension"] == "Accuracy"
    assert results[0]["rule"] == "match reference"
    assert results[0]["success_rate"] == pytest.approx(100.0)


def test_expect_column_values_to_match_reference_fail(spark):
    df = _df(spark, "id", [1, 2, 99])
    results = []

    exp.expect_column_values_to_match_reference(
        df, results, "id", [1, 2, 3]
    )

    assert len(results) == 1
    assert results[0]["success_rate"] == pytest.approx(2 / 3 * 100)
    assert results[0]["details"]["failed"] == 1


def test_reference_spark_dataframe_deduplicates_and_excludes_nulls(spark):
    df = _df(spark, "id", [1, 1, 2, 99, None])
    reference = _df(spark, "allowed_id", [1, 1, 2, None])
    results = []

    exp.expect_column_values_to_match_reference(
        df, results, "id", reference
    )

    assert results[0]["details"] == {
        "total": 5,
        "passed": 3,
        "failed": 2,
        "reference_count": 2,
    }
    assert results[0]["success_rate"] == pytest.approx(60.0)


# -------- Empty datasets --------

@pytest.mark.parametrize(
    "expectation, kwargs",
    [
        (exp.expect_column_values_to_not_be_null, {}),
        (exp.expect_column_values_to_be_unique, {}),
        (
            exp.expect_column_values_to_be_in_set,
            {"allowed_values": [1, 2]},
        ),
        (
            exp.expect_column_values_to_be_in_range,
            {"min_val": 0, "max_val": 100},
        ),
    ],
)
def test_empty_dataframe_returns_zero_counts(
    spark, expectation, kwargs
):
    df = _df(spark, "x", [])
    results = []

    expectation(df, results, "x", **kwargs)

    assert len(results) == 1
    assert results[0]["success_rate"] == 0
    assert results[0]["details"]["total"] == 0
    assert results[0]["details"]["passed"] == 0
    assert results[0]["details"]["failed"] == 0
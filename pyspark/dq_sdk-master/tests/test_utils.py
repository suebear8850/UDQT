"""Unit tests for PySpark-compatible data_quality.utils."""

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from data_quality.utils import (
    normalize_columns,
    levenshtein_distance,
    levenshtein_ratio,
    classify_data_type,
    calculate_quality_scores,
    is_critical_data_element,
)


def _df(spark, values, data_type="long", column="x"):
    """Create a single-column Spark DataFrame with an explicit schema."""
    escaped_column = column.replace("`", "``")

    return spark.createDataFrame(
        [(value,) for value in values],
        schema=f"`{escaped_column}` {data_type}",
    )


class TestNormalizeColumns:
    def test_string_returns_list(self):
        assert normalize_columns("col") == ["col"]

    def test_list_returns_list(self):
        assert normalize_columns(["a", "b"]) == ["a", "b"]

    def test_tuple_returns_list(self):
        assert normalize_columns(("a", "b")) == ["a", "b"]

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="string, list, or tuple"):
            normalize_columns(123)

        with pytest.raises(ValueError):
            normalize_columns(None)


class TestLevenshteinDistance:
    def test_known_pair(self):
        assert levenshtein_distance("kitten", "sitting") == 3

    def test_empty_string(self):
        assert levenshtein_distance("", "abc") == 3
        assert levenshtein_distance("abc", "") == 3

    def test_equal_strings(self):
        assert levenshtein_distance("same", "same") == 0

    def test_numeric_coerced_to_str(self):
        assert levenshtein_distance(123, 123) == 0

    def test_symmetry(self):
        assert levenshtein_distance("short", "longer") == (
            levenshtein_distance("longer", "short")
        )


class TestLevenshteinRatio:
    def test_equal_strings(self):
        assert levenshtein_ratio("same", "same") == 1.0

    def test_derived_from_distance(self):
        # Distance is 3; maximum string length is 7.
        assert levenshtein_ratio("kitten", "sitting") == (
            pytest.approx(4 / 7)
        )

    def test_zero_length(self):
        assert levenshtein_ratio("", "") == 1.0

    def test_one_empty_string(self):
        assert levenshtein_ratio("", "abc") == 0.0


class TestClassifyDataType:
    def test_datetime(self, spark):
        df = _df(
            spark,
            [
                datetime(2024, 1, 1, tzinfo=timezone.utc),
                datetime(2024, 1, 2, tzinfo=timezone.utc),
            ],
            "timestamp",
        )

        assert classify_data_type(df) == "Date/Time"

    def test_date(self, spark):
        df = _df(
            spark,
            [date(2024, 1, 1), date(2024, 1, 2)],
            "date",
        )

        assert classify_data_type(df) == "Date/Time"

    def test_integer(self, spark):
        df = _df(spark, [1, 2, 3])

        assert classify_data_type(df) == "Integer"

    def test_float_decimal(self, spark):
        df = _df(spark, [1.0, 2.5, 3.0], "double")

        assert classify_data_type(df) == "Decimal"

    def test_fixed_precision_decimal(self, spark):
        df = _df(
            spark,
            [Decimal("1.25"), Decimal("2.50")],
            "decimal(10,2)",
        )

        assert classify_data_type(df) == "Decimal"

    def test_bool(self, spark):
        df = _df(spark, [True, False, True], "boolean")

        assert classify_data_type(df) == "Boolean"

    def test_object_string(self, spark):
        df = _df(spark, ["a", "b", "c"], "string")

        assert classify_data_type(df) == "Text/String"

    def test_categorical_values_as_strings(self, spark):
        """Repeated text values remain a Spark string column."""
        df = _df(spark, ["a", "b", "a"], "string")

        assert classify_data_type(df) == "Text/String"

    def test_boolean_strings(self, spark):
        df = _df(
            spark,
            ["true", "FALSE", "1", "0", None],
            "string",
        )

        assert classify_data_type(df) == "Boolean"

    def test_all_null_string_column(self, spark):
        df = _df(spark, [None, None], "string")

        assert classify_data_type(df) == "Text/String"


class TestCalculateQualityScores:
    def test_returns_keys(self, spark):
        df = _df(spark, [1, 2, 3])

        out = calculate_quality_scores(df)

        assert set(out) == {
            "completeness",
            "uniqueness",
            "consistency",
        }

    def test_with_nulls(self, spark):
        df = _df(spark, [1, 2, None, 4, 5])

        out = calculate_quality_scores(df)

        assert out["completeness"] == pytest.approx(80.0)
        assert out["uniqueness"] == pytest.approx(80.0)
        assert 0 <= out["consistency"] <= 100

    def test_full_unique(self, spark):
        df = _df(spark, [1, 2, 3, 4, 5])

        out = calculate_quality_scores(df)

        assert out["completeness"] == pytest.approx(100.0)
        assert out["uniqueness"] == pytest.approx(100.0)
        assert 0 <= out["consistency"] <= 100

    def test_uniqueness_is_distinct_over_total(self, spark):
        """
        Profiling uniqueness differs from the unique expectation:
        two distinct non-null values / four total rows = 50%.
        """
        df = _df(spark, [1, 1, 2, None])

        out = calculate_quality_scores(df)

        assert out["completeness"] == pytest.approx(75.0)
        assert out["uniqueness"] == pytest.approx(50.0)

    def test_nan_is_missing(self, spark):
        df = _df(
            spark,
            [1.0, 2.0, float("nan"), None],
            "double",
        )

        out = calculate_quality_scores(df)

        assert out["completeness"] == pytest.approx(50.0)
        assert out["uniqueness"] == pytest.approx(50.0)
        assert out["consistency"] == pytest.approx(100.0)

    def test_empty_column(self, spark):
        df = _df(spark, [])

        assert calculate_quality_scores(df) == {
            "completeness": 0.0,
            "uniqueness": 0.0,
            "consistency": 0.0,
        }

    def test_all_null_column(self, spark):
        df = _df(spark, [None, None, None])

        assert calculate_quality_scores(df) == {
            "completeness": 0.0,
            "uniqueness": 0.0,
            "consistency": 0.0,
        }

    def test_numeric_outliers_reduce_consistency(self, spark):
        df = _df(spark, [1, 2, 3, 4, 100])

        out = calculate_quality_scores(df)

        # One outlier out of five gives a 40-point penalty;
        # the original scoring formula floors the score at 70.
        assert out["consistency"] == pytest.approx(70.0)

    def test_invalid_email_reduces_consistency(self, spark):
        df = _df(
            spark,
            ["a@example.com", "invalid@"],
            "string",
            column="email",
        )

        out = calculate_quality_scores(df)

        assert out["consistency"] == pytest.approx(50.0)


class TestIsCriticalDataElement:
    def test_user_specified_in_list(self, spark):
        df = _df(spark, [1, 2, 3], column="id")

        assert is_critical_data_element(
            "id",
            df,
            ["id", "name"],
        ) is True

    def test_user_specified_not_in_list(self, spark):
        df = _df(spark, [1, 2, 3], column="other")

        assert is_critical_data_element(
            "other",
            df,
            ["id", "name"],
        ) is False

    def test_auto_high_completeness(self, spark):
        df = _df(spark, list(range(1, 11)))

        assert is_critical_data_element("x", df, []) is True

    def test_auto_low_completeness(self, spark):
        df = _df(spark, [1, None, None, None, None])

        assert is_critical_data_element("x", df, []) is False

    def test_auto_completeness_boundary(self, spark):
        df = _df(spark, [1, 2, 3, 4, None])

        assert is_critical_data_element("x", df, []) is True

    def test_empty_column_is_not_automatically_critical(self, spark):
        df = _df(spark, [])

        assert is_critical_data_element("x", df, []) is False


class TestProfilingInputValidation:
    """Profiling functions require single-column Spark DataFrames."""

    @pytest.mark.parametrize(
        "function",
        [classify_data_type, calculate_quality_scores],
    )
    def test_non_dataframe_raises(self, function):
        with pytest.raises(TypeError, match="single-column"):
            function([1, 2, 3])

    @pytest.mark.parametrize(
        "function",
        [classify_data_type, calculate_quality_scores],
    )
    def test_multiple_columns_raise(self, spark, function):
        df = spark.createDataFrame(
            [(1, 2)],
            schema="a long, b long",
        )

        with pytest.raises(ValueError, match="exactly one column"):
            function(df)
"""
Expectation functions for PySpark data quality checks.

Each public function takes (df, results, ...) and appends one
result dictionary to results.

Dataset operations remain distributed. Only aggregated metrics
are returned to the driver.
"""

import math
import re
from datetime import date, datetime, timezone
from functools import reduce
from numbers import Real

from pyspark.sql import DataFrame, Column
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, DoubleType, FloatType

from data_quality.utils import normalize_columns


# -------- Internal helpers --------

def _record(results, column, rule, success_rate, details, dimension):
    """Append one expectation result dictionary."""
    results.append(
        {
            "column": column,
            "rule": rule,
            "success_rate": success_rate,
            "details": details,
            "dimension": dimension,
        }
    )


def _column(name: str) -> Column:
    """Reference a literal column name, including dots and backticks."""
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def _value(df: DataFrame, name: str) -> Column:
    """Normalize floating-point NaN to null."""
    if name not in df.columns:
        raise ValueError(f"Column {name!r} does not exist.")

    value = _column(name)

    if isinstance(df.schema[name].dataType, (FloatType, DoubleType)):
        return F.when(F.isnan(value), F.lit(None)).otherwise(value)

    return value


def _columns(df: DataFrame, columns):
    """Normalize and validate a column list."""
    names = list(normalize_columns(columns))

    if not names:
        raise ValueError("At least one column is required.")

    for name in names:
        if name not in df.columns:
            raise ValueError(f"Column {name!r} does not exist.")

    return names


def _all(conditions):
    """AND conditions; an empty list imposes no restrictions."""
    return reduce(
        lambda left, right: left & right,
        conditions,
        F.lit(True),
    )


def _counts(df: DataFrame, valid: Column):
    """Count all rows and rows satisfying a condition."""
    metrics = df.agg(
        F.count(F.lit(1)).alias("total"),
        F.sum(
            F.when(
                F.coalesce(valid, F.lit(False)),
                1,
            ).otherwise(0)
        ).alias("passed"),
    ).first()

    total = int(metrics["total"])
    passed = int(metrics["passed"] or 0)

    return total, passed, total - passed


def _rate(total, passed):
    return passed / total * 100 if total else 0


def _record_condition(
    df,
    results,
    column,
    rule,
    valid,
    dimension,
    extra_details=None,
):
    total, passed, failed = _counts(df, valid)

    details = {
        "total": total,
        "passed": passed,
        "failed": failed,
    }
    if extra_details:
        details.update(extra_details)

    _record(
        results,
        column,
        rule,
        _rate(total, passed),
        details,
        dimension,
    )


def _is_local_missing(value):
    """Recognize None and floating-point NaN in local value collections."""
    return value is None or (
        isinstance(value, Real) and math.isnan(value)
    )


def _membership(value: Column, allowed_values):
    """
    Build a local allowed-values predicate.

    Missing values match when the supplied collection explicitly
    contains None or NaN.
    """
    allowed = list(allowed_values)

    allows_missing = any(_is_local_missing(item) for item in allowed)
    non_missing = [
        item for item in allowed if not _is_local_missing(item)
    ]

    present_match = (
        F.coalesce(value.isin(non_missing), F.lit(False))
        if non_missing
        else F.lit(False)
    )

    return allowed, (
        present_match | value.isNull()
        if allows_missing
        else present_match
    )


def _regex_matcher(pattern):
    """
    Preserve Python re.match semantics rather than switching
    silently to Spark's Java regex engine.
    """
    compiled = re.compile(pattern)

    def matches(value):
        return (
            value is not None
            and compiled.match(str(value)) is not None
        )

    return F.udf(matches, BooleanType())


def _date_value(df: DataFrame, column: str) -> Column:
    """Parse values using Spark's timestamp parsing rules."""
    return F.try_to_timestamp(_value(df, column))


def _timestamp_input(value):
    """Convert supported scalar date inputs to timestamp text."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, str):
        return value

    raise TypeError(
        "Date bounds and reference_date must be strings, "
        "datetime.date, or datetime.datetime objects."
    )


def _validate_timestamp_literals(spark, **values):
    """
    Validate scalar timestamps without reading dataset rows.

    Return their text representations so subsequent expressions
    use the same Spark timestamp parsing rules.
    """
    text = {
        name: _timestamp_input(value)
        for name, value in values.items()
    }

    parsed = spark.range(1).select(
        *[
            F.try_to_timestamp(F.lit(value)).alias(name)
            for name, value in text.items()
        ]
    ).first()

    for name in text:
        if parsed[name] is None:
            raise ValueError(
                f"Invalid timestamp for {name}: {values[name]!r}"
            )

    return text


# -------- Single-column expectations --------

def expect_column_values_to_not_be_null(df, results, column):
    _record_condition(
        df,
        results,
        column,
        "not null",
        _value(df, column).isNotNull(),
        "Completeness",
    )


def expect_column_values_to_be_unique(df, results, column):
    """
    Exclude missing values from the denominator.

    Every row belonging to a duplicated non-null value fails;
    this is not merely a count of duplicate rows after the first.
    """
    values = df.select(_value(df, column).alias("__value"))

    groups = (
        values
        .filter(F.col("__value").isNotNull())
        .groupBy("__value")
        .agg(F.count(F.lit(1)).alias("__frequency"))
    )

    metrics = groups.agg(
        F.sum("__frequency").alias("total"),
        F.sum(
            F.when(F.col("__frequency") == 1, 1).otherwise(0)
        ).alias("passed"),
    ).first()

    total = int(metrics["total"] or 0)
    passed = int(metrics["passed"] or 0)

    _record(
        results,
        column,
        "unique",
        _rate(total, passed),
        {
            "total": total,
            "passed": passed,
            "failed": total - passed,
        },
        "Uniqueness",
    )


def expect_column_values_to_be_in_set(
    df, results, column, allowed_values
):
    allowed, valid = _membership(
        _value(df, column),
        allowed_values,
    )

    _record_condition(
        df,
        results,
        column,
        "in allowed set",
        valid,
        "Validity",
        {"allowed_values": allowed},
    )


def expect_column_values_to_match_regex(
    df, results, column, pattern
):
    """
    Exclude null, empty, and whitespace-only values.

    Return success_rate=None when no eligible values exist.
    """
    matches = _regex_matcher(pattern)

    # Python str.strip preserves the original whitespace semantics.
    @F.udf(returnType=BooleanType())
    def is_eligible(value):
        return value is not None and str(value).strip() != ""

    values = df.select(_value(df, column).alias("__value"))
    value = F.col("__value")
    eligible = is_eligible(value)

    metrics = values.agg(
        F.count(F.lit(1)).alias("all_rows"),
        F.sum(
            F.when(eligible, 1).otherwise(0)
        ).alias("total"),
        F.sum(
            F.when(eligible & matches(value), 1).otherwise(0)
        ).alias("passed"),
    ).first()

    total = int(metrics["total"] or 0)
    passed = int(metrics["passed"] or 0)
    excluded = int(metrics["all_rows"]) - total

    _record(
        results,
        column,
        "matches regex",
        _rate(total, passed) if total else None,
        {
            "total": total,
            "excluded": excluded,
            "passed": passed,
            "failed": total - passed,
            "pattern": pattern,
        },
        "Validity",
    )


def expect_column_values_to_be_in_range(
    df, results, column, min_val, max_val
):
    value = _value(df, column)

    _record_condition(
        df,
        results,
        column,
        f"in range {min_val}-{max_val}",
        value.isNotNull() & value.between(min_val, max_val),
        "Validity",
        {"range": (min_val, max_val)},
    )


def expect_column_values_to_be_in_date_range(
    df, results, column, min_date, max_date
):
    """
    Exclude missing/unparseable dates from the denominator,
    matching the original function.
    """
    bounds = _validate_timestamp_literals(
        df.sparkSession,
        min_date=min_date,
        max_date=max_date,
    )

    dates = df.select(_date_value(df, column).alias("__date"))
    eligible = dates.filter(F.col("__date").isNotNull())

    lower = F.try_to_timestamp(F.lit(bounds["min_date"]))
    upper = F.try_to_timestamp(F.lit(bounds["max_date"]))

    _record_condition(
        eligible,
        results,
        column,
        "in date range",
        F.col("__date").between(lower, upper),
        "Validity",
        {"range": (min_date, max_date)},
    )


def expect_column_values_to_be_recent(
    df, results, column, max_age_days, reference_date=None
):
    """
    Missing/unparseable dates and dates older than the cutoff fail.

    Future dates pass, preserving the original behavior.
    """
    if (
        not isinstance(max_age_days, int)
        or isinstance(max_age_days, bool)
        or max_age_days < 0
    ):
        raise ValueError(
            "max_age_days must be a non-negative integer."
        )

    reference = (
        reference_date
        if reference_date is not None
        else datetime.now(timezone.utc)
    )

    reference_text = _validate_timestamp_literals(
        df.sparkSession,
        reference_date=reference,
    )["reference_date"]

    ref = F.try_to_timestamp(F.lit(reference_text))
    cutoff = ref - F.expr(f"INTERVAL {max_age_days} DAYS")
    dates = _date_value(df, column)

    _record_condition(
        df,
        results,
        column,
        f"recent within {max_age_days} days",
        dates.isNotNull() & (dates >= cutoff),
        "Timeliness",
        {
            "max_age_days": max_age_days,
            "reference_date": reference_text,
        },
    )


def expect_column_values_to_match_reference(
    df, results, column, reference_series_or_set
):
    """
    Check reference membership.

    Supported reference inputs:
    - A local iterable such as a list, tuple, or set
    - A single-column PySpark DataFrame

    The legacy parameter name is preserved for caller compatibility.
    """
    reference = reference_series_or_set

    if isinstance(reference, DataFrame):
        if len(reference.columns) != 1:
            raise ValueError(
                "A reference DataFrame must contain exactly one column. "
                "Select the reference column before passing it."
            )

        reference_column = reference.columns[0]

        allowed = (
            reference
            .select(
                _value(reference, reference_column).alias("__reference")
            )
            .filter(F.col("__reference").isNotNull())
            .distinct()
        )

        source = df.select(_value(df, column).alias("__value"))

        # A semi join avoids multiplying source rows when reference
        # values are duplicated.
        matched = source.join(
            allowed,
            source["__value"] == allowed["__reference"],
            "left_semi",
        )

        total = source.count()
        passed = matched.count()
        reference_count = allowed.count()

        _record(
            results,
            column,
            "match reference",
            _rate(total, passed),
            {
                "total": total,
                "passed": passed,
                "failed": total - passed,
                "reference_count": reference_count,
            },
            "Accuracy",
        )
        return

    # Retain local set-style deduplication.
    allowed = set(reference)
    _, valid = _membership(_value(df, column), allowed)

    _record_condition(
        df,
        results,
        column,
        "match reference",
        valid,
        "Accuracy",
        {"reference_count": len(allowed)},
    )


# -------- Multi-column expectations --------

def expect_columns_values_to_not_be_null(df, results, columns):
    """A row passes only when every specified column is non-null."""
    columns = _columns(df, columns)

    _record_condition(
        df,
        results,
        ", ".join(columns),
        "all not null",
        _all(
            [_value(df, name).isNotNull() for name in columns]
        ),
        "Completeness",
        {"columns": columns},
    )


def expect_columns_values_to_be_unique(df, results, columns):
    """
    Check uniqueness of complete value combinations.

    Unlike single-column uniqueness, missing-value combinations
    remain included. Every row in a repeated combination fails.
    """
    columns = _columns(df, columns)
    aliases = [f"__value_{i}" for i in range(len(columns))]

    projected = df.select(
        *[
            _value(df, name).alias(alias)
            for name, alias in zip(columns, aliases)
        ]
    )

    groups = projected.groupBy(*aliases).agg(
        F.count(F.lit(1)).alias("__frequency")
    )

    metrics = groups.agg(
        F.sum("__frequency").alias("total"),
        F.sum(
            F.when(F.col("__frequency") == 1, 1).otherwise(0)
        ).alias("passed"),
    ).first()

    total = int(metrics["total"] or 0)
    passed = int(metrics["passed"] or 0)

    _record(
        results,
        ", ".join(columns),
        "unique combination",
        _rate(total, passed),
        {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "columns": columns,
        },
        "Uniqueness",
    )


def expect_columns_values_to_be_in_sets(
    df, results, columns, allowed_values
):
    """
    Check each configured column against its allowed values.

    allowed_values may be a dictionary or a list of collections
    aligned with columns. Unconfigured columns impose no condition.
    """
    columns = _columns(df, columns)

    if isinstance(allowed_values, list):
        if len(allowed_values) != len(columns):
            raise ValueError(
                "Number of allowed value lists must match "
                "number of columns"
            )
        allowed_values_dict = dict(zip(columns, allowed_values))
    else:
        allowed_values_dict = dict(allowed_values)

    conditions = []

    for name in columns:
        if name in allowed_values_dict:
            allowed, valid = _membership(
                _value(df, name),
                allowed_values_dict[name],
            )
            allowed_values_dict[name] = allowed
            conditions.append(valid)

    _record_condition(
        df,
        results,
        ", ".join(columns),
        "all in allowed sets",
        _all(conditions),
        "Validity",
        {
            "columns": columns,
            "allowed_values": allowed_values_dict,
        },
    )


def expect_columns_values_to_match_patterns(
    df, results, columns, patterns_dict
):
    """
    Check configured patterns with Python re.match semantics.

    Unlike the single-column regex expectation, missing values fail
    and blank strings are evaluated against their patterns.
    """
    columns = _columns(df, columns)
    conditions = []

    for name in columns:
        if name in patterns_dict:
            matches = _regex_matcher(patterns_dict[name])
            conditions.append(matches(_value(df, name)))

    _record_condition(
        df,
        results,
        ", ".join(columns),
        "all match patterns",
        _all(conditions),
        "Validity",
        {
            "columns": columns,
            "patterns": patterns_dict,
        },
    )


def expect_columns_values_to_be_in_ranges(
    df, results, columns, ranges_dict
):
    """A row passes all configured inclusive range checks."""
    columns = _columns(df, columns)
    conditions = []

    for name in columns:
        if name in ranges_dict:
            min_val, max_val = ranges_dict[name]
            value = _value(df, name)

            conditions.append(
                value.isNotNull()
                & value.between(min_val, max_val)
            )

    _record_condition(
        df,
        results,
        ", ".join(columns),
        "all in ranges",
        _all(conditions),
        "Validity",
        {
            "columns": columns,
            "ranges": ranges_dict,
        },
    )
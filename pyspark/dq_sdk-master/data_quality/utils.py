"""
Shared utilities for the data_quality package.

Includes:
- Column-list normalization
- Python Levenshtein distance and similarity
- Spark column classification
- Completeness, uniqueness, and consistency scoring
- Critical-element detection

Profiling helpers accept a single-column PySpark DataFrame.

Dataset counts, distinct counts, and numeric outlier calculations
use distributed Spark operations. Text heuristics collect only a
bounded sample, preserving the original sample-based approach.
"""

import re

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    ByteType,
    DateType,
    DecimalType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    NumericType,
    ShortType,
    StringType,
    TimestampType,
    TimestampNTZType,
)


# -------- Column normalization --------

def normalize_columns(columns):
    """Normalize a string, list, or tuple to a list."""
    if isinstance(columns, str):
        return [columns]

    if isinstance(columns, (list, tuple)):
        return list(columns)

    raise ValueError("Columns must be a string, list, or tuple")


# -------- Levenshtein helpers --------

def levenshtein_distance(s1, s2):
    """Calculate Levenshtein distance between two values as strings."""
    s1, s2 = str(s1), str(s2)

    if len(s1) < len(s2):
        s1, s2 = s2, s1

    if not s2:
        return len(s1)

    previous_row = list(range(len(s2) + 1))

    for i, c1 in enumerate(s1):
        current_row = [i + 1]

        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)

            current_row.append(
                min(insertions, deletions, substitutions)
            )

        previous_row = current_row

    return previous_row[-1]


def levenshtein_ratio(s1, s2):
    """Calculate normalized Levenshtein similarity from 0 to 1."""
    s1, s2 = str(s1), str(s2)

    distance = levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))

    return (
        (max_len - distance) / max_len
        if max_len > 0
        else 1.0
    )


# -------- Internal Spark helpers --------

def _column(name):
    """Reference a literal column name, including dots and backticks."""
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def _single_column(col_data):
    """
    Validate and normalize a single-column Spark DataFrame.

    Return:
        normalized_df, original_column_name, original_data_type

    The normalized DataFrame has one internal column: "__value".
    Floating-point NaN is normalized to null.
    """
    if not isinstance(col_data, DataFrame):
        raise TypeError(
            "Expected a single-column PySpark DataFrame. "
            "Pass df.select(...), not a pandas Series or Spark Column."
        )

    if len(col_data.columns) != 1:
        raise ValueError(
            "Expected a PySpark DataFrame containing exactly one column."
        )

    field = col_data.schema.fields[0]
    value = _column(field.name)

    if isinstance(field.dataType, (FloatType, DoubleType)):
        value = F.when(
            F.isnan(value),
            F.lit(None),
        ).otherwise(value)

    normalized = col_data.select(value.alias("__value"))

    return normalized, field.name, field.dataType


def _profile_counts(normalized):
    """Return total, non-null, and distinct non-null counts."""
    metrics = normalized.agg(
        F.count(F.lit(1)).alias("total"),
        F.count("__value").alias("non_null"),
        F.countDistinct("__value").alias("distinct"),
    ).first()

    return (
        int(metrics["total"]),
        int(metrics["non_null"]),
        int(metrics["distinct"]),
    )


def _sample_non_null(normalized, limit):
    """Collect at most limit non-null values, not the full dataset."""
    rows = (
        normalized
        .filter(F.col("__value").isNotNull())
        .limit(limit)
        .collect()
    )

    return [row["__value"] for row in rows]


def _text_consistency(sample, column_name):
    """Apply the original Python text-consistency heuristics."""
    if not sample:
        return 0.0

    issues_count = 0.0
    total_checks = len(sample)

    type_counts = {}

    for item in sample:
        item_type = type(item).__name__
        type_counts[item_type] = type_counts.get(item_type, 0) + 1

    if len(type_counts) > 1:
        majority_type = max(type_counts, key=type_counts.get)

        minority_types = sum(
            count
            for type_name, count in type_counts.items()
            if type_name != majority_type
        )

        if minority_types / total_checks > 0.1:
            issues_count += minority_types

    check_email = (
        "email" in str(column_name).lower()
        or any("@" in str(value) for value in sample[:5])
    )

    if check_email:
        email_pattern = re.compile(
            r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
        )

        for value in sample:
            text = str(value)

            # Preserve the original rule: only values containing "@"
            # are tested against the email pattern.
            if "@" in text and not email_pattern.match(text):
                issues_count += 1

    if total_checks > 5:
        string_lengths = [len(str(value)) for value in sample]
        mean_length = sum(string_lengths) / total_checks

        for length in string_lengths:
            if (
                mean_length > 5
                and abs(length - mean_length) > mean_length * 0.5
            ):
                issues_count += 0.5

    case_patterns = {
        "upper": 0,
        "lower": 0,
        "title": 0,
        "mixed": 0,
    }

    for value in sample:
        text = str(value)

        if text.isalpha():
            if text.isupper():
                case_patterns["upper"] += 1
            elif text.islower():
                case_patterns["lower"] += 1
            elif text.istitle():
                case_patterns["title"] += 1
            else:
                case_patterns["mixed"] += 1

    total_alpha = sum(case_patterns.values())

    if total_alpha > 5:
        patterns_used = sum(
            1 for count in case_patterns.values() if count > 0
        )

        if patterns_used > 2:
            issues_count += total_alpha * 0.1

    return max(
        0.0,
        100.0 - issues_count / total_checks * 100.0,
    )
    
def report_safe_value(value):
    """
    Replace live Spark DataFrames with descriptive metadata.

    This does not collect rows or execute a count.
    """
    if isinstance(value, DataFrame):
        return {
            "storage": "spark_dataframe",
            "columns": list(value.columns),
            "note": (
                "Row-level data is available through the similarity "
                "detail helper on the original checker results."
            ),
        }

    if isinstance(value, dict):
        return {
            key: report_safe_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [report_safe_value(item) for item in value]

    return value

# -------- Data type classification --------

def classify_data_type(col_data):
    """
    Classify a single-column Spark DataFrame.

    String columns retain the original Boolean-string heuristic,
    based on up to 100 non-null values.
    """
    normalized, _, data_type = _single_column(col_data)

    if isinstance(
        data_type,
        (DateType, TimestampType, TimestampNTZType),
    ):
        return "Date/Time"

    if isinstance(data_type, BooleanType):
        return "Boolean"

    if isinstance(
        data_type,
        (ByteType, ShortType, IntegerType, LongType),
    ):
        return "Integer"

    if isinstance(data_type, (FloatType, DoubleType, DecimalType)):
        return "Decimal"

    if isinstance(data_type, NumericType):
        return "Numeric"

    if isinstance(data_type, StringType):
        sample = _sample_non_null(normalized, 100)

        if sample and all(
            str(value).lower() in {"true", "false", "1", "0"}
            for value in sample
        ):
            return "Boolean"

        return "Text/String"

    # Spark has no direct equivalent of pandas categorical dtype.
    # For complex or other Spark types, expose the schema type.
    return data_type.simpleString().title()


# -------- Quality scoring --------

def calculate_quality_scores(col_data):
    """
    Calculate completeness, uniqueness, and consistency scores.

    Completeness:
        non-null count / total row count * 100

    Uniqueness:
        distinct non-null count / total row count * 100

    Consistency:
        - No non-null values: 0
        - String: original heuristics over at most 200 values
        - Numeric with >2 non-null values: IQR outlier penalty,
          with a minimum score of 70
        - Numeric with <=2 non-null values: 100
        - Other types: 95

    Uniqueness here intentionally differs from the uniqueness
    expectation, which counts rows whose values occur only once.
    """
    normalized, column_name, data_type = _single_column(col_data)

    total_count, non_null_count, distinct_count = _profile_counts(
        normalized
    )

    completeness = (
        non_null_count / total_count * 100.0
        if total_count
        else 0.0
    )
    uniqueness = (
        distinct_count / total_count * 100.0
        if total_count
        else 0.0
    )

    consistency = 100.0

    if non_null_count == 0:
        consistency = 0.0

    elif isinstance(data_type, StringType):
        sample = _sample_non_null(normalized, 200)
        consistency = _text_consistency(sample, column_name)

    elif isinstance(data_type, NumericType):
        if non_null_count > 2:
            value = F.col("__value")

            quartiles = normalized.agg(
                F.percentile(
                    value,
                    [0.25, 0.75],
                ).alias("quartiles")
            ).first()["quartiles"]

            q1, q3 = quartiles

            if q1 is None or q3 is None:
                consistency = 95.0
            else:
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr

                outlier_count = normalized.filter(
                    (value < F.lit(lower_bound))
                    | (value > F.lit(upper_bound))
                ).count()

                outlier_percentage = (
                    outlier_count / non_null_count * 100.0
                )

                consistency = max(
                    70.0,
                    100.0 - outlier_percentage * 2.0,
                )

    else:
        consistency = 95.0

    return {
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "consistency": round(consistency, 1),
    }


# -------- Critical-element detection --------

def is_critical_data_element(
    column_name,
    col_data,
    user_specified_critical_columns,
):
    """
    Determine whether a column is a critical data element.

    A non-empty user-specified list overrides automatic detection.
    Otherwise preserve the original completeness/density conditions.
    """
    if user_specified_critical_columns:
        return column_name in user_specified_critical_columns

    normalized, _, _ = _single_column(col_data)

    metrics = normalized.agg(
        F.count(F.lit(1)).alias("total"),
        F.count("__value").alias("non_null"),
    ).first()

    total_count = int(metrics["total"])
    non_null_count = int(metrics["non_null"])
    null_count = total_count - non_null_count

    completeness = (
        non_null_count / total_count * 100.0
        if total_count
        else 0.0
    )
    data_density = (
        non_null_count / total_count
        if total_count
        else 0.0
    )

    return (
        completeness >= 80
        and data_density >= 0.7
        and null_count < total_count * 0.5
    )
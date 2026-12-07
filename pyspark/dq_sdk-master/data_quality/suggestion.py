"""
Auto-generation of validation suggestions for PySpark DataFrames.

Dataset profiling uses distributed Spark aggregations.
Regex inference uses bounded non-null samples.

Public suggestion dictionaries retain the existing structure:
    column, method, params, confidence, reason, dimension

Requires Spark 3.5+.
"""

import math
import re
from typing import Dict, List, Optional, Any

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    FloatType,
    NumericType,
    StringType,
    TimestampType,
    TimestampNTZType,
)


DEFAULT_OPTIONS = {
    "null_rate_threshold": 0.05,
    "uniqueness_threshold": 0.95,
    "categorical_max_distinct": 20,
    "categorical_coverage_threshold": 0.8,
    "use_percentiles_for_ranges": False,
    "range_padding_factor": 0.1,
    "pattern_detection_enabled": True,
    "pattern_match_threshold": 0.8,
    "min_samples_for_suggestion": 3,
    "timeliness_max_age_days": 365,
}


# -------- Internal profiling helpers --------

def _column(name):
    """Reference a literal column name, including dots and backticks."""
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def _normalized_column(df, column):
    """Return a one-column DataFrame with NaN normalized to null."""
    value = _column(column)
    data_type = df.schema[column].dataType

    if isinstance(data_type, (FloatType, DoubleType)):
        value = F.when(
            F.isnan(value),
            F.lit(None),
        ).otherwise(value)

    return df.select(value.alias("__value"))


def _sample_values(values, limit=1000):
    """
    Obtain a bounded non-null sample.

    Accept either a single-column Spark DataFrame or an already
    collected local sample, allowing detectors to reuse one sample.
    """
    if isinstance(values, DataFrame):
        if len(values.columns) != 1:
            raise ValueError(
                "Pattern detection requires a single-column DataFrame."
            )

        name = values.columns[0]
        normalized = _normalized_column(values, name)

        rows = (
            normalized
            .filter(F.col("__value").isNotNull())
            .limit(limit)
            .collect()
        )
        return [row["__value"] for row in rows]

    return [
        value for value in values if value is not None
    ][:limit]


def _merged_options(options):
    """Merge and validate supported numeric options."""
    opts = {**DEFAULT_OPTIONS, **(options or {})}

    for name in (
        "null_rate_threshold",
        "uniqueness_threshold",
        "categorical_coverage_threshold",
        "pattern_match_threshold",
    ):
        value = opts[name]

        if isinstance(value, bool):
            raise ValueError(f"{name} must be between 0 and 1.")

        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{name} must be between 0 and 1."
            ) from exc

        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")

        opts[name] = value

    for name, minimum in (
        ("categorical_max_distinct", 0),
        ("min_samples_for_suggestion", 1),
        ("timeliness_max_age_days", 0),
    ):
        value = opts[name]

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
        ):
            raise ValueError(
                f"{name} must be an integer >= {minimum}."
            )

    padding = opts["range_padding_factor"]

    if isinstance(padding, bool):
        raise ValueError(
            "range_padding_factor must be finite and non-negative."
        )

    try:
        padding = float(padding)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "range_padding_factor must be finite and non-negative."
        ) from exc

    if not math.isfinite(padding) or padding < 0:
        raise ValueError(
            "range_padding_factor must be finite and non-negative."
        )

    opts["range_padding_factor"] = padding
    return opts


def _suggestion(column, method, params, confidence, reason, dimension):
    return {
        "column": column,
        "method": method,
        "params": params,
        "confidence": confidence,
        "reason": reason,
        "dimension": dimension,
    }


# -------- Pattern detection --------

def _matching_pattern(sample, pattern, threshold):
    if not sample:
        return None

    compiled = re.compile(pattern)
    matches = sum(
        1 for value in sample if compiled.match(str(value))
    )

    return pattern if matches / len(sample) >= threshold else None


def _detect_email_pattern(
    values,
    pattern_match_threshold: float = 0.8,
) -> Optional[str]:
    sample = _sample_values(values, 1000)

    return _matching_pattern(
        sample,
        r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
        pattern_match_threshold,
    )


def _detect_uuid_pattern(
    values,
    pattern_match_threshold: float = 0.8,
) -> Optional[str]:
    sample = _sample_values(values, 1000)

    # Retain case-insensitivity when the suggestion is later applied.
    return _matching_pattern(
        sample,
        r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
        r"[0-9a-f]{4}-[0-9a-f]{12}$",
        pattern_match_threshold,
    )


def _detect_phone_pattern(
    values,
    pattern_match_threshold: float = 0.8,
) -> Optional[str]:
    sample = _sample_values(values, 1000)

    phone_patterns = [
        r"^\+?1?[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$",
        r"^\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}$",
    ]

    for pattern in phone_patterns:
        detected = _matching_pattern(
            sample,
            pattern,
            pattern_match_threshold,
        )
        if detected:
            return detected

    return None


def _detect_custom_id_pattern(
    values,
    pattern_match_threshold: float = 0.8,
) -> Optional[str]:
    """Infer prefix-number or prefix-alphanumeric patterns."""
    sample = _sample_values(values, 100)

    if len(sample) < 3:
        return None

    string_values = [str(value) for value in sample]
    examples = string_values[:10]
    prefix_pattern = None

    if all("-" in value or "_" in value for value in examples):
        parts_list = [
            re.split(r"[-_]", value, maxsplit=1)
            for value in examples
        ]

        if all(len(parts) == 2 for parts in parts_list):
            prefixes = [parts[0] for parts in parts_list]
            suffixes = [parts[1] for parts in parts_list]

            if len(set(prefixes)) == 1:
                prefix = re.escape(prefixes[0])

                if all(re.match(r"^\d+$", value) for value in suffixes):
                    prefix_pattern = prefix + r"[-_]\d+"

                elif (
                    all(
                        len(value) == len(suffixes[0])
                        for value in suffixes
                    )
                    and all(
                        re.match(r"^[A-Z0-9]+$", value.upper())
                        for value in suffixes
                    )
                ):
                    prefix_pattern = prefix + r"[-_][A-Z0-9]+"

    if prefix_pattern:
        return _matching_pattern(
            string_values,
            f"(?i)^{prefix_pattern}$",
            pattern_match_threshold,
        )

    return None


def _detect_regex_pattern(
    values,
    options: Dict[str, Any],
) -> Optional[str]:
    """Try email, UUID, phone, then custom-ID detection."""
    if not options.get("pattern_detection_enabled", True):
        return None

    threshold = options.get(
        "pattern_match_threshold",
        DEFAULT_OPTIONS["pattern_match_threshold"],
    )

    # Collect once, then reuse the same bounded sample.
    sample = _sample_values(values, 1000)

    for detector in (
        _detect_email_pattern,
        _detect_uuid_pattern,
        _detect_phone_pattern,
        _detect_custom_id_pattern,
    ):
        pattern = detector(sample, threshold)
        if pattern:
            return pattern

    return None


# -------- Column analysis --------

def analyze_column_for_suggestions(
    df: DataFrame,
    column: str,
    options: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Analyze one column and return suggested validations."""
    if df is None:
        return []

    if not isinstance(df, DataFrame):
        raise TypeError("df must be a PySpark DataFrame.")

    if column not in df.columns:
        return []

    opts = _merged_options(options)
    data_type = df.schema[column].dataType
    values = _normalized_column(df, column)
    value = F.col("__value")

    profile = values.agg(
        F.count(F.lit(1)).alias("total"),
        F.count(value).alias("non_null"),
        F.countDistinct(value).alias("distinct"),
    ).first()

    total_count = int(profile["total"])
    non_null_count = int(profile["non_null"])
    distinct_count = int(profile["distinct"])

    if non_null_count < opts["min_samples_for_suggestion"]:
        return []

    # Preserve the original use of rounded utility-score percentages,
    # without calculating the unused consistency score.
    completeness = round(
        non_null_count / total_count * 100.0,
        1,
    )
    uniqueness = round(
        distinct_count / total_count * 100.0,
        1,
    )

    null_rate = 1.0 - completeness / 100.0
    uniqueness_rate = uniqueness / 100.0
    suggestions = []

    # 1. Completeness
    if null_rate < opts["null_rate_threshold"]:
        suggestions.append(
            _suggestion(
                column,
                "expect_column_values_to_not_be_null",
                {},
                1.0 - null_rate,
                f"Null rate is only {null_rate * 100:.1f}%",
                "Completeness",
            )
        )

    # 2. Uniqueness
    if uniqueness_rate >= opts["uniqueness_threshold"]:
        suggestions.append(
            _suggestion(
                column,
                "expect_column_values_to_be_unique",
                {},
                uniqueness_rate,
                f"Uniqueness is {uniqueness_rate * 100:.1f}%",
                "Uniqueness",
            )
        )

    # 3. String validity
    # Use the actual Spark schema so Boolean-like strings remain eligible.
    if isinstance(data_type, StringType):
        if distinct_count <= opts["categorical_max_distinct"]:
            frequencies = (
                values
                .filter(value.isNotNull())
                .groupBy("__value")
                .agg(F.count(F.lit(1)).alias("__frequency"))
                .orderBy(
                    F.col("__frequency").desc(),
                    F.col("__value").asc(),
                )
                .limit(opts["categorical_max_distinct"])
                .collect()
            )

            covered_count = sum(
                int(row["__frequency"])
                for row in frequencies
            )
            coverage = covered_count / non_null_count

            if coverage >= opts["categorical_coverage_threshold"]:
                allowed_values = [
                    row["__value"] for row in frequencies
                ]

                suggestions.append(
                    _suggestion(
                        column,
                        "expect_column_values_to_be_in_set",
                        {"allowed_values": allowed_values},
                        min(coverage, 0.95),
                        (
                            f"Low cardinality ({distinct_count} "
                            f"distinct values) with "
                            f"{coverage * 100:.1f}% coverage"
                        ),
                        "Validity",
                    )
                )

        pattern = _detect_regex_pattern(values, opts)

        if pattern:
            suggestions.append(
                _suggestion(
                    column,
                    "expect_column_values_to_match_regex",
                    {"pattern": pattern},
                    0.85,
                    (
                        "Detected pattern matching at least "
                        f"{opts['pattern_match_threshold'] * 100:.0f}% "
                        "of sampled non-null values"
                    ),
                    "Validity",
                )
            )

    # 4. Numeric ranges
    elif isinstance(data_type, NumericType):
        expressions = [
            F.min(value).alias("minimum"),
            F.max(value).alias("maximum"),
        ]

        if opts["use_percentiles_for_ranges"]:
            expressions.append(
                F.percentile(value, [0.01, 0.99]).alias("percentiles")
            )

        numeric = values.agg(*expressions).first()

        min_val = float(numeric["minimum"])
        max_val = float(numeric["maximum"])

        if opts["use_percentiles_for_ranges"]:
            lower, upper = map(float, numeric["percentiles"])
        else:
            lower, upper = min_val, max_val

        # Infinite bounds cannot produce useful inferred ranges.
        if all(
            math.isfinite(number)
            for number in (min_val, max_val, lower, upper)
        ):
            range_val = upper - lower
            padding = range_val * opts["range_padding_factor"]
            suggested_min = lower - padding
            suggested_max = upper + padding
            max_abs_val = max(abs(min_val), abs(max_val), 1.0)

            range_ratio = (
                suggested_max - suggested_min
            ) / max_abs_val

            if (
                all(
                    math.isfinite(number)
                    for number in (
                        range_val,
                        suggested_min,
                        suggested_max,
                        range_ratio,
                    )
                )
                and range_val > 0
                and (range_ratio < 10 or range_val < 100)
            ):
                suggestions.append(
                    _suggestion(
                        column,
                        "expect_column_values_to_be_in_range",
                        {
                            "min_val": suggested_min,
                            "max_val": suggested_max,
                        },
                        0.8,
                        (
                            f"Observed range: "
                            f"{min_val:.2f} to {max_val:.2f}"
                        ),
                        "Validity",
                    )
                )

    # 5. Date/timestamp validity and timeliness
    elif isinstance(
        data_type,
        (DateType, TimestampType, TimestampNTZType),
    ):
        # Cast explicitly to timestamp for comparable elapsed-time
        # calculations and offset-bearing timestamp bounds.
        dates = values.select(
            value.cast("timestamp").alias("__date")
        )

        bounds = dates.agg(
            F.min("__date").alias("__minimum"),
            F.max("__date").alias("__maximum"),
        )

        if isinstance(data_type, DateType):
            output_format = "yyyy-MM-dd"
        else:
            output_format = "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXX"

        date_profile = bounds.select(
            F.date_format(
                "__minimum",
                output_format,
            ).alias("minimum"),
            F.date_format(
                "__maximum",
                output_format,
            ).alias("maximum"),
            F.floor(
                (
                    F.current_timestamp().cast("double")
                    - F.col("__maximum").cast("double")
                ) / F.lit(86400.0)
            ).cast("long").alias("days_old"),
        ).first()

        min_date = date_profile["minimum"]
        max_date = date_profile["maximum"]

        if min_date is not None and max_date is not None:
            suggestions.append(
                _suggestion(
                    column,
                    "expect_column_values_to_be_in_date_range",
                    {
                        "min_date": min_date,
                        "max_date": max_date,
                    },
                    0.85,
                    f"Observed date range: {min_date} to {max_date}",
                    "Validity",
                )
            )

            days_old = int(date_profile["days_old"])

            if days_old < opts["timeliness_max_age_days"]:
                suggestions.append(
                    _suggestion(
                        column,
                        "expect_column_values_to_be_recent",
                        {
                            "max_age_days": (
                                opts["timeliness_max_age_days"]
                            ),
                            "reference_date": None,
                        },
                        0.75,
                        f"Most recent date is {days_old} days old",
                        "Timeliness",
                    )
                )

    return suggestions


# -------- Dataset-level generation --------

def generate_suggestions(
    df: DataFrame,
    columns: Optional[List[str]] = None,
    options: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Generate suggestions for requested columns, or all columns."""
    if df is None:
        return []

    if not isinstance(df, DataFrame):
        raise TypeError("df must be a PySpark DataFrame.")

    if len(df.columns) != len(set(df.columns)):
        raise ValueError(
            "Suggestion generation requires unique column names."
        )

    opts = _merged_options(options)
    selected_columns = list(df.columns) if columns is None else columns

    all_suggestions = []

    # Empty datasets naturally produce no suggestions because each
    # column has insufficient non-null samples.
    for column in selected_columns:
        if column in df.columns:
            all_suggestions.extend(
                analyze_column_for_suggestions(
                    df,
                    column,
                    opts,
                )
            )

    return all_suggestions


# -------- Rule conversion --------

def suggestions_to_json(
    suggestions: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Convert suggestions into a rules dictionary compatible with
    DataQualityChecker.run_rules_from_json().

    Returns a dictionary, not a serialized JSON string.
    """
    json_rules = {}

    for suggestion in suggestions:
        method = suggestion["method"]
        params = suggestion["params"].copy()
        params["column"] = suggestion["column"]

        json_rules.setdefault(method, []).append(params)

    return json_rules
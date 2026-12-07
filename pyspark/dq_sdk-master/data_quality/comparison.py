"""
Cross-dataset comparison:
- Join quality
- Reconciliation: exact match rates and optional similarity
- Same-rules report comparison

Validation functions append dictionaries to a Python results list.
Dataset operations use PySpark.
"""

from functools import reduce
from math import sqrt
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from pyspark.sql import DataFrame, Column
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, FloatType

from data_quality.utils import normalize_columns, levenshtein_ratio


KeyColumns = Union[str, List[str]]


# -------- Internal helpers --------

def _column(name: str) -> Column:
    """Reference a literal column name, including dots and backticks."""
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def _normalized_value(df: DataFrame, name: str) -> Column:
    """Treat floating-point NaN as missing, consistent with pandas."""
    value = _column(name)

    if isinstance(df.schema[name].dataType, (FloatType, DoubleType)):
        return F.when(F.isnan(value), F.lit(None)).otherwise(value)

    return value


def _validate_columns(
    df_left: DataFrame,
    df_right: DataFrame,
    columns: List[str],
) -> None:
    for name in columns:
        if name not in df_left.columns or name not in df_right.columns:
            raise ValueError(
                f"Column {name!r} missing in one or both DataFrames"
            )


def _key_columns(
    df_left: DataFrame,
    df_right: DataFrame,
    key_column: KeyColumns,
) -> List[str]:
    keys = list(normalize_columns(key_column))

    if not keys:
        raise ValueError("At least one key column is required.")

    if len(keys) != len(set(keys)):
        raise ValueError("Key columns must not contain duplicates.")

    _validate_columns(df_left, df_right, keys)
    return keys


def _key_set(df: DataFrame, key_column: KeyColumns) -> DataFrame:
    """
    Return distributed distinct keys, excluding incomplete keys.

    Unlike the pandas implementation, this returns a Spark DataFrame,
    not a Python set.
    """
    keys = list(normalize_columns(key_column))

    if not keys:
        raise ValueError("At least one key column is required.")

    projected = df.select(
        *[_normalized_value(df, key).alias(key) for key in keys]
    )

    valid_key = reduce(
        lambda left, right: left & right,
        [_column(key).isNotNull() for key in keys],
    )

    return projected.filter(valid_key).distinct()


def _joined_values(
    df_left: DataFrame,
    df_right: DataFrame,
    keys: List[str],
    columns: List[str],
) -> DataFrame:
    """
    Join projected values using collision-free internal column names.

    Null-safe joins preserve pandas-style matching of missing key values.
    Duplicate keys retain many-to-many join behavior.
    """
    left = df_left.select(
        *[
            _normalized_value(df_left, key).alias(f"__key_{i}")
            for i, key in enumerate(keys)
        ],
        *[
            _normalized_value(df_left, name).alias(f"__left_{i}")
            for i, name in enumerate(columns)
        ],
    ).alias("l")

    right = df_right.select(
        *[
            _normalized_value(df_right, key).alias(f"__key_{i}")
            for i, key in enumerate(keys)
        ],
        *[
            _normalized_value(df_right, name).alias(f"__right_{i}")
            for i, name in enumerate(columns)
        ],
    ).alias("r")

    condition = reduce(
        lambda first, second: first & second,
        [
            left[f"__key_{i}"].eqNullSafe(right[f"__key_{i}"])
            for i in range(len(keys))
        ],
    )

    return left.join(right, condition, "inner").select(
        *[
            left[f"__key_{i}"].alias(f"__key_{i}")
            for i in range(len(keys))
        ],
        *[
            left[f"__left_{i}"].alias(f"__left_{i}")
            for i in range(len(columns))
        ],
        *[
            right[f"__right_{i}"].alias(f"__right_{i}")
            for i in range(len(columns))
        ],
    )


def _similarity_ratio(left: str, right: str) -> float:
    """Preserve the existing utility's similarity definition."""
    return float(levenshtein_ratio(left, right))


_similarity_udf = F.udf(_similarity_ratio, DoubleType())


# -------- Candidate-key suggestion --------

def suggest_key_columns(
    df_left: DataFrame,
    df_right: DataFrame,
    *,
    min_uniqueness: float = 0.9,
    max_null_rate: float = 0.1,
    max_candidates: int = 3,
) -> List[str]:
    """
    Suggest shared columns that are plausible individual keys.

    Both datasets must satisfy:
    - null rate <= max_null_rate
    - distinct non-null values / non-null rows >= min_uniqueness

    Rank candidates by the geometric mean of their uniqueness ratios.
    """
    if max_candidates <= 0:
        return []

    shared_columns = [
        name for name in df_left.columns if name in df_right.columns
    ]

    if not shared_columns:
        return []

    def profile(df: DataFrame) -> Dict[str, Any]:
        expressions = [F.count(F.lit(1)).alias("__total")]

        for i, name in enumerate(shared_columns):
            value = _normalized_value(df, name)
            expressions.extend(
                [
                    F.count(value).alias(f"__non_null_{i}"),
                    F.countDistinct(value).alias(f"__distinct_{i}"),
                ]
            )

        return df.agg(*expressions).first().asDict()

    left_profile = profile(df_left)
    right_profile = profile(df_right)

    left_total = left_profile["__total"]
    right_total = right_profile["__total"]

    candidates = []

    for i, name in enumerate(shared_columns):
        left_non_null = left_profile[f"__non_null_{i}"]
        right_non_null = right_profile[f"__non_null_{i}"]

        if not left_non_null or not right_non_null:
            continue

        left_null_rate = 1.0 - left_non_null / left_total
        right_null_rate = 1.0 - right_non_null / right_total

        if (
            left_null_rate > max_null_rate
            or right_null_rate > max_null_rate
        ):
            continue

        left_uniqueness = (
            left_profile[f"__distinct_{i}"] / left_non_null
        )
        right_uniqueness = (
            right_profile[f"__distinct_{i}"] / right_non_null
        )

        if (
            left_uniqueness < min_uniqueness
            or right_uniqueness < min_uniqueness
        ):
            continue

        score = sqrt(left_uniqueness * right_uniqueness)
        candidates.append((name, score))

    candidates.sort(key=lambda item: item[1], reverse=True)
    return [name for name, _ in candidates[:max_candidates]]


# -------- Reconciliation --------

def reconcile_with_auto_key(
    df_left: DataFrame,
    df_right: DataFrame,
    results: List[Dict[str, Any]],
    *,
    columns_to_compare=None,
    include_similarity: bool = False,
    similarity_threshold: float = 0.8,
    right_name: str = "B",
    min_uniqueness: float = 0.9,
    max_null_rate: float = 0.1,
) -> dict:
    """Select a candidate key and delegate to reconcile_on_key."""
    candidates = suggest_key_columns(
        df_left,
        df_right,
        min_uniqueness=min_uniqueness,
        max_null_rate=max_null_rate,
        max_candidates=1,
    )

    if not candidates:
        raise ValueError(
            "Could not infer a key column automatically. "
            "Try passing key_column explicitly to reconcile_on_key, "
            "or relax min_uniqueness / max_null_rate."
        )

    key_column = candidates[0]

    summary = reconcile_on_key(
        df_left,
        df_right,
        key_column=key_column,
        results=results,
        columns_to_compare=columns_to_compare,
        include_similarity=include_similarity,
        similarity_threshold=similarity_threshold,
        right_name=right_name,
    )

    summary["auto_key_column"] = key_column
    return summary


def reconcile_on_key(
    df_left: DataFrame,
    df_right: DataFrame,
    key_column: KeyColumns,
    results: List[Dict[str, Any]],
    columns_to_compare=None,
    include_similarity: bool = False,
    similarity_threshold: float = 0.8,
    right_name: str = "B",
) -> dict:
    """
    Measure distinct-key overlap and reconcile joined field values.

    Join-quality metrics exclude incomplete keys.

    Field reconciliation retains the original pandas-style null-key
    matching and many-to-many behavior for duplicate keys.

    All appended metrics use the Consistency dimension.
    """
    keys = _key_columns(df_left, df_right, key_column)

    # Internal aliases avoid special-character column-name issues.
    left_keys = _key_set(df_left, keys).select(
        *[
            _column(key).alias(f"__key_{i}")
            for i, key in enumerate(keys)
        ]
    )
    right_keys = _key_set(df_right, keys).select(
        *[
            _column(key).alias(f"__key_{i}")
            for i, key in enumerate(keys)
        ]
    )

    join_keys = [f"__key_{i}" for i in range(len(keys))]

    n_left = left_keys.count()
    n_right = right_keys.count()
    n_matched = left_keys.join(
        right_keys,
        on=join_keys,
        how="inner",
    ).count()

    match_rate_left = n_matched / n_left * 100 if n_left else 0
    match_rate_right = n_matched / n_right * 100 if n_right else 0

    join_quality = {
        "matched_pairs": n_matched,
        "only_in_left": n_left - n_matched,
        "only_in_right": n_right - n_matched,
        "left_key_count": n_left,
        "right_key_count": n_right,
        "match_rate_left_pct": round(match_rate_left, 1),
        "match_rate_right_pct": round(match_rate_right, 1),
    }

    success_rate_join = (
        (match_rate_left + match_rate_right) / 2
        if n_left or n_right
        else 0
    )

    results.append(
        {
            "column": ", ".join(keys),
            "rule": "join quality",
            "success_rate": round(success_rate_join, 1),
            "details": join_quality,
            "dimension": "Consistency",
        }
    )

    if n_matched == 0:
        return {
            "join_quality": join_quality,
            "columns_compared": [],
            "overall_match_rate": 0,
        }

    common_non_key = [
        name
        for name in df_left.columns
        if name in df_right.columns and name not in keys
    ]

    if columns_to_compare is None:
        to_compare = common_non_key
    else:
        to_compare = [
            name
            for name in normalize_columns(columns_to_compare)
            if name in common_non_key
        ]

    if not to_compare:
        return {
            "join_quality": join_quality,
            "columns_compared": [],
            "overall_match_rate": 0,
        }

    merged = _joined_values(
        df_left,
        df_right,
        keys,
        to_compare,
    )

    if include_similarity:
        # Add all similarity expressions in one projection.
        merged = merged.select(
            "*",
            *[
                _similarity_udf(
                    F.coalesce(
                        F.col(f"__left_{i}").cast("string"),
                        F.lit(""),
                    ),
                    F.coalesce(
                        F.col(f"__right_{i}").cast("string"),
                        F.lit(""),
                    ),
                ).alias(f"__similarity_{i}")
                for i in range(len(to_compare))
            ],
        )

    expressions = [F.count(F.lit(1)).alias("__total")]

    for i in range(len(to_compare)):
        exact = F.col(f"__left_{i}").eqNullSafe(
            F.col(f"__right_{i}")
        )

        expressions.append(
            F.sum(
                F.when(exact, 1).otherwise(0)
            ).alias(f"__passed_{i}")
        )

        if include_similarity:
            ratio = F.col(f"__similarity_{i}")
            expressions.extend(
                [
                    F.sum(
                        F.when(
                            ratio >= similarity_threshold,
                            1,
                        ).otherwise(0)
                    ).alias(f"__similar_count_{i}"),
                    F.avg(ratio).alias(f"__average_similarity_{i}"),
                ]
            )

    # Retrieve only the single aggregated metrics row.
    metrics = merged.agg(*expressions).first().asDict()
    total_rows = metrics["__total"]
    match_rates = []

    for i, name in enumerate(to_compare):
        passed = int(metrics[f"__passed_{i}"] or 0)
        success_rate = (
            passed / total_rows * 100 if total_rows else 0
        )
        match_rates.append(success_rate)

        results.append(
            {
                "column": name,
                "rule": f"reconcile vs {right_name}",
                "success_rate": round(success_rate, 1),
                "details": {
                    "total": total_rows,
                    "passed": passed,
                    "failed": total_rows - passed,
                },
                "dimension": "Consistency",
            }
        )

        if include_similarity:
            similar_count = int(
                metrics[f"__similar_count_{i}"] or 0
            )
            similarity_pct = (
                similar_count / total_rows * 100
                if total_rows
                else 0
            )
            average_similarity = (
                metrics[f"__average_similarity_{i}"] or 0
            )

            results.append(
                {
                    "column": name,
                    "rule": (
                        f"reconcile similarity vs {right_name} "
                        f"(threshold {similarity_threshold})"
                    ),
                    "success_rate": round(similarity_pct, 1),
                    "details": {
                        "total": total_rows,
                        "above_threshold": similar_count,
                        "similarity_threshold": similarity_threshold,
                        "average_similarity": round(
                            float(average_similarity),
                            3,
                        ),
                    },
                    "dimension": "Consistency",
                }
            )

    overall_match = (
        round(sum(match_rates) / len(match_rates), 1)
        if match_rates
        else 0
    )

    return {
        "join_quality": join_quality,
        "columns_compared": to_compare,
        "overall_match_rate": overall_match,
    }


def get_reconciliation_diffs(
    df_left: DataFrame,
    df_right: DataFrame,
    key_column: KeyColumns,
    column: str,
) -> DataFrame:
    """
    Return joined rows whose values differ after conversion to strings.

    Output:
    - single key: original key-column name
    - composite key: "key", with components separated by "|"
    - value_left
    - value_right

    Both missing values are treated as equal without a sentinel string.
    Missing requested comparison columns raise ValueError.
    """
    keys = _key_columns(df_left, df_right, key_column)
    _validate_columns(df_left, df_right, [column])

    merged = _joined_values(
        df_left,
        df_right,
        keys,
        [column],
    )

    left_value = F.col("__left_0")
    right_value = F.col("__right_0")

    same_value = left_value.cast("string").eqNullSafe(
        right_value.cast("string")
    )

    if len(keys) == 1:
        key_name = keys[0]
        key_value = F.col("__key_0")
    else:
        key_name = "key"
        key_value = F.concat_ws(
            "|",
            *[
                F.coalesce(
                    F.col(f"__key_{i}").cast("string"),
                    F.lit("None"),
                )
                for i in range(len(keys))
            ],
        )

    return merged.filter(~same_value).select(
        key_value.alias(key_name),
        left_value.alias("value_left"),
        right_value.alias("value_right"),
    )


# -------- Same-rules report comparison --------

def run_same_rules_on_two_datasets(
    df_a: DataFrame,
    df_b: DataFrame,
    rules_runner: Callable,
    dataset_name_a: str = "A",
    dataset_name_b: str = "B",
    critical_columns=None,
) -> Tuple[dict, dict]:
    """
    Run rules_runner(df, results) on both datasets.

    The runner must accept a PySpark DataFrame and append result
    dictionaries to the supplied Python list.
    """
    from data_quality import reporting as rep

    results_a = []
    results_b = []

    rules_runner(df_a, results_a)
    rules_runner(df_b, results_b)

    critical = critical_columns or []

    report_a = rep.get_comprehensive_results(
        df_a,
        results_a,
        dataset_name_a,
        critical,
        title=f"Report {dataset_name_a}",
    )
    report_b = rep.get_comprehensive_results(
        df_b,
        results_b,
        dataset_name_b,
        critical,
        title=f"Report {dataset_name_b}",
    )

    return report_a, report_b


def compare_two_reports(report_a: dict, report_b: dict) -> dict:
    """
    Compare report dictionaries.

    This function operates on report metadata, so it does not need
    Spark DataFrame operations.
    """
    if "error" in report_a or "error" in report_b:
        return {
            "error_a": report_a.get("error"),
            "error_b": report_b.get("error"),
        }

    km_a = report_a.get("key_metrics", {})
    km_b = report_b.get("key_metrics", {})

    score_a = km_a.get("overall_health_score", 0)
    score_b = km_b.get("overall_health_score", 0)
    dim_a = km_a.get("per_dimension_scores", {})
    dim_b = km_b.get("per_dimension_scores", {})

    all_dimensions = set(dim_a) | set(dim_b)

    per_dimension_diffs = {
        dimension: {
            "score_a": dim_a.get(dimension),
            "score_b": dim_b.get(dimension),
            "delta": (
                (dim_b.get(dimension) or 0)
                - (dim_a.get(dimension) or 0)
            ),
        }
        for dimension in all_dimensions
    }

    details_a = report_a.get("detailed_results", [])
    details_b = report_b.get("detailed_results", [])

    by_key_a = {
        (result.get("column"), result.get("rule")):
        result.get("success_rate")
        for result in details_a
    }
    by_key_b = {
        (result.get("column"), result.get("rule")):
        result.get("success_rate")
        for result in details_b
    }

    all_keys = set(by_key_a) | set(by_key_b)
    per_rule_diffs = []

    for column, rule in all_keys:
        success_a = by_key_a.get((column, rule))
        success_b = by_key_b.get((column, rule))

        if success_a is None:
            success_a = ""
        if success_b is None:
            success_b = ""

        if (
            isinstance(success_a, (int, float))
            and isinstance(success_b, (int, float))
        ):
            delta = success_b - success_a
        else:
            delta = None

        per_rule_diffs.append(
            {
                "column": column,
                "rule": rule,
                "success_rate_a": success_a,
                "success_rate_b": success_b,
                "delta": delta,
            }
        )

    return {
        "overall_health_score_a": score_a,
        "overall_health_score_b": score_b,
        "delta": score_b - score_a,
        "per_dimension_a": dim_a,
        "per_dimension_b": dim_b,
        "per_dimension_diffs": per_dimension_diffs,
        "per_rule_diffs": per_rule_diffs,
    }


# -------- Convenience wrapper --------

class DatasetComparator:
    """Hold two PySpark DataFrames and expose comparison helpers."""

    def __init__(
        self,
        df_a: DataFrame,
        df_b: DataFrame,
        key_column: KeyColumns,
        name_a: str = "A",
        name_b: str = "B",
    ) -> None:
        self.df_a = df_a
        self.df_b = df_b
        self.key_column = key_column
        self.name_a = name_a
        self.name_b = name_b
        self.results: List[Dict[str, Any]] = []

    def reconcile(
        self,
        columns_to_compare=None,
        include_similarity: bool = False,
        similarity_threshold: float = 0.8,
    ) -> dict:
        """Append reconciliation metrics and return the summary."""
        return reconcile_on_key(
            self.df_a,
            self.df_b,
            self.key_column,
            self.results,
            columns_to_compare=columns_to_compare,
            include_similarity=include_similarity,
            similarity_threshold=similarity_threshold,
            right_name=self.name_b,
        )

    def run_same_rules(
        self,
        rules_runner: Callable,
        critical_columns=None,
    ) -> Tuple[dict, dict]:
        """Run the same rules and return both report dictionaries."""
        return run_same_rules_on_two_datasets(
            self.df_a,
            self.df_b,
            rules_runner,
            dataset_name_a=self.name_a,
            dataset_name_b=self.name_b,
            critical_columns=critical_columns,
        )

    def get_comparison_report(
        self,
        rules_runner: Callable,
        critical_columns=None,
    ) -> dict:
        """Run the same rules and compare the resulting reports."""
        report_a, report_b = self.run_same_rules(
            rules_runner,
            critical_columns=critical_columns,
        )
        return compare_two_reports(report_a, report_b)
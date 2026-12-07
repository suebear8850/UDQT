"""
Pipeline integration: compare current datasets to baselines,
evaluate quality thresholds, and detect volume drops, schema
changes, and potentially stale data.

Callers receive a result dictionary containing passed, warnings,
and comparison details. The caller decides whether to alert or
stop ingestion.

Dataset processing uses PySpark. This module does not create or
stop Spark sessions and does not automatically persist datasets.

Requires Spark 3.5+ for try_to_timestamp().
"""

from functools import reduce
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Union

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, FloatType

from data_quality.comparison import (
    compare_two_reports,
    run_same_rules_on_two_datasets,
)
from data_quality.utils import normalize_columns


SnapshotSource = Union[DataFrame, str, Path]
KeyColumns = Union[str, List[str]]
RulesRunner = Callable[[DataFrame, List], None]


DEFAULT_THRESHOLDS: Dict[str, Any] = {
    "min_overall_health": 80,
    "fail_on_volume_drop_pct": -25,
}


# -------- Internal helpers --------

def _column(name: str):
    """Reference a literal column name, including dots and backticks."""
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def _value(df: DataFrame, name: str):
    """Normalize floating-point NaN to null."""
    value = _column(name)

    if isinstance(df.schema[name].dataType, (FloatType, DoubleType)):
        return F.when(F.isnan(value), F.lit(None)).otherwise(value)

    return value


def _resolve_spark(
    spark: Optional[SparkSession],
    sources,
) -> Optional[SparkSession]:
    """Prefer an explicit session, then an input DataFrame's session."""
    if spark is not None:
        return spark

    for source in sources:
        if isinstance(source, DataFrame):
            return source.sparkSession

    return SparkSession.getActiveSession()


def _key_set(df: DataFrame, key_column: KeyColumns) -> DataFrame:
    """
    Return a distributed DataFrame of distinct, complete keys.

    This replaces the original driver-side Python set.
    Internal aliases avoid special-character column-name issues.
    """
    keys = list(normalize_columns(key_column))

    if not keys:
        raise ValueError("At least one key column is required.")

    if len(keys) != len(set(keys)):
        raise ValueError("Key columns must not contain duplicates.")

    for key in keys:
        if key not in df.columns:
            raise ValueError(f"Key column {key!r} does not exist.")

    aliases = [f"__key_{i}" for i in range(len(keys))]

    projected = df.select(
        *[
            _value(df, key).alias(alias)
            for key, alias in zip(keys, aliases)
        ]
    )

    complete_key = reduce(
        lambda left, right: left & right,
        [F.col(alias).isNotNull() for alias in aliases],
    )

    return projected.filter(complete_key).distinct()


def _detect_stale_with_counts(
    df_baseline: DataFrame,
    df_current: DataFrame,
    n_baseline: int,
    n_current: int,
    key_column: Optional[KeyColumns],
    tolerance_pct: float,
) -> Dict[str, Any]:
    """Stale detection using already-computed dataset row counts."""
    result = {
        "identical": False,
        "stale_warning": False,
        "reason": None,
    }

    if n_baseline != n_current:
        return result

    keys = (
        list(normalize_columns(key_column))
        if key_column
        else None
    )

    if not keys:
        return {
            "identical": False,
            "stale_warning": True,
            "reason": (
                "Same row count; possible stale data "
                "(no key column to compare)."
            ),
        }

    for key in keys:
        if (
            key not in df_baseline.columns
            or key not in df_current.columns
        ):
            return result

    baseline_keys = _key_set(df_baseline, keys)
    current_keys = _key_set(df_current, keys)

    baseline_key_count = baseline_keys.count()
    current_key_count = current_keys.count()

    if baseline_key_count == 0 and current_key_count == 0:
        return {
            "identical": False,
            "stale_warning": True,
            "reason": (
                "Same row count; key column(s) are all null "
                "in both datasets."
            ),
        }

    matched_key_count = baseline_keys.join(
        current_keys,
        on=baseline_keys.columns,
        how="inner",
    ).count()

    union_key_count = (
        baseline_key_count
        + current_key_count
        - matched_key_count
    )

    overlap_pct = (
        matched_key_count / union_key_count * 100.0
        if union_key_count
        else 0.0
    )

    if overlap_pct >= 100.0 - tolerance_pct:
        return {
            "identical": True,
            "stale_warning": True,
            "reason": (
                "Datasets are identical or nearly identical "
                "(same row count and key set); possible stale data."
            ),
        }

    return result


# -------- Loading --------

def load_dataframe(
    source: SnapshotSource,
    *,
    spark: Optional[SparkSession] = None,
    **read_csv_kwargs: Any,
) -> DataFrame:
    """
    Return an existing Spark DataFrame or read a CSV path.

    Args:
        source:
            A PySpark DataFrame or CSV file/directory path.
            String URIs are passed directly to Spark.
        spark:
            Spark session used for path loading. If omitted, use
            the active session. Existing DataFrames pass through.
        **read_csv_kwargs:
            Spark CSV options, not pandas read_csv arguments.
            Defaults: header=True and inferSchema=True.
            Optional schema is applied through reader.schema().

    No Spark session is created automatically.
    """
    if isinstance(source, DataFrame):
        return source

    if not isinstance(source, (str, Path)):
        raise TypeError(
            "source must be a PySpark DataFrame, string, or Path."
        )

    session = _resolve_spark(spark, [])

    if session is None:
        raise ValueError(
            "A SparkSession is required to load CSV paths. "
            "Pass spark=your_spark_session or use an active session."
        )

    options = {
        "header": True,
        "inferSchema": True,
    }
    options.update(read_csv_kwargs)

    schema = options.pop("schema", None)

    reader = session.read

    if schema is not None:
        reader = reader.schema(schema)
        options["inferSchema"] = False

    # Do not convert string URIs through pathlib.Path.
    return reader.options(**options).csv(str(source))


# -------- Schema and volume --------

def compare_schema(
    df_baseline: DataFrame,
    df_current: DataFrame,
    check_dtypes: bool = False,
) -> Dict[str, Any]:
    """
    Compare column names and optionally Spark data types.

    Top-level field nullability and metadata are not compared.
    """
    cols_baseline = set(df_baseline.columns)
    cols_current = set(df_current.columns)

    added = sorted(cols_current - cols_baseline)
    removed = sorted(cols_baseline - cols_current)

    type_changes: List[Dict[str, Any]] = []

    if check_dtypes:
        baseline_types = {
            field.name: field.dataType
            for field in df_baseline.schema.fields
        }
        current_types = {
            field.name: field.dataType
            for field in df_current.schema.fields
        }

        for column in sorted(cols_baseline & cols_current):
            baseline_type = baseline_types[column]
            current_type = current_types[column]

            if baseline_type != current_type:
                type_changes.append(
                    {
                        "column": column,
                        "baseline_dtype": baseline_type.simpleString(),
                        "current_dtype": current_type.simpleString(),
                    }
                )

    return {
        "added": added,
        "removed": removed,
        "type_changes": type_changes,
    }


def compare_volume(
    df_baseline: DataFrame,
    df_current: DataFrame,
    date_column: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare row counts and optional latest timestamps.

    Missing/unparseable timestamps are ignored by max().
    If current has no valid timestamps, no_new_data=True.
    """
    check_dates = bool(
        date_column
        and date_column in df_baseline.columns
        and date_column in df_current.columns
    )

    def profile(df: DataFrame):
        expressions = [
            F.count(F.lit(1)).alias("row_count"),
        ]

        if check_dates:
            expressions.append(
                F.max(
                    F.try_to_timestamp(_value(df, date_column))
                ).alias("max_date")
            )

        return df.agg(*expressions).first()

    baseline_profile = profile(df_baseline)
    current_profile = profile(df_current)

    n_baseline = int(baseline_profile["row_count"])
    n_current = int(current_profile["row_count"])

    pct_change = (
        (n_current - n_baseline) / n_baseline * 100.0
        if n_baseline
        else 0.0
    )

    no_new_data: Optional[bool] = None

    if check_dates:
        max_baseline = baseline_profile["max_date"]
        max_current = current_profile["max_date"]

        if max_current is None:
            no_new_data = True
        elif max_baseline is None:
            no_new_data = False
        else:
            no_new_data = bool(max_current <= max_baseline)

    return {
        "row_count_baseline": n_baseline,
        "row_count_current": n_current,
        "pct_change": round(pct_change, 2),
        "no_new_data": no_new_data,
    }


# -------- Stale-data detection --------

def detect_identical_or_stale(
    df_baseline: DataFrame,
    df_current: DataFrame,
    key_column: Optional[KeyColumns] = None,
    tolerance_pct: float = 0.0,
) -> Dict[str, Any]:
    """
    Detect potential staleness using row counts and distinct key overlap.

    When row counts match:
    - With keys: compare intersection / union of complete key sets.
    - Without keys: emit a possible-staleness warning.

    The "identical" field reflects key overlap, not full row equality.
    """
    if not 0.0 <= tolerance_pct <= 100.0:
        raise ValueError("tolerance_pct must be between 0 and 100.")

    return _detect_stale_with_counts(
        df_baseline,
        df_current,
        df_baseline.count(),
        df_current.count(),
        key_column,
        tolerance_pct,
    )


# -------- Two-snapshot pipeline comparison --------

def compare_snapshots(
    df_baseline: SnapshotSource,
    df_current: SnapshotSource,
    rules_runner: RulesRunner,
    *,
    dataset_name_baseline: str = "baseline",
    dataset_name_current: str = "current",
    critical_columns: Optional[List[str]] = None,
    min_overall_health: Optional[float] = None,
    min_per_dimension: Optional[Dict[str, float]] = None,
    fail_on_schema_change: bool = False,
    fail_on_volume_drop_pct: Optional[float] = None,
    date_column: Optional[str] = None,
    schema_check_dtypes: bool = False,
    warn_on_stale: bool = True,
    stale_key_column: Optional[KeyColumns] = None,
    use_default_thresholds: bool = False,
    read_csv_kwargs: Optional[Dict[str, Any]] = None,
    spark: Optional[SparkSession] = None,
) -> Dict[str, Any]:
    """
    Compare schema, volume, potential staleness, and rule reports.

    read_csv_kwargs contains Spark CSV options.

    Preserved behavior:
    - Added/removed columns fail only if fail_on_schema_change=True.
    - Type changes produce warnings, not failures.
    - no_new_data=True fails the comparison.
    - Stale detection produces warnings only.
    - Missing dimension scores do not fail dimension thresholds.
    """
    session = _resolve_spark(
        spark,
        [df_baseline, df_current],
    )
    read_kwargs = read_csv_kwargs or {}

    df_baseline = load_dataframe(
        df_baseline,
        spark=session,
        **read_kwargs,
    )
    df_current = load_dataframe(
        df_current,
        spark=session,
        **read_kwargs,
    )

    if use_default_thresholds:
        if min_overall_health is None:
            min_overall_health = DEFAULT_THRESHOLDS.get(
                "min_overall_health"
            )
        if fail_on_volume_drop_pct is None:
            fail_on_volume_drop_pct = DEFAULT_THRESHOLDS.get(
                "fail_on_volume_drop_pct"
            )

    warnings: List[str] = []
    passed = True

    schema_changes = compare_schema(
        df_baseline,
        df_current,
        check_dtypes=schema_check_dtypes,
    )

    if schema_changes["added"] or schema_changes["removed"]:
        warnings.append(
            f"Schema change: added columns "
            f"{schema_changes['added']!r}, removed columns "
            f"{schema_changes['removed']!r}."
        )
        if fail_on_schema_change:
            passed = False

    if schema_changes["type_changes"]:
        warnings.append(
            f"Schema type changes: "
            f"{schema_changes['type_changes']!r}."
        )

    volume = compare_volume(
        df_baseline,
        df_current,
        date_column=date_column,
    )

    if volume["no_new_data"] is True:
        warnings.append(
            "No new data by date: max(current date) <= "
            "max(baseline date), or current has no valid dates."
        )
        passed = False

    if (
        fail_on_volume_drop_pct is not None
        and volume["pct_change"] < fail_on_volume_drop_pct
    ):
        warnings.append(
            f"Volume drop {volume['pct_change']}% exceeds "
            f"threshold {fail_on_volume_drop_pct}%."
        )
        passed = False

    stale: Dict[str, Any] = {}

    if warn_on_stale:
        # Reuse volume counts rather than counting both datasets again.
        stale = _detect_stale_with_counts(
            df_baseline,
            df_current,
            volume["row_count_baseline"],
            volume["row_count_current"],
            stale_key_column,
            tolerance_pct=0.0,
        )

        if stale.get("stale_warning") and stale.get("reason"):
            warnings.append(stale["reason"])

    report_baseline, report_current = (
        run_same_rules_on_two_datasets(
            df_baseline,
            df_current,
            rules_runner,
            dataset_name_a=dataset_name_baseline,
            dataset_name_b=dataset_name_current,
            critical_columns=critical_columns,
        )
    )

    comparison = compare_two_reports(
        report_baseline,
        report_current,
    )

    below_overall = False
    below_dimensions: List[str] = []

    if "error_a" in comparison or "error_b" in comparison:
        warnings.append(
            f"Report errors: baseline={comparison.get('error_a')}, "
            f"current={comparison.get('error_b')}."
        )
        passed = False
    else:
        km_current = report_current.get("key_metrics", {})
        score_current = km_current.get("overall_health_score", 0)
        dim_scores_current = km_current.get(
            "per_dimension_scores",
            {},
        )

        if (
            min_overall_health is not None
            and score_current < min_overall_health
        ):
            below_overall = True
            passed = False
            warnings.append(
                f"Overall health score {score_current} is below "
                f"threshold {min_overall_health}."
            )

        if min_per_dimension:
            for dimension, min_score in min_per_dimension.items():
                actual = dim_scores_current.get(dimension)

                if actual is not None and actual < min_score:
                    below_dimensions.append(dimension)
                    passed = False
                    warnings.append(
                        f"Dimension {dimension!r} score {actual} "
                        f"is below threshold {min_score}."
                    )

    return {
        "passed": passed,
        "warnings": warnings,
        "schema_changes": schema_changes,
        "volume": volume,
        "stale": stale,
        "comparison": comparison,
        "below_threshold": {
            "overall": below_overall,
            "dimensions": below_dimensions,
        },
    }


# -------- Multi-snapshot pipeline comparison --------

def compare_snapshots_multi(
    snapshots: List[SnapshotSource],
    rules_runner: RulesRunner,
    *,
    mode: Literal["consecutive", "baseline"] = "consecutive",
    read_csv_kwargs: Optional[Dict[str, Any]] = None,
    spark: Optional[SparkSession] = None,
    **compare_snapshots_kwargs: Any,
) -> Dict[str, Any]:
    """
    Compare ordered snapshots.

    consecutive:
        (s0, s1), (s1, s2), ...

    baseline:
        (s0, s1), (s0, s2), ...

    Snapshot labels and report dataset names are assigned from indices.
    """
    if mode not in ("consecutive", "baseline"):
        raise ValueError(
            "mode must be 'consecutive' or 'baseline'."
        )

    if len(snapshots) < 2:
        return {
            "passed": True,
            "warnings": [],
            "results": [],
        }

    reserved_names = {
        "dataset_name_baseline",
        "dataset_name_current",
    }
    conflicting_names = reserved_names & compare_snapshots_kwargs.keys()

    if conflicting_names:
        raise ValueError(
            "compare_snapshots_multi assigns dataset names from "
            "snapshot indices. Remove these arguments: "
            f"{sorted(conflicting_names)!r}"
        )

    session = _resolve_spark(spark, snapshots)
    read_kwargs = read_csv_kwargs or {}

    loaded: List[DataFrame] = [
        load_dataframe(
            source,
            spark=session,
            **read_kwargs,
        )
        for source in snapshots
    ]

    if mode == "consecutive":
        pairs = [
            (index, index + 1)
            for index in range(len(loaded) - 1)
        ]
    else:
        pairs = [
            (0, index)
            for index in range(1, len(loaded))
        ]

    results: List[Dict[str, Any]] = []
    all_warnings: List[str] = []
    all_passed = True

    for baseline_index, current_index in pairs:
        baseline_label = f"snapshot_{baseline_index}"
        current_label = f"snapshot_{current_index}"

        result = compare_snapshots(
            loaded[baseline_index],
            loaded[current_index],
            rules_runner,
            dataset_name_baseline=baseline_label,
            dataset_name_current=current_label,
            spark=session,
            **compare_snapshots_kwargs,
        )

        result.update(
            {
                "baseline_index": baseline_index,
                "current_index": current_index,
                "baseline_label": baseline_label,
                "current_label": current_label,
            }
        )

        results.append(result)

        if not result["passed"]:
            all_passed = False

        all_warnings.extend(
            f"[{baseline_label} vs {current_label}] {warning}"
            for warning in result.get("warnings", [])
        )

    return {
        "passed": all_passed,
        "warnings": all_warnings,
        "results": results,
    }
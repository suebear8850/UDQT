"""
Reporting: comprehensive result dictionaries, CSV exports, and flattening.

Dataset profiling uses PySpark.
Report metadata stays in Python dictionaries.
CSV history exports write small report summaries on the driver.

Utility contract for the forthcoming utils.py migration:
    classify_data_type(single_column_spark_df)
    calculate_quality_scores(single_column_spark_df)
    is_critical_data_element(
        column_name,
        single_column_spark_df,
        user_specified_critical_columns,
    )

These utilities must not expect pandas Series.
"""

import csv
import math
import os
from datetime import datetime
from numbers import Real

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    FloatType,
    NumericType,
)

from data_quality.dimensions import DIMENSIONS
from data_quality.utils import (
    classify_data_type,
    calculate_quality_scores,
    is_critical_data_element,
    report_safe_value,
)


# -------- Internal helpers --------

def _column(name):
    """Reference a literal column name, including dots and backticks."""
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def _value(df, name):
    """Normalize floating-point NaN to null."""
    value = _column(name)

    if isinstance(df.schema[name].dataType, (FloatType, DoubleType)):
        return F.when(F.isnan(value), F.lit(None)).otherwise(value)

    return value


def _valid_rate(value):
    """Return a finite numeric success rate, or None."""
    if value is None:
        return None

    if isinstance(value, bool):
        raise TypeError("success_rate must be numeric, not boolean.")

    try:
        rate = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Invalid success_rate: {value!r}"
        ) from exc

    return rate if math.isfinite(rate) else None


def _mean(values):
    return sum(values) / len(values) if values else 0


def _rounded(value, digits=2):
    """Preserve missing numeric statistics as None."""
    if value is None:
        return None

    if isinstance(value, Real) and not math.isfinite(value):
        return None

    return round(value, digits)


def _health_status(rate):
    if rate >= 90:
        return "Excellent"
    if rate >= 75:
        return "Good"
    if rate >= 50:
        return "Fair"
    return "Poor"


def _profile_columns(df, user_specified_critical_columns):
    """
    Compute dataset counts and numeric statistics in one aggregation.

    Return:
        total_rows, null_cells, column_details

    Utility-derived scores and classifications are delegated to utils.py.
    """
    if len(df.columns) != len(set(df.columns)):
        raise ValueError(
            "Reporting requires unique column names. "
            "Rename duplicate columns before generating a report."
        )

    expressions = [
        F.count(F.lit(1)).alias("__total_rows"),
    ]

    numeric_columns = set()

    for i, field in enumerate(df.schema.fields):
        value = _value(df, field.name)

        expressions.extend(
            [
                F.count(value).alias(f"__non_null_{i}"),
                F.countDistinct(value).alias(f"__distinct_{i}"),
            ]
        )

        if isinstance(field.dataType, NumericType):
            numeric_columns.add(field.name)
            expressions.extend(
                [
                    F.avg(value).alias(f"__mean_{i}"),
                    F.median(value).alias(f"__median_{i}"),
                    F.stddev_samp(value).alias(f"__std_{i}"),
                    F.min(value).alias(f"__min_{i}"),
                    F.max(value).alias(f"__max_{i}"),
                ]
            )

    metrics = df.agg(*expressions).first().asDict()
    total_rows = int(metrics["__total_rows"])
    null_cells = 0
    column_details = {}

    critical_columns = user_specified_critical_columns or []

    for i, column in enumerate(df.columns):
        # Keep the original column name and normalized missing values.
        col_data = df.select(
            _value(df, column).alias(column)
        )

        data_type = classify_data_type(col_data)
        quality_scores = calculate_quality_scores(col_data)
        is_critical = is_critical_data_element(
            column,
            col_data,
            critical_columns,
        )

        non_null_count = int(metrics[f"__non_null_{i}"])
        null_count = total_rows - non_null_count
        null_cells += null_count

        column_info = {
            "name": column,
            "data_type": data_type,
            "total_count": total_rows,
            "null_count": null_count,
            "distinct_count": int(metrics[f"__distinct_{i}"]),
            "completeness": quality_scores["completeness"],
            "uniqueness": quality_scores["uniqueness"],
            "consistency": quality_scores["consistency"],
            "is_critical": bool(is_critical),
        }

        if column in numeric_columns:
            column_info.update(
                {
                    "mean": _rounded(metrics[f"__mean_{i}"]),
                    "median": _rounded(metrics[f"__median_{i}"]),
                    "std": _rounded(metrics[f"__std_{i}"]),
                    "min": metrics[f"__min_{i}"],
                    "max": metrics[f"__max_{i}"],
                }
            )

        column_details[column] = column_info

    return total_rows, null_cells, column_details


def _append_csv_rows(csv_filename, rows):
    """
    Append report rows to a driver-local CSV.

    Validate an existing header so schema changes cannot silently
    misalign appended values. This is not a concurrent/atomic writer.
    """
    if not rows:
        return

    fieldnames = list(rows[0].keys())

    for row in rows:
        if set(row) != set(fieldnames):
            raise ValueError(
                "All CSV rows must contain the same fields."
            )

    has_content = (
        os.path.exists(csv_filename)
        and os.path.getsize(csv_filename) > 0
    )

    if has_content:
        with open(
            csv_filename,
            "r",
            newline="",
            encoding="utf-8",
        ) as csvfile:
            existing_header = next(csv.reader(csvfile), [])

        if (
            len(existing_header) != len(fieldnames)
            or set(existing_header) != set(fieldnames)
        ):
            raise ValueError(
                f"CSV header mismatch for {csv_filename!r}. "
                "Use a new history file or explicitly migrate "
                "the existing CSV header."
            )

        # Honor the existing file's field order.
        fieldnames = existing_header

    with open(
        csv_filename,
        "a",
        newline="",
        encoding="utf-8",
    ) as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames,
        )

        if not has_content:
            writer.writeheader()

        writer.writerows(rows)


def _field_rows(snapshot):
    """Build field-history rows from an existing snapshot."""
    metadata = snapshot["metadata"]
    fields = (
        snapshot["critical_data_elements"]["columns"]
        + snapshot["other_fields"]["columns"]
    )

    rows = []

    for info in fields:
        row = {
            "timestamp": metadata["timestamp"],
            "title": metadata["title"],
            "dataset_name": metadata["dataset_name"],
            "column_name": info["name"],
            "data_type": info["data_type"],
            "total_count": info["total_count"],
            "null_count": info["null_count"],
            "distinct_count": info["distinct_count"],
            "completeness": info["completeness"],
            "uniqueness": info["uniqueness"],
            "consistency": info["consistency"],
            "is_critical": info["is_critical"],
        }

        for statistic in ("mean", "median", "std", "min", "max"):
            value = info.get(statistic)
            row[statistic] = value if value is not None else ""

        rows.append(row)

    return rows


# -------- Comprehensive reporting --------

def get_comprehensive_results(
    df,
    results,
    dataset_name,
    user_specified_critical_columns,
    title="Data Quality Report",
    dimensions_filter=None,
):
    """
    Build a comprehensive report dictionary.

    Overall health is the mean of rounded per-dimension scores.
    Only dimensions with at least one applicable numeric rule score
    contribute to health.

    Rules with success_rate=None or non-finite success rates are
    reported as not applicable, rather than as failures.
    """
    if df is None:
        return {"error": "No dataframe available for analysis"}

    if not isinstance(df, DataFrame):
        raise TypeError("df must be a PySpark DataFrame.")

    # Results remain driver-side rule metadata, not dataset rows.
    detailed_results = [
    report_safe_value(dict(result))
    for result in results
    ]
    total_checks = len(detailed_results)

    dimension_rates = {}
    health_distribution = {
        "excellent": 0,
        "good": 0,
        "fair": 0,
        "poor": 0,
    }
    not_applicable = 0

    for result in detailed_results:
        rate = _valid_rate(result.get("success_rate"))

        if rate is None:
            not_applicable += 1
            continue

        category = _health_status(rate).lower()
        health_distribution[category] += 1

        dimension = result.get("dimension")

        if dimension is None:
            continue

        if (
            dimensions_filter is not None
            and dimension not in dimensions_filter
        ):
            continue

        dimension_rates.setdefault(dimension, []).append(rate)

    per_dimension_scores = {
        dimension: round(_mean(rates), 1)
        for dimension, rates in dimension_rates.items()
    }

    avg_pass_rate = _mean(list(per_dimension_scores.values()))

    total_rows, null_cells, all_column_details = _profile_columns(
        df,
        user_specified_critical_columns,
    )

    total_columns = len(df.columns)
    total_cells = total_rows * total_columns

    completeness_rate = (
        (total_cells - null_cells) / total_cells * 100
        if total_cells
        else 0
    )

    critical_columns_list = [
        info
        for info in all_column_details.values()
        if info["is_critical"]
    ]
    other_columns_list = [
        info
        for info in all_column_details.values()
        if not info["is_critical"]
    ]

    overall_scores = {
        metric: _mean(
            [
                info[metric]
                for info in all_column_details.values()
            ]
        )
        for metric in ("completeness", "uniqueness", "consistency")
    }

    type_distribution = {}

    for info in all_column_details.values():
        data_type = info["data_type"]
        type_distribution[data_type] = (
            type_distribution.get(data_type, 0) + 1
        )

    # Percentages use all executed rules as the denominator.
    health_percentages = {
        category: (
            round(count / total_checks * 100, 1)
            if total_checks
            else 0
        )
        for category, count in health_distribution.items()
    }
    health_percentages["not_applicable"] = (
        round(not_applicable / total_checks * 100, 1)
        if total_checks
        else 0
    )

    return {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "title": title,
            "dataset_name": dataset_name,
        },
        "key_metrics": {
            "total_records": total_rows,
            "total_columns": total_columns,
            "total_cells": total_cells,
            "null_cells": null_cells,
            "data_completeness_rate": round(completeness_rate, 1),
            "total_rules_executed": total_checks,
            "overall_health_score": round(avg_pass_rate, 1),
            "overall_health_status": _health_status(avg_pass_rate),
            "per_dimension_scores": per_dimension_scores,
        },
        "overall_data_quality": {
            "completeness": round(
                overall_scores["completeness"], 1
            ),
            "uniqueness": round(
                overall_scores["uniqueness"], 1
            ),
            "consistency": round(
                overall_scores["consistency"], 1
            ),
            "combined_score": round(
                _mean(list(overall_scores.values())), 1
            ),
        },
        "critical_data_elements": {
            "count": len(critical_columns_list),
            "columns": critical_columns_list,
        },
        "other_fields": {
            "count": len(other_columns_list),
            "columns": other_columns_list,
        },
        "column_type_distribution": type_distribution,
        "rule_execution_summary": {
            "total_rules": total_checks,
            "excellent_rules": health_distribution["excellent"],
            "good_rules": health_distribution["good"],
            "fair_rules": health_distribution["fair"],
            "poor_rules": health_distribution["poor"],
            "not_applicable_rules": not_applicable,
            "health_percentages": health_percentages,
        },
        "detailed_results": detailed_results,
    }


# -------- Flattening --------

def flatten_comprehensive_results(results_dict):
    """Flatten a comprehensive report into a CSV-ready dictionary."""
    if "error" in results_dict:
        raise ValueError(results_dict["error"])

    metadata = results_dict["metadata"]
    key_metrics = results_dict["key_metrics"]
    quality = results_dict["overall_data_quality"]
    rule_summary = results_dict["rule_execution_summary"]

    flattened = {
        "timestamp": metadata["timestamp"],
        "title": metadata["title"],
        "dataset_name": metadata["dataset_name"],
    }

    for key in (
        "total_records",
        "total_columns",
        "total_cells",
        "null_cells",
        "data_completeness_rate",
        "total_rules_executed",
        "overall_health_score",
        "overall_health_status",
    ):
        flattened[key] = key_metrics[key]

    dim_scores = key_metrics.get("per_dimension_scores", {})

    for dimension in DIMENSIONS:
        flattened[f"dimension_score_{dimension}"] = (
            dim_scores.get(dimension, "")
        )

    flattened.update(
        {
            "overall_completeness": quality["completeness"],
            "overall_uniqueness": quality["uniqueness"],
            "overall_consistency": quality["consistency"],
            "combined_quality_score": quality["combined_score"],
            "critical_elements_count": (
                results_dict["critical_data_elements"]["count"]
            ),
            "other_fields_count": (
                results_dict["other_fields"]["count"]
            ),
        }
    )

    for category in ("excellent", "good", "fair", "poor"):
        flattened[f"{category}_rules_count"] = (
            rule_summary[f"{category}_rules"]
        )
        flattened[f"{category}_rules_percentage"] = (
            rule_summary["health_percentages"][category]
        )

    flattened["not_applicable_rules_count"] = (
        rule_summary.get("not_applicable_rules", 0)
    )
    flattened["not_applicable_rules_percentage"] = (
        rule_summary["health_percentages"].get(
            "not_applicable", 0
        )
    )

    for data_type, count in (
        results_dict["column_type_distribution"].items()
    ):
        normalized_type = (
            data_type.lower()
            .replace("/", "_")
            .replace(" ", "_")
        )
        flattened[f"columns_{normalized_type}_count"] = count

    for prefix, section in (
        ("critical", "critical_data_elements"),
        ("other", "other_fields"),
    ):
        fields = results_dict[section]["columns"]

        for metric in ("completeness", "uniqueness", "consistency"):
            flattened[f"{prefix}_avg_{metric}"] = round(
                _mean([field[metric] for field in fields]),
                1,
            )

    return flattened


# -------- CSV exports --------

def save_comprehensive_results_to_csv(
    df,
    results,
    dataset_name,
    user_specified_critical_columns,
    title="Data Quality Report",
    csv_filename="data_quality_history.csv",
    include_field_summary=True,
    dimensions_filter=None,
):
    """
    Append one comprehensive-report row to a driver-local CSV.

    Optionally append field details to a second CSV.
    Reuse the same snapshot so profiling is not repeated.

    Returns:
        (csv_filename, field_csv_filename), or
        (csv_filename, csv_filename) when field export is disabled.
        None when the report returns an error.
    """
    comprehensive = get_comprehensive_results(
        df,
        results,
        dataset_name,
        user_specified_critical_columns,
        title=title,
        dimensions_filter=dimensions_filter,
    )

    if "error" in comprehensive:
        print(f"Error: {comprehensive['error']}")
        return None

    flattened_row = flatten_comprehensive_results(comprehensive)
    _append_csv_rows(csv_filename, [flattened_row])

    print(f"Data quality results saved to: {csv_filename}")

    field_csv_filename = None

    if include_field_summary:
        base_name, _ = os.path.splitext(os.fspath(csv_filename))
        field_csv_filename = f"{base_name}_field_details.csv"

        field_rows = _field_rows(comprehensive)
        _append_csv_rows(field_csv_filename, field_rows)

        print(
            f"Field summary data saved to: {field_csv_filename}"
        )
        print(
            f"   Exported details for {len(field_rows)} columns"
        )

    return (
        csv_filename,
        field_csv_filename
        if include_field_summary
        else csv_filename,
    )


def save_field_summary_to_csv(
    df,
    dataset_name,
    user_specified_critical_columns,
    title="Data Quality Report",
    csv_filename="field_summary_history.csv",
):
    """
    Append one field-summary row per column to a driver-local CSV.

    Returns the filename, or None when df is unavailable.
    """
    if df is None:
        print("Error: No data available for field summary export.")
        return None

    if not isinstance(df, DataFrame):
        raise TypeError("df must be a PySpark DataFrame.")

    _, _, details = _profile_columns(
        df,
        user_specified_critical_columns,
    )

    # _field_rows only needs metadata and the field collections.
    snapshot = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "title": title,
            "dataset_name": dataset_name,
        },
        "critical_data_elements": {
            "columns": [
                info
                for info in details.values()
                if info["is_critical"]
            ],
        },
        "other_fields": {
            "columns": [
                info
                for info in details.values()
                if not info["is_critical"]
            ],
        },
    }

    rows = _field_rows(snapshot)
    _append_csv_rows(csv_filename, rows)

    critical_count = sum(
        1 for row in rows if row["is_critical"]
    )

    print(f"Field summary data saved to: {csv_filename}")
    print(f"   Exported details for {len(rows)} columns")
    print(
        f"   Critical elements: {critical_count}, "
        f"Other fields: {len(rows) - critical_count}"
    )

    return csv_filename
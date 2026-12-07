"""
Similarity analysis functions using native PySpark expressions.

Analysis functions append result dictionaries to a Python results list.
Aggregate metrics remain ordinary Python values.
Detailed comparisons remain a distributed Spark DataFrame.

Summary helpers accept an optional spark keyword argument, matching
the converted checker.py.
"""

import math

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)
from pyspark.sql.window import Window


DETAIL_SCHEMA = StructType(
    [
        StructField("row_index", LongType(), False),
        StructField("value1", StringType(), False),
        StructField("value2", StringType(), False),
        StructField("distance", IntegerType(), False),
        StructField("similarity_ratio", DoubleType(), False),
        StructField("is_similar", BooleanType(), False),
    ]
)

SUMMARY_SCHEMA = StructType(
    [
        StructField("Column_Pair", StringType(), False),
        StructField("Total_Comparisons", LongType(), False),
        StructField("Similar_Pairs", LongType(), False),
        StructField("Similarity_Percentage", StringType(), False),
        StructField("Avg_Similarity", StringType(), False),
        StructField("Min_Similarity", StringType(), False),
        StructField("Max_Similarity", StringType(), False),
        StructField("Avg_Distance", StringType(), False),
        StructField("Threshold_Used", DoubleType(), False),
    ]
)


# -------- Internal helpers --------

def _column(name):
    """Reference a literal column name, including dots and backticks."""
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def _string_value(df, name):
    """Normalize null/NaN to an empty string, then cast to string."""
    if name not in df.columns:
        raise ValueError(f"Column {name!r} does not exist.")

    value = _column(name)

    if isinstance(df.schema[name].dataType, (FloatType, DoubleType)):
        value = F.when(
            F.isnan(value),
            F.lit(None),
        ).otherwise(value)

    return F.coalesce(value.cast("string"), F.lit(""))


def _validate_ratio(value, name):
    """Require a finite numeric value between zero and one."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number between 0 and 1.")

    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be a number between 0 and 1."
        ) from exc

    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

    return value


def _resolve_spark(spark, results):
    """Resolve a session without creating a new one."""
    if spark is not None:
        return spark

    for result in results:
        details = result.get("details", {})

        if isinstance(details, dict):
            comparisons = details.get("detailed_comparisons")

            if isinstance(comparisons, DataFrame):
                return comparisons.sparkSession

    session = SparkSession.getActiveSession()

    if session is None:
        raise ValueError(
            "A SparkSession is required. Pass spark=your_session."
        )

    return session


def _count_when(condition):
    return F.sum(
        F.when(condition, 1).otherwise(0)
    )


def _is_similarity_result(result):
    return "levenshtein similarity" in result.get("rule", "")


# -------- Analysis --------

def analyze_column_similarity_levenshtein(
    df,
    results,
    column1,
    column2,
    similarity_threshold=0.8,
):
    """
    Analyze row-level Levenshtein similarity between two columns.

    Append the result dictionary and return its analysis dictionary.

    detailed_comparisons is a Spark DataFrame, not a Python list.
    row_index is a consecutive, zero-based index.
    """
    threshold = _validate_ratio(
        similarity_threshold,
        "similarity_threshold",
    )

    comparisons = df.select(
        F.monotonically_increasing_id().alias("_sort_id"),
        _string_value(df, column1).alias("value1"),
        _string_value(df, column2).alias("value2"),
    )

    comparisons = comparisons.select(
        (
            F.row_number().over(Window.orderBy("_sort_id")) - 1
        ).cast("long").alias("row_index"),
        "value1",
        "value2",
    )

    comparisons = comparisons.withColumn(
        "distance",
        F.levenshtein("value1", "value2"),
    )

    max_length = F.greatest(
        F.length("value1"),
        F.length("value2"),
    )

    comparisons = comparisons.withColumn(
        "similarity_ratio",
        F.when(
            max_length == 0,
            F.lit(1.0),
        ).otherwise(
            (max_length - F.col("distance")).cast("double")
            / max_length
        ),
    ).withColumn(
        "is_similar",
        F.col("similarity_ratio") >= threshold,
    )

    ratio = F.col("similarity_ratio")
    distance = F.col("distance")

    metrics = comparisons.agg(
        F.count(F.lit(1)).alias("total"),
        _count_when(ratio >= threshold).alias("similar_pairs"),
        _count_when(ratio == 1.0).alias("exact_matches"),
        _count_when(
            (ratio >= threshold) & (ratio < 1.0)
        ).alias("within_threshold"),
        _count_when(ratio < threshold).alias("outside_threshold"),
        F.avg(ratio).alias("average_similarity"),
        F.min(ratio).alias("min_similarity"),
        F.max(ratio).alias("max_similarity"),
        F.stddev_pop(ratio).alias("std_similarity"),
        F.avg(distance).alias("average_distance"),
        F.min(distance).alias("min_distance"),
        F.max(distance).alias("max_distance"),
        _count_when(ratio >= 0.9).alias("very_high"),
        _count_when(
            (ratio >= 0.8) & (ratio < 0.9)
        ).alias("high"),
        _count_when(
            (ratio >= 0.6) & (ratio < 0.8)
        ).alias("medium"),
        _count_when(
            (ratio >= 0.4) & (ratio < 0.6)
        ).alias("low"),
        _count_when(ratio < 0.4).alias("very_low"),
    ).first().asDict()

    total = int(metrics["total"])
    similar_count = int(metrics["similar_pairs"] or 0)
    similarity_percentage = (
        similar_count / total * 100.0
        if total
        else 0.0
    )

    similarity_analysis = {
        "total_comparisons": total,
        "similar_pairs": similar_count,
        "similarity_percentage": similarity_percentage,
        "similarity_threshold": threshold,
        "exact_matches": int(metrics["exact_matches"] or 0),
        "within_threshold": int(
            metrics["within_threshold"] or 0
        ),
        "outside_threshold": int(
            metrics["outside_threshold"] or 0
        ),
        "statistics": {
            "average_similarity": float(
                metrics["average_similarity"] or 0
            ),
            "min_similarity": float(
                metrics["min_similarity"] or 0
            ),
            "max_similarity": float(
                metrics["max_similarity"] or 0
            ),
            "std_similarity": float(
                metrics["std_similarity"] or 0
            ),
            "average_distance": float(
                metrics["average_distance"] or 0
            ),
            "min_distance": int(metrics["min_distance"] or 0),
            "max_distance": int(metrics["max_distance"] or 0),
        },
        "detailed_comparisons": comparisons,
        "similarity_distribution": {
            name: int(metrics[name] or 0)
            for name in (
                "very_high",
                "high",
                "medium",
                "low",
                "very_low",
            )
        },
    }

    results.append(
        {
            "column": f"{column1} vs {column2}",
            "rule": (
                "levenshtein similarity "
                f"(threshold: {similarity_threshold})"
            ),
            "success_rate": similarity_percentage,
            "details": similarity_analysis,
            "dimension": "Consistency",
        }
    )

    return similarity_analysis


# -------- Summary tables --------

def get_similarity_summary_table(
    results,
    similarity_threshold: float = 0.8,
    *,
    spark=None,
) -> DataFrame:
    """
    Return one summary row per stored similarity analysis.

    similarity_threshold is retained for API compatibility.
    As in the original code, it does not recompute stored metrics;
    each row reports the threshold used during its analysis.
    """
    session = _resolve_spark(spark, results)
    summary_rows = []

    for result in results:
        if not _is_similarity_result(result):
            continue

        details = result["details"]
        statistics = details["statistics"]

        summary_rows.append(
            (
                result["column"],
                int(details["total_comparisons"]),
                int(details["similar_pairs"]),
                f"{details['similarity_percentage']:.1f}%",
                f"{statistics['average_similarity']:.3f}",
                f"{statistics['min_similarity']:.3f}",
                f"{statistics['max_similarity']:.3f}",
                f"{statistics['average_distance']:.1f}",
                float(details["similarity_threshold"]),
            )
        )

    return session.createDataFrame(
        summary_rows,
        schema=SUMMARY_SCHEMA,
    )


def get_detailed_similarity_comparisons(
    results,
    column1: str,
    column2: str,
    min_similarity: float = 0.0,
    max_similarity: float = 1.0,
    *,
    spark=None,
) -> DataFrame:
    """
    Return comparisons in an inclusive similarity band.

    Select the first matching analysis, preserving original behavior.
    Filter on the unrounded ratio, then round output to 3 decimals.
    """
    minimum = _validate_ratio(min_similarity, "min_similarity")
    maximum = _validate_ratio(max_similarity, "max_similarity")

    if minimum > maximum:
        raise ValueError(
            "min_similarity must be <= max_similarity."
        )

    column_comparison = f"{column1} vs {column2}"

    for result in results:
        if (
            result.get("column") == column_comparison
            and _is_similarity_result(result)
        ):
            comparisons = result["details"]["detailed_comparisons"]

            if not isinstance(comparisons, DataFrame):
                raise TypeError(
                    "Stored detailed_comparisons must be a Spark "
                    "DataFrame. Rerun the similarity analysis with "
                    "the converted module."
                )

            return comparisons.filter(
                F.col("similarity_ratio").between(
                    minimum,
                    maximum,
                )
            ).withColumn(
                "similarity_ratio",
                F.round("similarity_ratio", 3),
            )

    session = _resolve_spark(spark, results)

    return session.createDataFrame(
        [],
        schema=DETAIL_SCHEMA,
    )
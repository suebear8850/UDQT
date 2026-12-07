"""Unit tests for PySpark-based data_quality.similarity."""

import pytest
from pyspark.sql import DataFrame

from data_quality import similarity as sim


# -------- Analysis --------

def test_analyze_column_similarity_levenshtein_identical(spark):
    df = spark.createDataFrame(
        [("x", "x"), ("y", "y"), ("z", "z")],
        schema="a string, b string",
    )
    results = []

    out = sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "a",
        "b",
        similarity_threshold=0.8,
    )

    assert len(results) == 1
    assert results[0]["column"] == "a vs b"
    assert results[0]["dimension"] == "Consistency"
    assert "levenshtein similarity" in results[0]["rule"]
    assert results[0]["details"] is out

    assert out["total_comparisons"] == 3
    assert out["similar_pairs"] == 3
    assert out["similarity_percentage"] == pytest.approx(100.0)
    assert out["exact_matches"] == 3
    assert out["within_threshold"] == 0
    assert out["outside_threshold"] == 0

    assert out["statistics"] == {
        "average_similarity": 1.0,
        "min_similarity": 1.0,
        "max_similarity": 1.0,
        "std_similarity": 0.0,
        "average_distance": 0.0,
        "min_distance": 0,
        "max_distance": 0,
    }

    assert isinstance(out["detailed_comparisons"], DataFrame)
    assert out["detailed_comparisons"].count() == 3


def test_analyze_column_similarity_levenshtein_different(spark):
    df = spark.createDataFrame(
        [("foo", "xyz"), ("bar", "abc")],
        schema="a string, b string",
    )
    results = []

    out = sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "a",
        "b",
    )

    assert len(results) == 1
    assert out["total_comparisons"] == 2
    assert out["similarity_percentage"] < 100.0
    assert out["exact_matches"] == 0
    assert out["similar_pairs"] == 0


def test_similarity_ratio_and_population_standard_deviation(spark):
    df = spark.createDataFrame(
        [("ab", "ab"), ("ab", "ac")],
        schema="a string, b string",
    )
    results = []

    out = sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "a",
        "b",
        similarity_threshold=0.5,
    )

    # Ratios are 1.0 and 0.5; population stddev is 0.25.
    assert out["statistics"]["average_similarity"] == (
        pytest.approx(0.75)
    )
    assert out["statistics"]["std_similarity"] == (
        pytest.approx(0.25)
    )
    assert out["similar_pairs"] == 2
    assert out["exact_matches"] == 1
    assert out["within_threshold"] == 1
    assert out["outside_threshold"] == 0


def test_similarity_nulls_are_empty_strings(spark):
    df = spark.createDataFrame(
        [(None, None), (None, ""), ("a", None)],
        schema="a string, b string",
    )
    results = []

    out = sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "a",
        "b",
    )

    assert out["exact_matches"] == 2
    assert out["similar_pairs"] == 2
    assert out["similarity_percentage"] == pytest.approx(
        2 / 3 * 100
    )

    rows = out["detailed_comparisons"].collect()

    assert all(row["value1"] is not None for row in rows)
    assert all(row["value2"] is not None for row in rows)


def test_similarity_empty_dataframe(spark):
    df = spark.createDataFrame(
        [],
        schema="a string, b string",
    )
    results = []

    out = sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "a",
        "b",
    )

    assert len(results) == 1
    assert out["total_comparisons"] == 0
    assert out["similar_pairs"] == 0
    assert out["similarity_percentage"] == 0.0
    assert all(value == 0 for value in out["statistics"].values())
    assert out["detailed_comparisons"].isEmpty()


# -------- Summary table --------

def test_get_similarity_summary_table_empty(spark):
    out = sim.get_similarity_summary_table([], spark=spark)

    assert isinstance(out, DataFrame)
    assert out.isEmpty()
    assert out.schema == sim.SUMMARY_SCHEMA


def test_get_similarity_summary_table_one_result(spark):
    df = spark.createDataFrame(
        [("a", "a")],
        schema="x string, y string",
    )
    results = []

    sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "x",
        "y",
    )

    table = sim.get_similarity_summary_table(
        results,
        spark=spark,
    )

    assert isinstance(table, DataFrame)
    assert "Column_Pair" in table.columns
    assert "Total_Comparisons" in table.columns

    rows = table.collect()

    assert len(rows) == 1
    assert rows[0]["Column_Pair"] == "x vs y"
    assert rows[0]["Total_Comparisons"] == 1
    assert rows[0]["Similar_Pairs"] == 1
    assert rows[0]["Similarity_Percentage"] == "100.0%"
    assert rows[0]["Avg_Similarity"] == "1.000"
    assert rows[0]["Avg_Distance"] == "0.0"
    assert rows[0]["Threshold_Used"] == pytest.approx(0.8)


# -------- Detailed comparisons --------

def test_get_detailed_similarity_comparisons_found(spark):
    df = spark.createDataFrame(
        [("aa", "aa"), ("ab", "ab")],
        schema="p string, q string",
    )
    results = []

    sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "p",
        "q",
    )

    detail = sim.get_detailed_similarity_comparisons(
        results,
        "p",
        "q",
        min_similarity=0.5,
        max_similarity=1.0,
        spark=spark,
    )

    assert isinstance(detail, DataFrame)
    assert "similarity_ratio" in detail.columns

    rows = detail.collect()

    assert len(rows) == 2
    assert all(
        row["similarity_ratio"] == pytest.approx(1.0)
        for row in rows
    )


def test_get_detailed_similarity_comparisons_not_found(spark):
    out = sim.get_detailed_similarity_comparisons(
        [],
        "a",
        "b",
        spark=spark,
    )

    assert isinstance(out, DataFrame)
    assert out.isEmpty()
    assert out.schema == sim.DETAIL_SCHEMA


def test_get_detailed_similarity_comparisons_filter_range(spark):
    df = spark.createDataFrame(
        [("x", "x"), ("y", "yy"), ("z", "zzz")],
        schema="a string, b string",
    )
    results = []

    sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "a",
        "b",
    )

    detail = sim.get_detailed_similarity_comparisons(
        results,
        "a",
        "b",
        min_similarity=0.0,
        max_similarity=0.5,
        spark=spark,
    )

    assert "similarity_ratio" in detail.columns

    rows = detail.collect()

    assert len(rows) == 2
    assert all(
        0.0 <= row["similarity_ratio"] <= 0.5
        for row in rows
    )

    # Do not depend on Spark row order or generated row identifiers.
    by_values = {
        (row["value1"], row["value2"]): row["similarity_ratio"]
        for row in rows
    }

    assert by_values[("y", "yy")] == pytest.approx(0.5)
    assert by_values[("z", "zzz")] == pytest.approx(0.333)


def test_detail_filter_uses_unrounded_similarity(spark):
    df = spark.createDataFrame(
        [("z", "zzz")],
        schema="a string, b string",
    )
    results = []

    sim.analyze_column_similarity_levenshtein(
        df,
        results,
        "a",
        "b",
    )

    # The actual ratio is 1/3, which exceeds 0.333.
    # It must be excluded before output rounding occurs.
    detail = sim.get_detailed_similarity_comparisons(
        results,
        "a",
        "b",
        min_similarity=0.0,
        max_similarity=0.333,
        spark=spark,
    )

    assert detail.isEmpty()
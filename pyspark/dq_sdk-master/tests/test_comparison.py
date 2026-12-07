"""Unit and integration tests for data_quality.comparison using PySpark."""

import pytest
from pyspark.sql import DataFrame

from data_quality import (
    compare_two_reports,
    reconcile_on_key,
    reconcile_with_auto_key,
    run_same_rules_on_two_datasets,
    DatasetComparator,
    get_reconciliation_diffs,
    DataQualityChecker,
)


# -------- Shared test helper --------

def _not_null_id_rules_runner(df, results):
    """Run an expectation using the caller's mutable results list."""
    checker = DataQualityChecker(df, dataset_name="")
    checker.results = results
    checker.expect_column_values_to_not_be_null("id")


# -------- reconcile_on_key --------

def test_reconcile_on_key_identical_dfs_100_match(spark):
    df = spark.createDataFrame(
        [
            (1, "a", 10),
            (2, "b", 20),
            (3, "c", 30),
        ],
        schema="id long, name string, val long",
    )

    results = []

    summary = reconcile_on_key(
        df,
        df.select("*"),
        "id",
        results,
        right_name="B",
    )

    assert summary["join_quality"]["match_rate_left_pct"] == 100.0
    assert summary["join_quality"]["match_rate_right_pct"] == 100.0
    assert summary["join_quality"]["only_in_left"] == 0
    assert summary["join_quality"]["only_in_right"] == 0
    assert summary["join_quality"]["matched_pairs"] == 3
    assert set(summary["columns_compared"]) == {"name", "val"}
    assert summary["overall_match_rate"] == pytest.approx(100.0)

    join_result = next(
        result
        for result in results
        if result["rule"] == "join quality"
    )
    assert join_result["dimension"] == "Consistency"

    column_results = [
        result
        for result in results
        if result["rule"] == "reconcile vs B"
    ]

    assert len(column_results) == 2

    for result in column_results:
        assert result["success_rate"] == pytest.approx(100.0)
        assert result["details"] == {
            "total": 3,
            "passed": 3,
            "failed": 0,
        }


def test_reconcile_on_key_one_diff_correct_rate(spark):
    df_left = spark.createDataFrame(
        [(1, 10), (2, 20), (3, 30)],
        schema="id long, x long",
    )
    df_right = spark.createDataFrame(
        [(1, 10), (2, 99), (3, 30)],
        schema="id long, x long",
    )

    results = []

    summary = reconcile_on_key(
        df_left,
        df_right,
        "id",
        results,
        right_name="R",
    )

    assert summary["join_quality"]["matched_pairs"] == 3

    column_results = [
        result
        for result in results
        if result["rule"] == "reconcile vs R"
        and result["column"] == "x"
    ]

    assert len(column_results) == 1
    assert column_results[0]["success_rate"] == pytest.approx(
        round(2 / 3 * 100, 1)
    )
    assert column_results[0]["details"] == {
        "total": 3,
        "passed": 2,
        "failed": 1,
    }


def test_reconcile_on_key_only_in_one_side(spark):
    df_left = spark.createDataFrame(
        [(1, 10), (2, 20), (3, 30)],
        schema="id long, x long",
    )
    df_right = spark.createDataFrame(
        [(1, 10), (3, 30)],
        schema="id long, x long",
    )

    results = []

    summary = reconcile_on_key(
        df_left,
        df_right,
        "id",
        results,
    )

    quality = summary["join_quality"]

    assert quality["left_key_count"] == 3
    assert quality["right_key_count"] == 2
    assert quality["matched_pairs"] == 2
    assert quality["only_in_left"] == 1
    assert quality["only_in_right"] == 0
    assert quality["match_rate_left_pct"] == pytest.approx(
        round(2 / 3 * 100, 1)
    )


def test_reconcile_on_key_multi_column_key(spark):
    df_left = spark.createDataFrame(
        [
            (1, 10, 100),
            (1, 20, 200),
            (2, 10, 300),
        ],
        schema="a long, b long, x long",
    )
    df_right = spark.createDataFrame(
        [
            (1, 10, 100),
            (1, 20, 200),
            (2, 10, 999),
        ],
        schema="a long, b long, x long",
    )

    results = []

    summary = reconcile_on_key(
        df_left,
        df_right,
        ["a", "b"],
        results,
        right_name="R",
    )

    assert summary["join_quality"]["matched_pairs"] == 3

    column_results = [
        result
        for result in results
        if result["rule"] == "reconcile vs R"
        and result["column"] == "x"
    ]

    assert len(column_results) == 1
    assert column_results[0]["success_rate"] == pytest.approx(
        round(2 / 3 * 100, 1)
    )


def test_reconcile_on_key_include_similarity(spark):
    df_left = spark.createDataFrame(
        [(1, "Alice"), (2, "Bob")],
        schema="id long, name string",
    )
    df_right = spark.createDataFrame(
        [(1, "Alice"), (2, "Bob")],
        schema="id long, name string",
    )

    results = []

    reconcile_on_key(
        df_left,
        df_right,
        "id",
        results,
        include_similarity=True,
        similarity_threshold=0.8,
    )

    similarity_results = [
        result
        for result in results
        if "similarity" in result["rule"]
    ]

    assert len(similarity_results) == 1
    assert similarity_results[0]["dimension"] == "Consistency"
    assert similarity_results[0]["success_rate"] == pytest.approx(
        100.0
    )
    assert similarity_results[0]["details"] == {
        "total": 2,
        "above_threshold": 2,
        "similarity_threshold": 0.8,
        "average_similarity": 1.0,
    }


def test_reconcile_on_key_missing_key_raises(spark):
    df_left = spark.createDataFrame(
        [(1, 10)],
        schema="id long, x long",
    )
    df_right = spark.createDataFrame(
        [(1, 10)],
        schema="other long, x long",
    )

    results = []

    with pytest.raises(ValueError, match=r"'id'.*missing"):
        reconcile_on_key(
            df_left,
            df_right,
            "id",
            results,
        )

    assert results == []


def test_reconcile_on_key_no_matching_keys(spark):
    df_left = spark.createDataFrame(
        [(1, 10)],
        schema="id long, x long",
    )
    df_right = spark.createDataFrame(
        [(2, 20)],
        schema="id long, x long",
    )

    results = []

    summary = reconcile_on_key(
        df_left,
        df_right,
        "id",
        results,
    )

    assert summary["join_quality"]["matched_pairs"] == 0
    assert summary["columns_compared"] == []
    assert summary["overall_match_rate"] == 0
    assert len(results) == 1
    assert results[0]["rule"] == "join quality"


def test_reconcile_on_key_both_null_values_match(spark):
    df_left = spark.createDataFrame(
        [(1, None), (2, 20)],
        schema="id long, x long",
    )
    df_right = spark.createDataFrame(
        [(1, None), (2, 99)],
        schema="id long, x long",
    )

    results = []

    reconcile_on_key(
        df_left,
        df_right,
        "id",
        results,
        right_name="R",
    )

    result = next(
        result
        for result in results
        if result["rule"] == "reconcile vs R"
    )

    assert result["success_rate"] == pytest.approx(50.0)
    assert result["details"] == {
        "total": 2,
        "passed": 1,
        "failed": 1,
    }


def test_reconcile_on_key_duplicate_keys_preserve_many_to_many(spark):
    df_left = spark.createDataFrame(
        [(1, 10), (1, 20)],
        schema="id long, x long",
    )
    df_right = spark.createDataFrame(
        [(1, 10), (1, 20)],
        schema="id long, x long",
    )

    results = []

    summary = reconcile_on_key(
        df_left,
        df_right,
        "id",
        results,
        right_name="R",
    )

    # One distinct matched key produces four joined row pairs.
    assert summary["join_quality"]["matched_pairs"] == 1

    result = next(
        result
        for result in results
        if result["rule"] == "reconcile vs R"
    )

    assert result["details"] == {
        "total": 4,
        "passed": 2,
        "failed": 2,
    }
    assert result["success_rate"] == pytest.approx(50.0)


# -------- get_reconciliation_diffs --------

def test_get_reconciliation_diffs(spark):
    df_left = spark.createDataFrame(
        [(1, 10), (2, 20)],
        schema="id long, x long",
    )
    df_right = spark.createDataFrame(
        [(1, 10), (2, 99)],
        schema="id long, x long",
    )

    diffs = get_reconciliation_diffs(
        df_left,
        df_right,
        "id",
        "x",
    )

    assert isinstance(diffs, DataFrame)
    assert diffs.columns == ["id", "value_left", "value_right"]

    rows = diffs.collect()

    assert len(rows) == 1
    assert rows[0]["id"] == 2
    assert rows[0]["value_left"] == 20
    assert rows[0]["value_right"] == 99


def test_get_reconciliation_diffs_identical_is_empty(spark):
    df = spark.createDataFrame(
        [(1, 10), (2, 20)],
        schema="id long, x long",
    )

    diffs = get_reconciliation_diffs(
        df,
        df.select("*"),
        "id",
        "x",
    )

    assert isinstance(diffs, DataFrame)
    assert diffs.count() == 0
    assert diffs.columns == ["id", "value_left", "value_right"]


def test_get_reconciliation_diffs_multi_column_key(spark):
    df_left = spark.createDataFrame(
        [(1, 10, 100), (1, 20, 200)],
        schema="a long, b long, x long",
    )
    df_right = spark.createDataFrame(
        [(1, 10, 100), (1, 20, 999)],
        schema="a long, b long, x long",
    )

    rows = get_reconciliation_diffs(
        df_left,
        df_right,
        ["a", "b"],
        "x",
    ).collect()

    assert len(rows) == 1
    assert rows[0]["key"] == "1|20"
    assert rows[0]["value_left"] == 200
    assert rows[0]["value_right"] == 999


def test_get_reconciliation_diffs_null_is_not_literal_sentinel(spark):
    df_left = spark.createDataFrame(
        [(1, None)],
        schema="id long, x string",
    )
    df_right = spark.createDataFrame(
        [(1, "__NA__")],
        schema="id long, x string",
    )

    rows = get_reconciliation_diffs(
        df_left,
        df_right,
        "id",
        "x",
    ).collect()

    assert len(rows) == 1
    assert rows[0]["value_left"] is None
    assert rows[0]["value_right"] == "__NA__"


# -------- reconcile_with_auto_key --------

def test_reconcile_with_auto_key_picks_shared_unique_key(spark):
    df_left = spark.createDataFrame(
        [("O1", 10), ("O2", 20), ("O3", 30)],
        schema="order_id string, x long",
    )
    df_right = spark.createDataFrame(
        [("O2", 11), ("O3", 20), ("O4", 30)],
        schema="order_id string, x long",
    )

    results = []

    summary = reconcile_with_auto_key(
        df_left,
        df_right,
        results,
        right_name="R",
    )

    # Both columns qualify; original shared-column order breaks ties.
    assert summary["auto_key_column"] == "order_id"
    assert summary["join_quality"]["matched_pairs"] == 2
    assert any(
        result["rule"] == "join quality"
        for result in results
    )


def test_reconcile_with_auto_key_raises_when_no_candidate_key(spark):
    df_left = spark.createDataFrame(
        [(1, 1), (1, 1), (1, 1)],
        schema="k long, x long",
    )
    df_right = spark.createDataFrame(
        [(1, 1), (1, 1), (1, 1)],
        schema="k long, x long",
    )

    results = []

    with pytest.raises(ValueError, match="infer a key column"):
        reconcile_with_auto_key(
            df_left,
            df_right,
            results,
        )

    assert results == []


# -------- compare_two_reports --------

def test_compare_two_reports_deltas():
    report_a = {
        "key_metrics": {
            "overall_health_score": 80.0,
            "per_dimension_scores": {
                "Completeness": 80.0,
                "Uniqueness": 80.0,
            },
        },
        "detailed_results": [
            {
                "column": "id",
                "rule": "not null",
                "success_rate": 80.0,
            },
            {
                "column": "id",
                "rule": "unique",
                "success_rate": 80.0,
            },
        ],
    }
    report_b = {
        "key_metrics": {
            "overall_health_score": 90.0,
            "per_dimension_scores": {
                "Completeness": 90.0,
                "Uniqueness": 90.0,
            },
        },
        "detailed_results": [
            {
                "column": "id",
                "rule": "not null",
                "success_rate": 90.0,
            },
            {
                "column": "id",
                "rule": "unique",
                "success_rate": 90.0,
            },
        ],
    }

    diff = compare_two_reports(report_a, report_b)

    assert diff["overall_health_score_a"] == 80.0
    assert diff["overall_health_score_b"] == 90.0
    assert diff["delta"] == 10.0

    assert diff["per_dimension_diffs"]["Completeness"] == {
        "score_a": 80.0,
        "score_b": 90.0,
        "delta": 10.0,
    }

    by_rule = {
        (result["column"], result["rule"]): result
        for result in diff["per_rule_diffs"]
    }

    assert len(by_rule) == 2
    assert by_rule[("id", "not null")]["delta"] == 10.0
    assert by_rule[("id", "unique")]["delta"] == 10.0


# -------- run_same_rules_on_two_datasets --------

def test_run_same_rules_on_two_datasets_returns_two_reports(sample_df):
    df_b = sample_df.select("*")

    report_a, report_b = run_same_rules_on_two_datasets(
        sample_df,
        df_b,
        _not_null_id_rules_runner,
        dataset_name_a="A",
        dataset_name_b="B",
    )

    assert "error" not in report_a
    assert "error" not in report_b
    assert report_a["metadata"]["dataset_name"] == "A"
    assert report_b["metadata"]["dataset_name"] == "B"

    assert report_a["key_metrics"]["total_records"] == 5
    assert report_b["key_metrics"]["total_records"] == 5
    assert report_a["key_metrics"]["total_rules_executed"] == 1
    assert report_b["key_metrics"]["total_rules_executed"] == 1

    diff = compare_two_reports(report_a, report_b)

    assert diff["overall_health_score_a"] == pytest.approx(100.0)
    assert diff["overall_health_score_b"] == pytest.approx(100.0)
    assert diff["delta"] == pytest.approx(0.0)


# -------- DatasetComparator --------

def test_dataset_comparator_reconcile(spark):
    df_a = spark.createDataFrame(
        [(1, 10), (2, 20)],
        schema="id long, x long",
    )
    df_b = spark.createDataFrame(
        [(1, 10), (2, 20)],
        schema="id long, x long",
    )

    comparator = DatasetComparator(
        df_a,
        df_b,
        "id",
        name_a="A",
        name_b="B",
    )

    summary = comparator.reconcile()

    assert summary["join_quality"]["matched_pairs"] == 2
    assert summary["overall_match_rate"] == pytest.approx(100.0)
    assert any(
        result["rule"] == "join quality"
        for result in comparator.results
    )


def test_dataset_comparator_run_same_rules(sample_df):
    df_b = sample_df.select("*")

    comparator = DatasetComparator(
        sample_df,
        df_b,
        "id",
        name_a="A",
        name_b="B",
    )

    report_a, report_b = comparator.run_same_rules(
        _not_null_id_rules_runner
    )

    assert report_a["metadata"]["dataset_name"] == "A"
    assert report_b["metadata"]["dataset_name"] == "B"

    comparison_report = comparator.get_comparison_report(
        _not_null_id_rules_runner
    )

    assert comparison_report["overall_health_score_a"] == (
        pytest.approx(100.0)
    )
    assert comparison_report["overall_health_score_b"] == (
        pytest.approx(100.0)
    )
    assert comparison_report["delta"] == pytest.approx(0.0)
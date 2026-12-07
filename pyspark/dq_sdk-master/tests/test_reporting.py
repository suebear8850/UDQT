"""Unit and integration tests for PySpark-based data_quality.reporting."""

import csv
import json

import pytest

from data_quality import reporting as rep


def _read_csv(path):
    """Read a small report CSV and return its header and records."""
    with path.open("r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        rows = list(reader)
        return reader.fieldnames, rows


# -------- Unit: get_comprehensive_results --------

def test_get_comprehensive_results_structure(sample_df, sample_results):
    out = rep.get_comprehensive_results(
        sample_df,
        sample_results,
        "TestDataset",
        [],
        title="Test Report",
    )

    required_sections = {
        "metadata",
        "key_metrics",
        "overall_data_quality",
        "critical_data_elements",
        "other_fields",
        "column_type_distribution",
        "rule_execution_summary",
        "detailed_results",
    }

    assert required_sections <= out.keys()

    metrics = out["key_metrics"]

    assert metrics["per_dimension_scores"] == {
        "Completeness": 100.0,
        "Uniqueness": 100.0,
    }
    assert metrics["overall_health_score"] == pytest.approx(100.0)
    assert metrics["total_records"] == sample_df.count()
    assert metrics["total_columns"] == len(sample_df.columns)
    assert metrics["total_cells"] == 20
    assert metrics["null_cells"] == 0
    assert metrics["data_completeness_rate"] == pytest.approx(100.0)

    assert out["metadata"]["dataset_name"] == "TestDataset"
    assert out["metadata"]["title"] == "Test Report"
    assert out["detailed_results"] == sample_results


def test_get_comprehensive_results_df_none_returns_error():
    out = rep.get_comprehensive_results(
        None,
        [],
        "X",
        [],
        title="T",
    )

    assert "error" in out
    assert "dataframe" in out["error"].lower()


def test_overall_health_score_is_mean_of_dimension_scores(sample_df):
    """Overall health averages dimension scores, not individual rules."""
    results_two_dims = [
        {
            "column": "id",
            "rule": "not null",
            "success_rate": 80.0,
            "details": {},
            "dimension": "Completeness",
        },
        {
            "column": "name",
            "rule": "unique",
            "success_rate": 100.0,
            "details": {},
            "dimension": "Uniqueness",
        },
    ]

    out = rep.get_comprehensive_results(
        sample_df,
        results_two_dims,
        "DS",
        [],
        title="T",
    )

    assert out["key_metrics"]["per_dimension_scores"] == {
        "Completeness": 80.0,
        "Uniqueness": 100.0,
    }
    assert out["key_metrics"]["overall_health_score"] == (
        pytest.approx(90.0)
    )


def test_dimensions_filter_restricts_scoring(sample_df, sample_results):
    out = rep.get_comprehensive_results(
        sample_df,
        sample_results,
        "DS",
        [],
        title="T",
        dimensions_filter=["Completeness"],
    )

    assert out["key_metrics"]["per_dimension_scores"] == {
        "Completeness": 100.0
    }
    assert out["key_metrics"]["overall_health_score"] == (
        pytest.approx(100.0)
    )

    # Filtering scores must not discard executed-rule details.
    assert out["key_metrics"]["total_rules_executed"] == 2
    assert len(out["detailed_results"]) == 2


def test_not_applicable_rules_do_not_reduce_dimension_scores(sample_df):
    results = [
        {
            "column": "id",
            "rule": "not null",
            "success_rate": 100.0,
            "details": {},
            "dimension": "Completeness",
        },
        {
            "column": "name",
            "rule": "matches regex",
            "success_rate": None,
            "details": {"total": 0, "excluded": 5},
            "dimension": "Validity",
        },
    ]

    out = rep.get_comprehensive_results(
        sample_df,
        results,
        "DS",
        [],
    )

    assert out["key_metrics"]["per_dimension_scores"] == {
        "Completeness": 100.0
    }
    assert out["key_metrics"]["overall_health_score"] == (
        pytest.approx(100.0)
    )

    summary = out["rule_execution_summary"]

    assert summary["total_rules"] == 2
    assert summary["excellent_rules"] == 1
    assert summary["poor_rules"] == 0
    assert summary["not_applicable_rules"] == 1
    assert summary["health_percentages"]["excellent"] == 50.0
    assert summary["health_percentages"]["not_applicable"] == 50.0


def test_explicit_critical_columns_override_automatic_detection(
    sample_df,
    sample_results,
):
    out = rep.get_comprehensive_results(
        sample_df,
        sample_results,
        "DS",
        ["id"],
    )

    assert out["critical_data_elements"]["count"] == 1
    assert out["critical_data_elements"]["columns"][0]["name"] == "id"

    assert {
        info["name"] for info in out["other_fields"]["columns"]
    } == {"name", "score", "date"}


def test_numeric_statistics_and_nan_null_counts(spark):
    df = spark.createDataFrame(
        [(1.0,), (2.0,), (3.0,), (None,), (float("nan"),)],
        schema="x double",
    )

    out = rep.get_comprehensive_results(
        df,
        [],
        "NumericDS",
        ["x"],
    )

    metrics = out["key_metrics"]
    info = out["critical_data_elements"]["columns"][0]

    assert metrics["total_records"] == 5
    assert metrics["null_cells"] == 2
    assert metrics["data_completeness_rate"] == pytest.approx(60.0)

    assert info["data_type"] == "Decimal"
    assert info["total_count"] == 5
    assert info["null_count"] == 2
    assert info["distinct_count"] == 3
    assert info["completeness"] == pytest.approx(60.0)
    assert info["uniqueness"] == pytest.approx(60.0)
    assert info["mean"] == pytest.approx(2.0)
    assert info["median"] == pytest.approx(2.0)
    assert info["std"] == pytest.approx(1.0)
    assert info["min"] == pytest.approx(1.0)
    assert info["max"] == pytest.approx(3.0)


def test_comprehensive_results_with_no_rules(sample_df):
    out = rep.get_comprehensive_results(
        sample_df,
        [],
        "DS",
        [],
    )

    assert out["key_metrics"]["total_rules_executed"] == 0
    assert out["key_metrics"]["per_dimension_scores"] == {}
    assert out["key_metrics"]["overall_health_score"] == 0
    assert out["detailed_results"] == []


def test_comprehensive_results_empty_dataframe(spark):
    df = spark.createDataFrame(
        [],
        schema="id long, name string",
    )

    out = rep.get_comprehensive_results(df, [], "EmptyDS", [])

    assert "error" not in out
    assert out["key_metrics"]["total_records"] == 0
    assert out["key_metrics"]["total_cells"] == 0
    assert out["key_metrics"]["null_cells"] == 0
    assert out["key_metrics"]["data_completeness_rate"] == 0


# -------- Unit: flatten_comprehensive_results --------

def test_flatten_comprehensive_results(sample_df, sample_results):
    comprehensive = rep.get_comprehensive_results(
        sample_df,
        sample_results,
        "DS",
        [],
        title="T",
    )

    flat = rep.flatten_comprehensive_results(comprehensive)

    assert "timestamp" in flat
    assert flat["dataset_name"] == "DS"
    assert flat["title"] == "T"
    assert flat["total_records"] == sample_df.count()
    assert flat["overall_health_score"] == pytest.approx(100.0)

    assert "critical_avg_completeness" in flat
    assert "other_avg_completeness" in flat
    assert flat["dimension_score_Completeness"] == 100.0
    assert flat["dimension_score_Uniqueness"] == 100.0
    assert flat["not_applicable_rules_count"] == 0
    assert flat["not_applicable_rules_percentage"] == 0


# -------- Integration: save_* to tmp_path --------

def test_save_comprehensive_results_to_csv(
    sample_df,
    sample_results,
    tmp_path,
):
    csv_path = tmp_path / "history.csv"

    saved_paths = rep.save_comprehensive_results_to_csv(
        sample_df,
        sample_results,
        "TestDS",
        [],
        title="T",
        csv_filename=str(csv_path),
        include_field_summary=False,
    )

    assert saved_paths == (str(csv_path), str(csv_path))
    assert csv_path.is_file()
    assert not (tmp_path / "history_field_details.csv").exists()

    header, rows = _read_csv(csv_path)

    assert "timestamp" in header
    assert "total_records" in header
    assert len(rows) == 1
    assert rows[0]["dataset_name"] == "TestDS"
    assert rows[0]["title"] == "T"
    assert int(rows[0]["total_records"]) == 5
    assert float(rows[0]["overall_health_score"]) == (
        pytest.approx(100.0)
    )


def test_save_comprehensive_results_to_csv_with_field_summary(
    sample_df,
    sample_results,
    tmp_path,
):
    csv_path = tmp_path / "main.csv"
    field_path = tmp_path / "main_field_details.csv"

    saved_paths = rep.save_comprehensive_results_to_csv(
        sample_df,
        sample_results,
        "DS",
        [],
        csv_filename=str(csv_path),
        include_field_summary=True,
    )

    assert saved_paths == (str(csv_path), str(field_path))
    assert csv_path.is_file()
    assert field_path.is_file()

    header, rows = _read_csv(field_path)

    assert "column_name" in header
    assert "data_type" in header
    assert len(rows) == len(sample_df.columns)
    assert {
        row["column_name"] for row in rows
    } == set(sample_df.columns)


def test_save_field_summary_to_csv(sample_df, tmp_path):
    path = tmp_path / "fields.csv"

    saved_path = rep.save_field_summary_to_csv(
        sample_df,
        "DS",
        [],
        title="T",
        csv_filename=str(path),
    )

    assert saved_path == str(path)
    assert path.is_file()

    header, rows = _read_csv(path)

    assert {
        "column_name",
        "data_type",
        "completeness",
        "is_critical",
    } <= set(header)

    assert len(rows) == len(sample_df.columns)
    assert {
        row["column_name"] for row in rows
    } == set(sample_df.columns)
    assert all(row["dataset_name"] == "DS" for row in rows)
    assert all(row["title"] == "T" for row in rows)


def test_save_comprehensive_results_appends_history(
    sample_df,
    sample_results,
    tmp_path,
):
    path = tmp_path / "history.csv"

    for title in ("First Run", "Second Run"):
        rep.save_comprehensive_results_to_csv(
            sample_df,
            sample_results,
            "DS",
            [],
            title=title,
            csv_filename=str(path),
            include_field_summary=False,
        )

    _, rows = _read_csv(path)

    assert len(rows) == 2
    assert [row["title"] for row in rows] == [
        "First Run",
        "Second Run",
    ]


def test_save_field_summary_appends_rows(sample_df, tmp_path):
    path = tmp_path / "fields.csv"

    for title in ("First Run", "Second Run"):
        rep.save_field_summary_to_csv(
            sample_df,
            "DS",
            [],
            title=title,
            csv_filename=str(path),
        )

    _, rows = _read_csv(path)

    assert len(rows) == 2 * len(sample_df.columns)

    for title in ("First Run", "Second Run"):
        assert sum(
            row["title"] == title for row in rows
        ) == len(sample_df.columns)


def test_csv_header_mismatch_raises(
    sample_df,
    sample_results,
    tmp_path,
):
    path = tmp_path / "history.csv"
    path.write_text(
        "incompatible_header\nexisting_value\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="CSV header mismatch"):
        rep.save_comprehensive_results_to_csv(
            sample_df,
            sample_results,
            "DS",
            [],
            csv_filename=str(path),
            include_field_summary=False,
        )

    # A rejected append must leave the existing file unchanged.
    assert path.read_text(encoding="utf-8") == (
        "incompatible_header\nexisting_value\n"
    )


def test_report_serializes_similarity_dataframe_as_metadata(sample_df):
    """
    Requires report_safe_value() and the reporting.py integration
    update supplied with similarity.py.
    """
    from data_quality.similarity import (
        analyze_column_similarity_levenshtein,
    )

    results = []

    analyze_column_similarity_levenshtein(
        sample_df,
        results,
        "name",
        "name",
    )

    out = rep.get_comprehensive_results(
        sample_df,
        results,
        "DS",
        [],
    )

    descriptor = out["detailed_results"][0]["details"][
        "detailed_comparisons"
    ]

    assert descriptor["storage"] == "spark_dataframe"
    assert "similarity_ratio" in descriptor["columns"]

    # Report serialization must not mutate the original results.
    assert results[0]["details"]["detailed_comparisons"].count() == 5

    json.dumps(out)
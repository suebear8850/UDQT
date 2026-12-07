"""End-to-end tests: PySpark checker workflows and CSV exports."""

import csv
import json

import pytest
from pyspark.sql import DataFrame

from data_quality import DataQualityChecker


def _read_csv_rows(path):
    """Read a small driver-local report CSV as dictionaries."""
    with path.open("r", newline="", encoding="utf-8") as csvfile:
        return list(csv.DictReader(csvfile))


@pytest.mark.e2e
def test_full_flow_with_csv(sample_df, tmp_path):
    c = DataQualityChecker(
        sample_df,
        dataset_name="E2E",
        critical_columns=["id"],
    )

    c.expect_column_values_to_not_be_null("id")
    c.expect_column_values_to_be_unique("id")

    c.analyze_column_similarity_levenshtein(
        "name",
        "name",
        similarity_threshold=0.8,
    )

    c.run_rules_from_json(
        {
            "expect_column_values_to_be_in_range": [
                {
                    "column": "score",
                    "min_val": 0,
                    "max_val": 100,
                }
            ]
        }
    )

    # Four checks were executed.
    assert len(c.results) == 4

    results_df = c.get_results()

    assert isinstance(results_df, DataFrame)
    assert results_df.count() == 4
    assert {
        "column",
        "rule",
        "success_rate",
        "dimension",
        "details",
    } <= set(results_df.columns)

    report = c.get_comprehensive_results(title="E2E Report")

    assert report["metadata"]["dataset_name"] == "E2E"
    assert report["metadata"]["title"] == "E2E Report"
    assert report["key_metrics"]["total_records"] == sample_df.count()
    assert report["key_metrics"]["total_rules_executed"] == 4
    assert report["key_metrics"]["overall_health_score"] == (
        pytest.approx(100.0)
    )
    assert len(report["detailed_results"]) == 4

    critical_fields = report["critical_data_elements"]

    assert critical_fields["count"] == 1
    assert critical_fields["columns"][0]["name"] == "id"

    # Requires the report_safe_value() integration updates supplied
    # with similarity.py. Reports must not contain live DataFrames.
    json.dumps(report)

    similarity_result = next(
        result
        for result in report["detailed_results"]
        if "levenshtein similarity" in result["rule"]
    )

    assert similarity_result["details"]["detailed_comparisons"][
        "storage"
    ] == "spark_dataframe"

    # The original checker still retains distributed row-level details.
    comparisons = c.get_detailed_similarity_comparisons(
        "name",
        "name",
    )

    assert isinstance(comparisons, DataFrame)
    assert comparisons.count() == 5

    # Export comprehensive history plus derived field details.
    history_path = tmp_path / "history.csv"
    field_path = tmp_path / "history_field_details.csv"

    saved_paths = c.save_comprehensive_results_to_csv(
        title="E2E",
        csv_filename=str(history_path),
        include_field_summary=True,
    )

    assert saved_paths == (
        str(history_path),
        str(field_path),
    )
    assert history_path.is_file()
    assert field_path.is_file()

    history_rows = _read_csv_rows(history_path)

    assert len(history_rows) == 1
    assert history_rows[0]["dataset_name"] == "E2E"
    assert history_rows[0]["title"] == "E2E"
    assert int(history_rows[0]["total_records"]) == 5
    assert int(history_rows[0]["total_rules_executed"]) == 4
    assert float(history_rows[0]["overall_health_score"]) == (
        pytest.approx(100.0)
    )

    field_rows = _read_csv_rows(field_path)

    assert len(field_rows) == len(sample_df.columns)
    assert {
        row["column_name"] for row in field_rows
    } == set(sample_df.columns)

    critical_rows = [
        row for row in field_rows
        if row["is_critical"] == "True"
    ]

    assert len(critical_rows) == 1
    assert critical_rows[0]["column_name"] == "id"

    # Export the standalone field summary.
    fields_path = tmp_path / "fields.csv"

    saved_field_path = c.save_field_summary_to_csv(
        csv_filename=str(fields_path)
    )

    assert saved_field_path == str(fields_path)
    assert fields_path.is_file()

    standalone_field_rows = _read_csv_rows(fields_path)

    assert len(standalone_field_rows) == len(sample_df.columns)
    assert {
        row["column_name"] for row in standalone_field_rows
    } == set(sample_df.columns)

    # Verify history exports append rather than overwrite.
    c.save_comprehensive_results_to_csv(
        title="E2E Second Run",
        csv_filename=str(history_path),
        include_field_summary=True,
    )

    appended_history_rows = _read_csv_rows(history_path)
    appended_field_rows = _read_csv_rows(field_path)

    assert len(appended_history_rows) == 2
    assert appended_history_rows[1]["title"] == "E2E Second Run"
    assert len(appended_field_rows) == 2 * len(sample_df.columns)


@pytest.mark.e2e
def test_suggestion_workflow_e2e(spark, tmp_path):
    """Generate suggestions, apply validations, report, and export."""
    df = spark.createDataFrame(
        [
            (1, "active", 10, "test@example.com"),
            (2, "inactive", 20, "user@domain.org"),
            (3, "pending", 30, "admin@site.net"),
            (4, "active", 40, "info@test.com"),
            (5, "inactive", 50, "contact@example.org"),
            (6, "pending", 60, "support@example.com"),
        ],
        schema=(
            "id long, status string, score long, email string"
        ),
    )

    c = DataQualityChecker(
        df,
        dataset_name="Suggestion E2E",
    )

    suggestions = c.generate_suggestions()

    assert isinstance(suggestions, list)
    assert suggestions

    required_keys = {
        "column",
        "method",
        "params",
        "confidence",
        "reason",
        "dimension",
    }

    for suggestion in suggestions:
        assert required_keys <= suggestion.keys()
        assert 0 <= suggestion["confidence"] <= 1

    # Verify representative suggestions for this controlled dataset.
    suggestion_keys = {
        (suggestion["column"], suggestion["method"])
        for suggestion in suggestions
    }

    assert (
        "id",
        "expect_column_values_to_be_unique",
    ) in suggestion_keys
    assert (
        "status",
        "expect_column_values_to_be_in_set",
    ) in suggestion_keys
    assert (
        "score",
        "expect_column_values_to_be_in_range",
    ) in suggestion_keys
    assert (
        "email",
        "expect_column_values_to_match_regex",
    ) in suggestion_keys

    result = c.suggest_and_apply(auto_apply=True)

    assert result["applied_count"] > 0
    assert len(c.results) == result["applied_count"]
    assert (
        len(result["applied_suggestions"])
        == result["applied_count"]
    )

    # All generated suggestions are valid for this fixture.
    assert result["applied_count"] == len(result["suggestions"])

    results_df = c.get_results()

    assert isinstance(results_df, DataFrame)
    assert results_df.count() == result["applied_count"]
    assert {
        "column",
        "rule",
        "dimension",
    } <= set(results_df.columns)

    report = c.get_comprehensive_results(
        title="Suggestion E2E Report"
    )

    assert report["metadata"]["dataset_name"] == "Suggestion E2E"
    assert report["key_metrics"]["total_records"] == 6
    assert report["key_metrics"]["total_rules_executed"] == (
        len(c.results)
    )
    assert len(report["detailed_results"]) == len(c.results)
    assert report["key_metrics"]["overall_health_score"] == (
        pytest.approx(100.0)
    )

    history_path = tmp_path / "suggestion_history.csv"
    field_path = tmp_path / "suggestion_history_field_details.csv"

    saved_paths = c.save_comprehensive_results_to_csv(
        title="Suggestion E2E",
        csv_filename=str(history_path),
        include_field_summary=True,
    )

    assert saved_paths == (
        str(history_path),
        str(field_path),
    )
    assert history_path.is_file()
    assert field_path.is_file()

    history_rows = _read_csv_rows(history_path)

    assert len(history_rows) == 1
    assert history_rows[0]["dataset_name"] == "Suggestion E2E"
    assert int(history_rows[0]["total_records"]) == 6
    assert int(history_rows[0]["total_rules_executed"]) == (
        result["applied_count"]
    )

    field_rows = _read_csv_rows(field_path)

    assert len(field_rows) == len(df.columns)
    assert {
        row["column_name"] for row in field_rows
    } == set(df.columns)
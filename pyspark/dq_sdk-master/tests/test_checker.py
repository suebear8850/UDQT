"""Unit and integration tests for the PySpark DataQualityChecker."""

import json
from datetime import datetime, timezone

import pytest
from pyspark.sql import DataFrame
from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from data_quality import DataQualityChecker


# -------- Unit: state and delegation --------

def test_constructor_stores_state(sample_df):
    c = DataQualityChecker(
        sample_df,
        dataset_name="MyDS",
        critical_columns=["id"],
    )

    assert c.df is sample_df
    assert c.spark is sample_df.sparkSession
    assert c.dataset_name == "MyDS"
    assert c.user_specified_critical_columns == ["id"]
    assert c.results == []


def test_set_get_dataset_name(sample_df):
    c = DataQualityChecker(sample_df)

    c.set_dataset_name("NewName")

    assert c.get_dataset_name() == "NewName"


def test_set_get_critical_columns(sample_df):
    c = DataQualityChecker(sample_df)

    c.set_critical_columns(["a", "b"])

    assert c.get_critical_columns() == ["a", "b"]


def test_get_critical_columns_returns_copy(sample_df):
    c = DataQualityChecker(sample_df, critical_columns=["id"])

    columns = c.get_critical_columns()
    columns.append("name")

    assert c.get_critical_columns() == ["id"]


def test_add_remove_critical_column(sample_df):
    c = DataQualityChecker(sample_df, critical_columns=["id"])

    c.add_critical_column("name")
    assert "name" in c.get_critical_columns()

    c.remove_critical_column("name")
    assert "name" not in c.get_critical_columns()


def test_add_critical_column_does_not_duplicate(sample_df):
    c = DataQualityChecker(sample_df, critical_columns=["id"])

    c.add_critical_column("id")

    assert c.get_critical_columns() == ["id"]


def test_expect_column_values_to_not_be_null_appends_result(sample_df):
    c = DataQualityChecker(sample_df)

    c.expect_column_values_to_not_be_null("id")

    assert len(c.results) == 1
    assert c.results[0]["rule"] == "not null"
    assert c.results[0]["column"] == "id"
    assert c.results[0]["success_rate"] == pytest.approx(100.0)


def test_get_results_returns_dataframe(sample_df):
    c = DataQualityChecker(sample_df)
    c.expect_column_values_to_not_be_null("id")

    df = c.get_results()

    assert isinstance(df, DataFrame)
    assert df.columns == [
        "column",
        "rule",
        "success_rate",
        "dimension",
        "details",
    ]

    rows = df.collect()

    assert len(rows) == 1
    assert rows[0]["column"] == "id"
    assert rows[0]["rule"] == "not null"
    assert rows[0]["success_rate"] == pytest.approx(100.0)


def test_get_results_details_are_json(sample_df):
    c = DataQualityChecker(sample_df)
    c.expect_column_values_to_not_be_null("id")

    rows = c.get_results().collect()

    assert len(rows) == 1
    assert json.loads(rows[0]["details"]) == {
        "total": 5,
        "passed": 5,
        "failed": 0,
    }


def test_get_results_empty_has_explicit_schema(sample_df):
    c = DataQualityChecker(sample_df)

    df = c.get_results()

    assert isinstance(df, DataFrame)
    assert df.count() == 0
    assert df.schema == c.RESULTS_SCHEMA
    assert isinstance(df.schema["success_rate"].dataType, DoubleType)
    assert isinstance(df.schema["details"].dataType, StringType)


def test_get_comprehensive_results_after_one_expectation(sample_df):
    c = DataQualityChecker(sample_df)
    c.expect_column_values_to_not_be_null("id")

    report = c.get_comprehensive_results(title="T")

    assert "key_metrics" in report
    assert "detailed_results" in report
    assert report["metadata"]["title"] == "T"
    assert report["key_metrics"]["total_records"] == 5
    assert len(report["detailed_results"]) == 1


# -------- JSON rules --------

def test_run_rules_from_json(sample_df):
    c = DataQualityChecker(sample_df)

    c.run_rules_from_json(
        {
            "expect_column_values_to_not_be_null": [
                {"column": "id"}
            ]
        }
    )

    assert len(c.results) == 1
    assert c.results[0]["rule"] == "not null"


def test_run_rules_from_json_unknown_expectation_no_crash(
    sample_df,
    capsys,
):
    c = DataQualityChecker(sample_df)

    c.run_rules_from_json(
        {"nonexistent_method": [{"column": "id"}]}
    )

    assert c.results == []
    assert "nonexistent_method not implemented" in (
        capsys.readouterr().out
    )


def test_run_rules_from_json_multiple_types(sample_df):
    """Run several expectation types through JSON-style configuration."""
    c = DataQualityChecker(sample_df)

    rules = {
        "expect_column_values_to_not_be_null": [
            {"column": "id"}
        ],
        "expect_column_values_to_be_unique": [
            {"column": "id"}
        ],
        "expect_column_values_to_be_in_set": [
            {
                "column": "name",
                "allowed_values": [
                    "Alice",
                    "Bob",
                    "Charlie",
                    "Dave",
                    "Eve",
                ],
            }
        ],
        "expect_column_values_to_be_in_range": [
            {
                "column": "score",
                "min_val": 0,
                "max_val": 100,
            }
        ],
    }

    c.run_rules_from_json(rules)

    assert len(c.results) == 4

    rule_names = {result["rule"] for result in c.results}

    assert "not null" in rule_names
    assert "unique" in rule_names
    assert "in allowed set" in rule_names
    assert any("in range" in name for name in rule_names)

    assert all(
        result["success_rate"] == pytest.approx(100.0)
        for result in c.results
    )


def test_run_rules_from_json_multiple_configs(sample_df):
    """Run multiple configurations for each expectation type."""
    c = DataQualityChecker(sample_df)

    rules = {
        "expect_column_values_to_not_be_null": [
            {"column": "id"},
            {"column": "name"},
        ],
        "expect_column_values_to_be_in_range": [
            {
                "column": "score",
                "min_val": 0,
                "max_val": 100,
            },
            {
                "column": "id",
                "min_val": 1,
                "max_val": 1000,
            },
        ],
    }

    c.run_rules_from_json(rules)

    assert len(c.results) == 4

    not_null_results = [
        result
        for result in c.results
        if result["rule"] == "not null"
    ]

    assert len(not_null_results) == 2
    assert {
        result["column"] for result in not_null_results
    } == {"id", "name"}


def test_run_rules_from_json_all_parameter_types(spark):
    """Exercise numeric, set, regex, date-range, and recency parameters."""
    schema = StructType(
        [
            StructField("id", LongType(), False),
            StructField("status", StringType(), False),
            StructField("score", LongType(), False),
            StructField("email", StringType(), False),
            StructField("created_at", TimestampType(), False),
            StructField("updated_at", TimestampType(), False),
        ]
    )

    rows = [
        (
            1,
            "active",
            10,
            "test@example.com",
            datetime(2024, 1, 1, tzinfo=timezone.utc),
            datetime(2024, 6, 1, tzinfo=timezone.utc),
        ),
        (
            2,
            "inactive",
            20,
            "user@domain.org",
            datetime(2024, 1, 2, tzinfo=timezone.utc),
            datetime(2024, 6, 2, tzinfo=timezone.utc),
        ),
        (
            3,
            "pending",
            30,
            "admin@site.net",
            datetime(2024, 1, 3, tzinfo=timezone.utc),
            datetime(2024, 6, 3, tzinfo=timezone.utc),
        ),
    ]

    df = spark.createDataFrame(rows, schema=schema)
    c = DataQualityChecker(df)

    rules = {
        "expect_column_values_to_not_be_null": [
            {"column": "id"}
        ],
        "expect_column_values_to_be_unique": [
            {"column": "id"}
        ],
        "expect_column_values_to_be_in_set": [
            {
                "column": "status",
                "allowed_values": [
                    "active",
                    "inactive",
                    "pending",
                ],
            }
        ],
        "expect_column_values_to_be_in_range": [
            {
                "column": "score",
                "min_val": 0,
                "max_val": 100,
            }
        ],
        "expect_column_values_to_match_regex": [
            {
                "column": "email",
                "pattern": (
                    r"^[a-zA-Z0-9._%+-]+@"
                    r"[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
                ),
            }
        ],
        "expect_column_values_to_be_in_date_range": [
            {
                "column": "created_at",
                "min_date": "2024-01-01",
                "max_date": "2024-12-31",
            }
        ],
        "expect_column_values_to_be_recent": [
            {
                "column": "updated_at",
                "max_age_days": 365,
                "reference_date": "2024-06-01",
            }
        ],
    }

    c.run_rules_from_json(rules)

    assert len(c.results) == 7
    assert all(
        result["success_rate"] == pytest.approx(100.0)
        for result in c.results
    )


def test_run_rules_from_json_empty_dict(sample_df):
    c = DataQualityChecker(sample_df)

    c.run_rules_from_json({})

    assert c.results == []


def test_run_rules_from_json_empty_lists(sample_df):
    c = DataQualityChecker(sample_df)

    c.run_rules_from_json(
        {
            "expect_column_values_to_not_be_null": [],
            "expect_column_values_to_be_unique": [],
        }
    )

    assert c.results == []


def test_run_rules_from_json_invalid_structure(sample_df):
    """
    Document the current TypeError for a dictionary where a list
    of configuration dictionaries is required.
    """
    c = DataQualityChecker(sample_df)

    with pytest.raises(TypeError):
        c.run_rules_from_json(
            {
                "expect_column_values_to_not_be_null": {
                    "column": "id"
                }
            }
        )


# -------- Auto-suggestion --------

def test_generate_suggestions_returns_list(sample_df):
    c = DataQualityChecker(sample_df)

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


def test_generate_suggestions_with_options(sample_df):
    c = DataQualityChecker(sample_df)

    suggestions = c.generate_suggestions(
        options={"null_rate_threshold": 0.5}
    )

    assert isinstance(suggestions, list)
    assert any(
        suggestion["column"] == "id"
        and suggestion["method"]
        == "expect_column_values_to_not_be_null"
        for suggestion in suggestions
    )


def test_generate_suggestions_specific_columns(sample_df):
    c = DataQualityChecker(sample_df)

    suggestions = c.generate_suggestions(columns=["id"])

    assert isinstance(suggestions, list)
    assert suggestions
    assert all(
        suggestion["column"] == "id"
        for suggestion in suggestions
    )


def test_apply_suggestions_adds_results(sample_df):
    c = DataQualityChecker(sample_df)

    suggestions = [
        {
            "column": "id",
            "method": "expect_column_values_to_not_be_null",
            "params": {},
            "confidence": 0.95,
            "reason": "Test",
            "dimension": "Completeness",
        }
    ]

    applied_count = c.apply_suggestions(
        suggestions,
        auto_apply=True,
    )

    assert applied_count == 1
    assert len(c.results) == 1
    assert c.results[0]["rule"] == "not null"


def test_apply_suggestions_selective(sample_df):
    """Apply low-confidence suggestions only when auto_apply=True."""
    suggestions = [
        {
            "column": "id",
            "method": "expect_column_values_to_not_be_null",
            "params": {},
            "confidence": 0.95,
            "reason": "High confidence",
            "dimension": "Completeness",
        },
        {
            "column": "id",
            "method": "expect_column_values_to_be_unique",
            "params": {},
            "confidence": 0.5,
            "reason": "Low confidence",
            "dimension": "Uniqueness",
        },
    ]

    c = DataQualityChecker(sample_df)

    applied_count = c.apply_suggestions(
        suggestions,
        auto_apply=False,
    )

    assert applied_count == 1
    assert len(c.results) == 1
    assert c.results[0]["rule"] == "not null"

    c2 = DataQualityChecker(sample_df)

    applied_count2 = c2.apply_suggestions(
        suggestions,
        auto_apply=True,
    )

    assert applied_count2 == 2
    assert len(c2.results) == 2


def test_apply_suggestions_empty_list(sample_df):
    c = DataQualityChecker(sample_df)

    assert c.apply_suggestions([]) == 0
    assert c.results == []


def test_suggest_and_apply_integration(spark):
    """Exercise the complete generation-and-application workflow."""
    df = spark.createDataFrame(
        [
            (1, "active"),
            (2, "inactive"),
            (3, "pending"),
            (4, "active"),
            (5, "inactive"),
            (6, "pending"),
        ],
        schema=StructType(
            [
                StructField("id", LongType(), False),
                StructField("status", StringType(), False),
            ]
        ),
    )
    c = DataQualityChecker(df)

    result = c.suggest_and_apply(auto_apply=False)

    assert {
        "suggestions",
        "applied_count",
        "applied_suggestions",
    } <= result.keys()

    assert isinstance(result["suggestions"], list)
    assert isinstance(result["applied_suggestions"], list)
    assert result["suggestions"]
    assert result["applied_count"] > 0
    assert len(c.results) == result["applied_count"]
    assert (
        len(result["applied_suggestions"])
        == result["applied_count"]
    )


def test_suggest_and_apply_only_tracks_successes(
    sample_df,
    monkeypatch,
    capsys,
):
    """Failed suggestions must not appear in applied_suggestions."""
    c = DataQualityChecker(sample_df)

    valid_suggestion = {
        "column": "id",
        "method": "expect_column_values_to_not_be_null",
        "params": {},
        "confidence": 0.95,
        "reason": "Valid suggestion",
        "dimension": "Completeness",
    }
    failing_suggestion = {
        "column": "missing_column",
        "method": "expect_column_values_to_not_be_null",
        "params": {},
        "confidence": 0.95,
        "reason": "Invalid column",
        "dimension": "Completeness",
    }

    monkeypatch.setattr(
        c,
        "generate_suggestions",
        lambda columns=None, options=None: [
            valid_suggestion,
            failing_suggestion,
        ],
    )

    result = c.suggest_and_apply(auto_apply=True)

    assert result["applied_count"] == 1
    assert result["applied_suggestions"] == [valid_suggestion]
    assert len(c.results) == 1
    assert "Failed to apply suggestion" in capsys.readouterr().out


def test_suggestions_integration_with_existing_expectations(sample_df):
    c = DataQualityChecker(sample_df)

    c.expect_column_values_to_not_be_null("id")
    initial_count = len(c.results)

    result = c.suggest_and_apply(auto_apply=True)

    assert result["applied_count"] > 0
    assert (
        len(c.results)
        == initial_count + result["applied_count"]
    )
    assert (
        len(result["applied_suggestions"])
        == result["applied_count"]
    )


# -------- Integration: multi-step, no disk --------

def test_multiple_expectations_and_get_comprehensive_results(sample_df):
    c = DataQualityChecker(sample_df)

    c.expect_column_values_to_not_be_null("id")
    c.expect_column_values_to_be_unique("id")
    c.expect_column_values_to_be_in_range("score", 0, 100)

    report = c.get_comprehensive_results()

    assert len(c.results) == 3
    assert report["key_metrics"]["total_rules_executed"] == 3
    assert report["key_metrics"]["overall_health_score"] == (
        pytest.approx(100.0)
    )
    assert len(report["detailed_results"]) == 3


def test_similarity_then_summary_table(sample_df):
    c = DataQualityChecker(sample_df)

    c.analyze_column_similarity_levenshtein(
        "id",
        "score",
        similarity_threshold=0.8,
    )

    table = c.get_similarity_summary_table()

    assert isinstance(table, DataFrame)

    rows = table.collect()

    assert len(rows) == 1
    assert rows[0]["Column_Pair"] == "id vs score"
    assert rows[0]["Total_Comparisons"] == 5
    assert rows[0]["Threshold_Used"] == pytest.approx(0.8)


def test_similarity_details_returns_spark_dataframe(sample_df):
    c = DataQualityChecker(sample_df)

    c.analyze_column_similarity_levenshtein("id", "score")

    details = c.get_detailed_similarity_comparisons(
        "id",
        "score",
    )

    assert isinstance(details, DataFrame)
    assert details.count() == 5
    assert details.columns == [
        "row_index",
        "value1",
        "value2",
        "distance",
        "similarity_ratio",
        "is_similar",
    ]


def test_similarity_get_results_uses_serializable_metadata(sample_df):
    """
    Requires report_safe_value() and the checker.py serialization
    update supplied with similarity.py.
    """
    c = DataQualityChecker(sample_df)
    c.analyze_column_similarity_levenshtein("id", "score")

    rows = c.get_results().collect()

    assert len(rows) == 1

    details = json.loads(rows[0]["details"])
    descriptor = details["detailed_comparisons"]

    assert descriptor["storage"] == "spark_dataframe"
    assert "similarity_ratio" in descriptor["columns"]

    # Serialization must not replace the original live DataFrame.
    assert isinstance(
        c.results[0]["details"]["detailed_comparisons"],
        DataFrame,
    )


def test_similarity_comprehensive_report_uses_metadata(sample_df):
    """
    Requires the reporting.py report_safe_value() update supplied
    with similarity.py.
    """
    c = DataQualityChecker(sample_df)
    c.analyze_column_similarity_levenshtein("id", "score")

    report = c.get_comprehensive_results()

    descriptor = report["detailed_results"][0]["details"][
        "detailed_comparisons"
    ]

    assert descriptor["storage"] == "spark_dataframe"

    # The report is serializable without collecting comparison rows.
    json.dumps(report)

    # Original checker results retain the distributed comparisons.
    assert isinstance(
        c.results[0]["details"]["detailed_comparisons"],
        DataFrame,
    )
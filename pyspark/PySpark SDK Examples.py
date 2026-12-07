# Databricks notebook source
# MAGIC %md
# MAGIC # Setup

# COMMAND ----------

# DBTITLE 1,[CEDN only] Install Markdown to Read HTML
pip install markdown

# COMMAND ----------

# DBTITLE 1,[CEDN only] Restart Python to Get Markdown
# MAGIC %restart_python

# COMMAND ----------

# DBTITLE 1,[CEDN only] Make sure the path points to dq_sdk-master / Import Data Quality
import sys
from pathlib import Path

import pyspark
from pyspark.sql import functions as F
import pyspark.pandas as ps

# Make sure the path points to dq_sdk-master
PROJECT_ROOT = Path(
    "/Workspace/Shared/DAFI Team/DAFI Workspace/Team-owned Notebooks/Chloe/UDQT App [MASTER]/dq_sdk-master"
)

PACKAGE_DIR = PROJECT_ROOT / "data_quality"

if not (PACKAGE_DIR / "__init__.py").is_file():
    raise FileNotFoundError(
        f"Cannot find the data_quality package at: {PACKAGE_DIR}. "
        "Check the workspace path and confirm the package files "
        "are saved as Python source files."
    )


project_path = str(PROJECT_ROOT)

if project_path in sys.path:
    sys.path.remove(project_path)

sys.path.insert(0, project_path)

import data_quality

from data_quality import *

from data_quality.suggestion import suggestions_to_json
from data_quality.similarity import (
    analyze_column_similarity_levenshtein,
    get_detailed_similarity_comparisons,
    get_similarity_summary_table,
)

print("UDQT loaded from:", data_quality.__file__)
print("PySpark version:", pyspark.__version__)
print("Spark session timezone:", spark.conf.get("spark.sql.session.timeZone"))

# COMMAND ----------

# DBTITLE 1,[Funhouse only] Import Funhouse
# MAGIC %skip
# MAGIC %run /setup_python

# COMMAND ----------

# DBTITLE 1,[Funhouse only] Import PySpark & Data Quality
# MAGIC %skip
# MAGIC import sys
# MAGIC from pathlib import Path
# MAGIC from pyspark.sql import SparkSession
# MAGIC
# MAGIC spark = (
# MAGIC     SparkSession.builder
# MAGIC     .master("local[1]")
# MAGIC     .appName("DataQualityGettingStarted")
# MAGIC     .config("spark.sql.session.timeZone", "EST")
# MAGIC     .getOrCreate()
# MAGIC )
# MAGIC
# MAGIC # Make sure the path points to dq_sdk-master
# MAGIC sys.path.insert(0, "/Workspace/Shared/DAFI Team/DAFI Workspace/Team-owned Notebooks/Larson/UDQT App/dq_sdk-master")
# MAGIC
# MAGIC from data_quality import *

# COMMAND ----------

# MAGIC %md
# MAGIC # Documentation

# COMMAND ----------

# DBTITLE 1,Readme Doc
displayHTML(get_readme_html())

# COMMAND ----------

# DBTITLE 1,Usage Doc
displayHTML(get_usage_html())

# COMMAND ----------

# DBTITLE 1,Architecture Doc
displayHTML(get_architecture_html())

# COMMAND ----------

# DBTITLE 1,Getting Started Doc
displayHTML(get_getting_started_html())

# COMMAND ----------

# DBTITLE 1,Pipeline Doc
displayHTML(get_pipeline_html())


# COMMAND ----------

# MAGIC %md
# MAGIC # Examples

# COMMAND ----------

# DBTITLE 1,Auto-suggestion
from data_quality import DataQualityChecker

# Step 1: Define a small DataFrame
df = spark.createDataFrame(
    [
        ("ORD-001", "C101", "North", 99.99, "a@example.com"),
        ("ORD-002", "C102", "South", 150.00, "b@test.org"),
        ("ORD-003", "C101", "East", 200.50, "c@example.com"),
        ("ORD-004", "C103", "North", -10.0, "invalid"),
        ("ORD-005", "C104", "West", 75.25, "e@example.com"),
        ("ORD-006", None, "South", 88.00, "f@test.org"),
    ],
    ["order_id", "customer_id", "region", "amount", "email"],
)


# Step 2: Create a checker and define suggestions
checker = DataQualityChecker(df, dataset_name="My Dataset")
suggestions = checker.generate_suggestions(
    columns=["order_id", "customer_id", "region", "amount", "email"],
)

for s in suggestions:
    print(f"  {s['column']}: {s['method']} — confidence {s['confidence']:.2f} — {s['reason']}")

# Apply auto-suggestion on all columns. See the Usage document for more details.
outcome = checker.suggest_and_apply(auto_apply=True)

print("\nRule Applied Count:", outcome["applied_count"])
print("Applied Suggestions", outcome["applied_suggestions"])


# Step 3: Return a PySpark DataFrame data quality result with one row per executed check.
results_df = checker.get_results()

results_df.select(
    "column",
    "rule",
    "success_rate",
    "dimension",
).show(truncate=False)

# Return a Python dictionary containing the comprehensive report.
report = checker.get_comprehensive_results(title="My Quality Report")

print("Key metrics:", report["key_metrics"])
print("Overall health:", report["key_metrics"]["overall_health_score"])
print("Dimension scores:", report["key_metrics"]["per_dimension_scores"])

# COMMAND ----------

# DBTITLE 1,Basic Validations - Completeness, Uniqueness, Validity (In set,In range)
from data_quality import DataQualityChecker

# Step 1: Define a small DataFrame
df = spark.createDataFrame(    
    [
        (1, "active", 85),
        (2, "inactive", 92),
        (3, "active", 78),
        (4, "active", 95),
        (5, "pending", 88),
    ],
    schema="id long, status string, score long",
)


# Step 2: Create a checker and run a few expectations
checker = DataQualityChecker(df, dataset_name="My Dataset", critical_columns=["id"])

checker.expect_column_values_to_not_be_null("id") # Completeness
checker.expect_column_values_to_be_unique("id") # Uniqueness
checker.expect_column_values_to_be_in_set("status", allowed_values=["active", "inactive", "pending"]) # Validity - In set
checker.expect_column_values_to_be_in_range("score", min_val=0, max_val=100) # Validity - In range


# Step 3: Return a PySpark DataFrame data quality result with one row per executed check.
results_df = checker.get_results()

results_df.select(
    "column",
    "rule",
    "success_rate",
    "dimension",
).show(truncate=False)

# Return a Python dictionary containing the comprehensive report.
report = checker.get_comprehensive_results(title="My Quality Report")

print("Key metrics:", report["key_metrics"])
print("Overall health:", report["key_metrics"]["overall_health_score"])
print("Dimension scores:", report["key_metrics"]["per_dimension_scores"])

# COMMAND ----------

# DBTITLE 1,Single-column Validations - Deeper Analysis
from data_quality import DataQualityChecker

# Step 1: Define a small DataFrame
df = spark.createDataFrame(
    [
        ("ORD-001", "C101", "North", 99.99, "a@example.com"),
        ("ORD-002", "C102", "South", 150.00, "b@test.org"),
        ("ORD-003", "C101", "East", 200.50, "c@example.com"),
        ("ORD-004", "C103", "North", -10.0, "invalid"),
        ("ORD-005", "C104", "West", 75.25, "e@example.com"),
        ("ORD-006", None, "South", 88.00, "f@test.org"),
    ],
    ["order_id", "customer_id", "region", "amount", "email"],
)


# Step 2: Create a checker and run a few expectations
checker = DataQualityChecker(df, dataset_name="Orders")

checker.expect_column_values_to_not_be_null("order_id") # Completeness
checker.expect_column_values_to_be_unique("order_id") # Uniqueness
checker.expect_column_values_to_not_be_null("customer_id") # Completeness
checker.expect_column_values_to_be_in_set("region", allowed_values=["North", "South", "East", "West"]) # Validity - In set
checker.expect_column_values_to_be_in_range("amount", 0, 1_000_000) # Validity - In range
checker.expect_column_values_to_match_regex("email", pattern=r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$") # Validity - Regex


# Step 3: Return a PySpark DataFrame data quality result with one row per executed check.
results_df = checker.get_results()

results_df.select(
    "column",
    "rule",
    "success_rate",
    "dimension",
).show(truncate=False)

# Return a Python dictionary containing the comprehensive report.
report = checker.get_comprehensive_results(title="My Quality Report")

print("Key metrics:", report["key_metrics"])
print("Overall health:", report["key_metrics"]["overall_health_score"])
print("Dimension scores:", report["key_metrics"]["per_dimension_scores"])

# COMMAND ----------

# DBTITLE 1,Multi-column Validations
from data_quality import DataQualityChecker

# Step 1: Define a small DataFrame
df = spark.createDataFrame(
    [
        ("Alice", "Smith", "Eng", "L1"),
        ("Bob", "Jones", "Eng", "L2"),
        ("Alice", "Smith", "Sales", "L1"),
        ("Charlie", "Brown", "Eng", "L2"),
    ],
    ["first_name", "last_name", "dept", "level"],
)


# Step 2: Create a checker and run a few expectations
checker = DataQualityChecker(df, dataset_name="Staff")

checker.expect_columns_values_to_be_unique(["first_name", "last_name"])  # Uniqueness
checker.expect_columns_values_to_be_in_sets(                             # Validity - In sets
    columns=["dept", "level"],
    allowed_values={"dept": ["Eng", "Sales", "HR"], "level": ["L1", "L2", "L3"]},
)


# Step 3: Return a PySpark DataFrame data quality result with one row per executed check.
results_df = checker.get_results()

results_df.select(
    "column",
    "rule",
    "success_rate",
    "dimension",
).show(truncate=False)

# Return a Python dictionary containing the comprehensive report.
report = checker.get_comprehensive_results(title="My Quality Report")

print("Key metrics:", report["key_metrics"])
print("Overall health:", report["key_metrics"]["overall_health_score"])
print("Dimension scores:", report["key_metrics"]["per_dimension_scores"])

# COMMAND ----------

# DBTITLE 1,Dates - Date Range and Recency
from data_quality import DataQualityChecker
from datetime import datetime

# Step 1: Define a small DataFrame
df = spark.createDataFrame(
    [
        (1, datetime(2024, 3, 1)),
        (2, datetime(2024, 6, 15)),
        (3, datetime(2024, 9, 20)),
        (4, datetime(2023, 1, 1)),
        (5, datetime(2025, 12, 31)),
    ],
    ["id", "event_date"],
)


# Step 2: Create a checker and run a few expectations
checker = DataQualityChecker(df, dataset_name="Events")

checker.expect_column_values_to_be_in_date_range("event_date", min_date="2024-01-01", max_date="2024-12-31")    # Date Validity - In range
checker.expect_column_values_to_be_recent("event_date", max_age_days=365, reference_date=datetime(2024, 6, 1))  # Timeliness


# Step 3: Return a PySpark DataFrame data quality result with one row per executed check.
results_df = checker.get_results()

results_df.select(
    "column",
    "rule",
    "success_rate",
    "dimension",
).show(truncate=False)

# Return a Python dictionary containing the comprehensive report.
report = checker.get_comprehensive_results(title="My Quality Report")

print("Key metrics:", report["key_metrics"])
print("Overall health:", report["key_metrics"]["overall_health_score"])
print("Dimension scores:", report["key_metrics"]["per_dimension_scores"])

# COMMAND ----------

# DBTITLE 1,Pipeline Helpers - Schema, Volume, Stale Detection
from data_quality import DataQualityChecker
from datetime import datetime

# Show how to use the lower-level helpers that power the pipeline:
# - compare_schema: what changed between two snapshots
# - compare_volume: how row counts changed, and whether new data arrived
# - detect_identical_or_stale: basic stale-data heuristics

print("Pipeline helpers: schema, volume, stale detection")

# Step 1: Compare schemas between two DataFrames.
df_baseline = spark.createDataFrame(
    [
        (1, "a", 10),
        (2, "b", 20),
        (3, "c", 30),
    ],
    ["id", "name", "amount"],
)
df_current = spark.createDataFrame(
    [
        (1, "a", 10.0),
        (2, "b", 20.0),
        (3, "c", 30.0),
    ],
    ["id", "name", "score"],
)
out = compare_schema(df_baseline, df_current, check_dtypes=False)
print("Schema diff (no dtypes):")
print("  added:", out["added"])
print("  removed:", out["removed"])
print("  type_changes:", out["type_changes"])


# Step 2: Optionally include dtype changes in the schema diff.
out_with_dtypes = compare_schema(df_baseline, df_current, check_dtypes=True)
print("\nSchema diff (with dtypes):")
print("  added:", out_with_dtypes["added"])
print("  removed:", out_with_dtypes["removed"])
print("  type_changes:", out_with_dtypes["type_changes"])


# Step 3: Compare volume with and without a date column to detect new data.
df_baseline = spark.createDataFrame(
    [
        (1, datetime(2024, 1, 1)),
        (2, datetime(2024, 1, 2)),
        (3, datetime(2024, 1, 3)),
    ],
    ["id", "updated"],
)
df_current = spark.createDataFrame(
    [
        (1, datetime(2024, 1, 1)),
        (2, datetime(2024, 1, 2)),
        (3, datetime(2024, 1, 3)),
        (4, datetime(2024, 1, 4)),
        (5, datetime(2024, 1, 5)),
    ],
    ["id", "updated"],
)
out = compare_volume(df_baseline, df_current, date_column=None)
print("\nVolume (no date column):")
print("  row_count_baseline:", out["row_count_baseline"])
print("  row_count_current:", out["row_count_current"])
print("  pct_change:", out["pct_change"])
print("  no_new_data:", out["no_new_data"])

out_with_date = compare_volume(df_baseline, df_current, date_column="updated")
print("\nVolume (with date_column='updated'):")
print("  no_new_data:", out_with_date["no_new_data"])

df_stale = spark.createDataFrame(
    [
        (1, datetime(2024, 1, 1)),
        (2, datetime(2024, 1, 2)),
        (3, datetime(2024, 1, 3)),
    ],
    ["id", "updated"],
)
out_stale = compare_volume(df_baseline, df_stale, date_column="updated")
print("\nVolume when current has same max date as baseline:")
print("  no_new_data:", out_stale["no_new_data"])


# Step 4: Use stale detection to spot identical or suspiciously similar datasets.
df_b = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
        (3, 30),
    ],
    ["id", "x"],
)
df_c = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
        (3, 30),
    ],
    ["id", "x"],
)
out = detect_identical_or_stale(df_b, df_c, key_column="id")
print("\nIdentical key set (same id's):")
print("  identical:", out["identical"])
print("  stale_warning:", out["stale_warning"])
print("  reason:", out["reason"])

df_c_diff = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
        (4, 40),
    ],
    ["id", "x"],
)
out_diff = detect_identical_or_stale(df_b, df_c_diff, key_column="id")
print("\nDifferent key set (current has id=4 instead of 3):")
print("  stale_warning:", out_diff["stale_warning"])

df_same_rows_no_key = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
        (3, 30),
    ],
    ["id", "x"],
)
out_no_key = detect_identical_or_stale(df_b, df_same_rows_no_key, key_column=None)
print("\nSame row count, no key column:")
print("  stale_warning:", out_no_key["stale_warning"])
print("  reason:", out_no_key["reason"])

# COMMAND ----------

# DBTITLE 1,Full Pipeline Check with compare_snapshots
from data_quality import DataQualityChecker

# Full pipeline check with compare_snapshots

print("compare_snapshots (full pipeline check)")


def _rules_runner(df, results_list):
    c = DataQualityChecker(df, dataset_name="")
    c.df = df
    c.results = results_list
    c.expect_column_values_to_not_be_null("id")
    c.expect_column_values_to_be_unique("id")
    c.expect_column_values_to_be_in_set("status", allowed_values=["active", "inactive"])


df_baseline = spark.createDataFrame(
    [
        (1, "active"),
        (2, "inactive"),
        (3, "active"),
    ],
    ["id", "status"],
)
df_current = spark.createDataFrame(
    [
        (1, "active"),
        (2, "inactive"),
        (3, "active"),
        (4, "active"),
    ],
    ["id", "status"],
)
result = compare_snapshots(
    df_baseline,
    df_current,
    _rules_runner,
    min_overall_health=80,
    fail_on_volume_drop_pct=-50,
    warn_on_stale=True,
    stale_key_column="id",
)
print("compare_snapshots (passing):")
print("  passed:", result["passed"])
print("  warnings:", result["warnings"])
print("  volume:", result["volume"])
print("  below_threshold:", result["below_threshold"])

df_baseline = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
    ],
    ["id", "old_col"],
)
df_current = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
    ],
    ["id", "new_col"],
)


def _rules_runner_id_only(df, results_list):
    c = DataQualityChecker(df, dataset_name="")
    c.df = df
    c.results = results_list
    c.expect_column_values_to_not_be_null("id")


result = compare_snapshots(
    df_baseline,
    df_current,
    _rules_runner_id_only,
    fail_on_schema_change=True,
    warn_on_stale=False,
)
print("\ncompare_snapshots (fail_on_schema_change=True):")
print("  passed:", result["passed"])
print("  warnings:", result["warnings"])
print("  schema_changes:", result["schema_changes"])

df_baseline = spark.createDataFrame(
    [
        (1, "active"),
        (2, "active"),
        (3, "active"),
        (4, "active"),
        (5, "active"),
    ],
    ["id", "status"],
)
df_current = spark.createDataFrame(
    [
        (1, "active"),
        (2, "active"),
    ],
    ["id", "status"],
)
result = compare_snapshots(
    df_baseline,
    df_current,
    _rules_runner_id_only,
    fail_on_volume_drop_pct=-30,
    warn_on_stale=False,
)
print("\ncompare_snapshots (fail_on_volume_drop_pct=-30):")
print("  passed:", result["passed"])
print("  volume.pct_change:", result["volume"]["pct_change"])
print("  warnings:", result["warnings"])

df_baseline = spark.createDataFrame(
    [
        (1, "active"),
        (2, "active"),
        (3, "active"),
    ],
    ["id", "status"],
)
df_current = spark.createDataFrame(
    [
        (1, "active"),
        (2, "inactive"),
        (None, "active"),
    ],
    ["id", "status"],
)
result = compare_snapshots(
    df_baseline,
    df_current,
    _rules_runner_id_only,
    min_overall_health=100.0,
    warn_on_stale=False,
)
print("\ncompare_snapshots (min_overall_health=100, current has null id):")
print("  passed:", result["passed"])
print("  below_threshold:", result["below_threshold"])
print("  warnings:", result["warnings"])

df_baseline = spark.createDataFrame(
    [
        (1, "active"),
        (2, "inactive"),
        (3, "active"),
    ],
    ["id", "status"],
)
df_current = spark.createDataFrame(
    [
        (1, "active"),
        (2, "inactive"),
        (3, "active"),
    ],
    ["id", "status"],
)
result = compare_snapshots(
    df_baseline,
    df_current,
    _rules_runner,
    warn_on_stale=True,
    stale_key_column="id",
)
print("\ncompare_snapshots (identical data -> stale warning):")
print("  passed:", result["passed"])
print("  stale:", result["stale"])
print("  warnings:", result["warnings"])

# COMMAND ----------

# DBTITLE 1,CSV Paths and Multi-snapshot Comparisons
from data_quality import DataQualityChecker
import os
import tempfile

# CSV paths and multi-snapshot comparisons

print("CSV paths, load_dataframe, and compare_snapshots_multi")


def _rules_runner_for_csv(df, results_list):
    c = DataQualityChecker(df, dataset_name="")
    c.df = df
    c.results = results_list
    c.expect_column_values_to_not_be_null("id")


with tempfile.TemporaryDirectory() as tmpdir:
    baseline_path = os.path.join(tmpdir, "baseline.csv")
    current_path = os.path.join(tmpdir, "current.csv")

    df_baseline = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
        (3, 30),
    ],
    ["id", "x"],
    )

    df_current = spark.createDataFrame(
        [
            (1, 10),
            (2, 20),
            (3, 30),
            (4, 40),
        ],
        ["id", "x"],
    )
    df_baseline.write.mode("overwrite").option("header", True).csv(baseline_path)
    df_current.write.mode("overwrite").option("header", True).csv(current_path)

    result = compare_snapshots(
        baseline_path,
        current_path,
        _rules_runner_for_csv,
        warn_on_stale=False,
    )
    print("compare_snapshots with CSV paths:")
    print("  passed:", result["passed"])
    print("  volume:", result["volume"])

df_from_memory = spark.createDataFrame(
    [
        (1,),
        (2,),
    ],
    ["a"],
)
assert load_dataframe(df_from_memory) is df_from_memory

df_week1 = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
        (3, 30),
    ],
    ["id", "x"],
)
df_week2 = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
        (3, 30),
        (4, 40),
    ],
    ["id", "x"],
)
df_week3 = spark.createDataFrame(
    [
        (1, 10),
        (2, 20),
        (3, 30),
        (4, 40),
        (5, 50),
    ],
    ["id", "x"],
)
multi_consecutive = compare_snapshots_multi(
    [df_week1, df_week2, df_week3],
    _rules_runner_for_csv,
    mode="consecutive",
    warn_on_stale=False,
)
print("\ncompare_snapshots_multi (mode='consecutive'):")
print("  passed:", multi_consecutive["passed"])
print("  number of pair results:", len(multi_consecutive["results"]))
print(
    "  first pair baseline_label:",
    multi_consecutive["results"][0]["baseline_label"],
    "current_label:",
    multi_consecutive["results"][0]["current_label"],
)
print(
    "  second pair baseline_label:",
    multi_consecutive["results"][1]["baseline_label"],
    "current_label:",
    multi_consecutive["results"][1]["current_label"],
)

multi_baseline = compare_snapshots_multi(
    [df_week1, df_week2, df_week3],
    _rules_runner_for_csv,
    mode="baseline",
    warn_on_stale=False,
)
print("\ncompare_snapshots_multi (mode='baseline'):")
print("  passed:", multi_baseline["passed"])
print("  number of pair results:", len(multi_baseline["results"]))
print(
    "  both pairs have baseline_index=0:",
    all(r["baseline_index"] == 0 for r in multi_baseline["results"]),
)

df_b = spark.createDataFrame(
    [
        (1, 0),
        (2, 1),
        (3, 2),
        (4, 3),
        (5, 4),
    ],
    ["id", "x"],
)
df_c = spark.createDataFrame(
    [
        (1, 0),
        (2, 1),
    ],
    ["id", "x"],
)
result_defaults = compare_snapshots(
    df_b,
    df_c,
    _rules_runner_for_csv,
    use_default_thresholds=True,
    warn_on_stale=False,
)
print("\ncompare_snapshots (use_default_thresholds=True, no explicit thresholds):")
print("  passed:", result_defaults["passed"])
print("  volume pct_change:", result_defaults["volume"]["pct_change"])
print("  (default fail_on_volume_drop_pct=-25; -60% triggers fail)")

# COMMAND ----------

# DBTITLE 1,JSON Rules and suggestions_to_json
from data_quality import *
from data_quality.suggestion import suggestions_to_json
import json

# Demonstrate generating suggestions, converting to JSON-like rules, and running them.

# Step 1: Define a small DataFrame
df = spark.createDataFrame(    
    [
        (1, "active", 85),
        (2, "inactive", 92),
        (3, "active", 78),
        (4, "active", 95),
        (5, "pending", 88),
    ],
    schema="id long, status string, score long",
)

# Step 2: Generate suggestions and convert them to JSON rules.
checker = DataQualityChecker(df, dataset_name="JSON Rules Demo")
suggestions = checker.generate_suggestions()
json_rules = suggestions_to_json(suggestions)

print("JSON-style rules derived from suggestions:")
print(json_rules)

# Step 3: Run the JSON rules and inspect results.
checker = DataQualityChecker(df, dataset_name="JSON Rules Demo (from JSON)")
checker.run_rules_from_json(json_rules)
results = checker.get_results()
print("\nValidation results from JSON rules:")
results[["column", "rule", "success_rate"]].show()

# COMMAND ----------

# DBTITLE 1,Cross-dataset Reconciliation and Comparison
from data_quality import *

# Show reconcile_on_key, DatasetComparator, run_same_rules_on_two_datasets, and compare_two_reports.

print("Cross-dataset reconciliation and comparison")

# Step 1: Create two toy datasets with overlapping and mismatched keys.
df_left = spark.createDataFrame(
    [
        ("O1", 100),
        ("O2", 200),
        ("O3", 300),
        ("O4", 400),
    ],
    ["order_id", "amount"],
)
df_right = spark.createDataFrame(
    [
        ("O2", 210),
        ("O3", 290),
        ("O4", 400),
        ("O5", 500),
    ],
    ["order_id", "amount"],
)
results_recon: list[dict] = []

# Step 2: Direct reconciliation on key.
summary = reconcile_on_key(
    df_left,
    df_right,
    key_column="order_id",
    results=results_recon,
    include_similarity=True,
    similarity_threshold=0.9,
    right_name="right",
)
print("Direct reconcile_on_key summary:")
print(summary)

diffs = get_reconciliation_diffs(df_left, df_right, key_column="order_id", column="amount")
print("\nRows where 'amount' differs between left and right:")
diffs.show(n=diffs.count(), truncate=False)

# Step 3: Auto-detect the key for quick exploration (optional convenience helper).
results_auto: list[dict] = []
auto_summary = reconcile_with_auto_key(
    df_left,
    df_right,
    results_auto,
    include_similarity=True,
    similarity_threshold=0.9,
    right_name="right",
)
print("\nreconcile_with_auto_key summary:")
print("  auto_key_column:", auto_summary["auto_key_column"])
print("  join_quality:", auto_summary["join_quality"])

# Step 4: Use DatasetComparator facade for the same reconciliation pattern.
comp = DatasetComparator(df_left, df_right, key_column="order_id", name_a="Left", name_b="Right")
comp_summary = comp.reconcile(include_similarity=True, similarity_threshold=0.9)
print("\nDatasetComparator reconcile summary:")
print(comp_summary)

# Step 5: Run the same rules on both datasets and compare reports.

def _recon_rules(df_rules, results_rules):
    c = DataQualityChecker(df_rules, dataset_name="")
    c.df = df_rules
    c.results = results_rules
    c.expect_column_values_to_not_be_null("order_id")
    c.expect_column_values_to_be_in_range("amount", 0, 1_000_000)


report_a, report_b = run_same_rules_on_two_datasets(
    df_left,
    df_right,
    _recon_rules,
    dataset_name_a="Left",
    dataset_name_b="Right",
)
comparison = compare_two_reports(report_a, report_b)

print("\ncompare_two_reports overall scores:")
print("  Left overall_health_score:", comparison["overall_health_score_a"])
print("  Right overall_health_score:", comparison["overall_health_score_b"])
print("  Delta:", comparison["delta"])
print("\nSample per-dimension diffs:")
for dim, info in list(comparison["per_dimension_diffs"].items())[:3]:
    print(f"  {dim}: {info}")
print("\n" + "=" * 80 + "\n")

# COMMAND ----------

# DBTITLE 1,Compare Health on Shared Columns Only
from data_quality import *

# A common scenario: two datasets share a few columns (e.g., a primary key) but have different schemas.
# You can still compare "like-for-like" health by running rules only on the shared columns.

print("Compare health on shared columns only")

df_a = spark.createDataFrame(
    [
        (1, "active", 100, "x"),
        (2, "inactive", 200, "y"),
        (3, "active", 150, "z"),
        (4, "active", 300, "w"),
    ],
    ["id", "status", "amount", "only_in_a"],
)
df_b = spark.createDataFrame(
    [
        (1, "active", 0.9, True),
        (2, "inactive", 0.7, False),
        (3, None, 0.8, True),
        (4, "active", 0.95, True),
    ],
    ["id", "status", "score", "only_in_b"],
)

shared_cols = sorted(set(df_a.columns) & set(df_b.columns))
print("Shared columns:", shared_cols)

# Step 1: Get "full" health for each dataset independently (each has its own schema).
checker_a = DataQualityChecker(df_a, dataset_name="A (full)")
checker_a.expect_column_values_to_not_be_null("id")
checker_a.expect_column_values_to_be_unique("id")
checker_a.expect_column_values_to_not_be_null("status")
report_a_full = checker_a.get_comprehensive_results(title="A full")

checker_b = DataQualityChecker(df_b, dataset_name="B (full)")
checker_b.expect_column_values_to_not_be_null("id")
checker_b.expect_column_values_to_be_unique("id")
checker_b.expect_column_values_to_not_be_null("status")
report_b_full = checker_b.get_comprehensive_results(title="B full")

print("\nFull health scores:")
print("  A overall_health_score:", report_a_full["key_metrics"]["overall_health_score"])
print("  B overall_health_score:", report_b_full["key_metrics"]["overall_health_score"])

# Step 2: Compare health using only shared columns by running the same rules on both datasets.
def _shared_rules(df_rules, results_rules):
    c = DataQualityChecker(df_rules, dataset_name="")
    c.df, c.results = df_rules, results_rules

    if "id" in shared_cols:
        c.expect_column_values_to_not_be_null("id")
        c.expect_column_values_to_be_unique("id")
    if "status" in shared_cols:
        c.expect_column_values_to_not_be_null("status")


report_a_shared, report_b_shared = run_same_rules_on_two_datasets(
    df_a,
    df_b,
    _shared_rules,
    dataset_name_a="A (shared-only)",
    dataset_name_b="B (shared-only)",
)
diff_shared = compare_two_reports(report_a_shared, report_b_shared)

print("\nShared-only health scores:")
print("  A(shared) overall_health_score:", diff_shared["overall_health_score_a"])
print("  B(shared) overall_health_score:", diff_shared["overall_health_score_b"])
print("  Delta:", diff_shared["delta"])
print("\nShared-only per-rule diffs (sample):")
for row in diff_shared["per_rule_diffs"][:5]:
    print(" ", row)

# COMMAND ----------

# DBTITLE 1,Similarity Summaries and Drill-down
from data_quality import *
from data_quality.similarity import (
    analyze_column_similarity_levenshtein,
    get_detailed_similarity_comparisons,
    get_similarity_summary_table,
)

# Demonstrate similarity analysis between two text columns and how to summarize it.

print("Similarity summaries and drill-down")

# Step 1: Create a DataFrame with two similar-but-not-identical text columns.
df = spark.createDataFrame(
    [
        ("Alice Smith", "Alice Smtih"),
        ("Bob Jones", "Bob Jones"),
        ("Charlie Brown", "Charlie B."),
        ("Daisy Ray", "Daisy Rae"),
    ],
    ["name_a", "name_b"],
)
results_sim: list[dict] = []

# Step 2: Run Levenshtein similarity analysis and append to results.
similarity_analysis = analyze_column_similarity_levenshtein(
    df,
    results_sim,
    "name_a",
    "name_b",
    similarity_threshold=0.8,
)
print("Similarity analysis summary dict:")
print({k: v for k, v in similarity_analysis.items() if k != "detailed_comparisons"})

# Step 3: Build a summary table and a filtered detailed view.
summary_table = get_similarity_summary_table(results_sim, similarity_threshold=0.8)
print("\nSimilarity summary table:")
summary_table.show(truncate=False)

filtered_detail = get_detailed_similarity_comparisons(
    results_sim,
    "name_a",
    "name_b",
    min_similarity=0.0,
    max_similarity=1.0,
)
print("\nDetailed comparisons (all rows, rounded):")
filtered_detail.show(truncate=False)

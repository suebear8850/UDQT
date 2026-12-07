# Getting Started with UDQT

Run validations, generate suggestions, and build data quality reports
from PySpark DataFrames.

## Installation

This version requires Spark / PySpark 3.5 or later and a compatible
Python and Java environment.

From the project root:

```bash
pip install -e .
```

If the project configuration does not declare PySpark as a dependency,
install it separately:

```bash
pip install "pyspark>=3.5"
```

In a managed Spark environment, use the environment's compatible Spark
installation rather than installing a conflicting version.

If you do not have a `pyproject.toml` or `setup.py`, add the project root
to `PYTHONPATH` or run your Python entry point from the project root so
`import data_quality` resolves.

## Create or Reuse a Spark Session

For a standalone local script:

```python
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .master("local[1]")
    .appName("DataQualityGettingStarted")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
```

In a Spark notebook or managed environment, reuse the session provided
by that environment.

The library does not create or stop Spark sessions automatically.

## First Example: Basic Validations

```python
from data_quality import DataQualityChecker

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

checker = DataQualityChecker(
    df,
    dataset_name="My Dataset",
    critical_columns=["id"],
)

checker.expect_column_values_to_not_be_null("id")
checker.expect_column_values_to_be_unique("id")
checker.expect_column_values_to_be_in_set(
    "status",
    allowed_values=["active", "inactive", "pending"],
)
checker.expect_column_values_to_be_in_range(
    "score",
    min_val=0,
    max_val=100,
)

# Return a PySpark DataFrame with one row per executed check.
results_df = checker.get_results()

results_df.select(
    "column",
    "rule",
    "success_rate",
    "dimension",
).show(truncate=False)

# Return a Python dictionary containing the comprehensive report.
report = checker.get_comprehensive_results(
    title="My Quality Report"
)

print(report["key_metrics"])
print(
    "Overall health:",
    report["key_metrics"]["overall_health_score"],
)
print(
    "Dimension scores:",
    report["key_metrics"]["per_dimension_scores"],
)
```

The four checks in this example should each report a 100% success rate.

Calling another expectation appends to the checker's existing results.
Create a new checker when you want a separate validation run.

## Load Your Own CSV

Replace the inline dataset with a Spark CSV read:

```python
df = (
    spark.read
    .option("header", True)
    .schema("id long, status string, score long")
    .csv("data/your_data.csv")
)

checker = DataQualityChecker(
    df,
    dataset_name="CSV Dataset",
)
```

The input path must be readable by your Spark environment.

You can also use the package helper:

```python
from data_quality import load_dataframe

df = load_dataframe(
    "data/your_data.csv",
    spark=spark,
    schema="id long, status string, score long",
)
```

Without an explicit schema, this helper defaults to `header=True` and
`inferSchema=True`. Its reader options use Spark CSV semantics, not
pandas `read_csv` arguments.

## Auto-Generate Validations

Analyze your data and inspect suggested rules before applying them:

```python
checker = DataQualityChecker(
    df,
    dataset_name="Suggestions Demo",
)

suggestions = checker.generate_suggestions()

for suggestion in suggestions:
    print(
        f"{suggestion['column']}: "
        f"{suggestion['method']} "
        f"(confidence: {suggestion['confidence']:.2f})"
    )

# Attempt only suggestions with confidence >= 0.8.
applied_count = checker.apply_suggestions(
    suggestions,
    auto_apply=False,
)

print("Suggestions successfully applied:", applied_count)

checker.get_results().select(
    "column",
    "rule",
    "success_rate",
).show(truncate=False)
```

Important distinctions:

- `generate_suggestions()` does not execute the suggested validations.
- `apply_suggestions(..., auto_apply=False)` applies suggestions with
  confidence of at least 0.8.
- `apply_suggestions(..., auto_apply=True)` attempts all supplied
  suggestions, regardless of confidence.
- Suggestions are inferred from observed data, not business requirements.
  Review them before using them in production.

To generate and apply suggestions in one call:

```python
outcome = checker.suggest_and_apply(
    auto_apply=False,
)

print(outcome["applied_count"])
print(outcome["applied_suggestions"])
```

This executes additional checks and appends their results.

## JSON Configuration

Define validations as a Python dictionary and execute them in one call:

```python
rules = {
    "expect_column_values_to_not_be_null": [
        {"column": "id"},
    ],
    "expect_column_values_to_be_unique": [
        {"column": "id"},
    ],
    "expect_column_values_to_be_in_set": [
        {
            "column": "status",
            "allowed_values": ["active", "inactive", "pending"],
        },
    ],
}

checker = DataQualityChecker(
    df,
    dataset_name="Configured Validations",
)

checker.run_rules_from_json(rules)

checker.get_results().show(truncate=False)
```

Despite its name, `run_rules_from_json()` accepts a dictionary, not a
serialized JSON string.

If you load rules from JSON text, parse it first:

```python
import json

rules = json.loads(json_text)
checker.run_rules_from_json(rules)
```

Here, `json_text` must contain your serialized rule configuration.

## Export Report History

```python
checker.save_comprehensive_results_to_csv(
    title="My Quality Report",
    csv_filename="data_quality_history.csv",
    include_field_summary=True,
)
```

This appends small report summaries to two driver-local files:

```text
data_quality_history.csv
data_quality_history_field_details.csv
```

Use a path accessible to the Python process running the Spark driver.
These helpers write single files using Python; they do not produce
distributed Spark CSV output directories.

Existing history files must have matching headers. If the report fields
change, use a new file or migrate the existing header. Concurrent writes
to the same history file are not coordinated.

## Understand the Return Types

| Call or attribute | Return type |
|---|---|
| `checker.results` | Python list of rule-result dictionaries |
| `checker.get_results()` | PySpark DataFrame |
| `checker.get_comprehensive_results()` | Python dictionary |
| `checker.generate_suggestions()` | Python list of suggestion dictionaries |
| `checker.get_similarity_summary_table()` | PySpark DataFrame |
| `checker.get_detailed_similarity_comparisons(...)` | PySpark DataFrame |

In `get_results()`, the `details` column contains JSON text.
In the original `checker.results` list, details remain Python objects;
similarity analysis may retain a distributed comparison DataFrame there.

Comprehensive reports replace live comparison DataFrames with descriptive
metadata rather than collecting their rows.

## Dates and Missing Values

Use a consistent Spark session timezone throughout your pipeline.

The migrated checks normalize floating-point NaN to null. Missing-value
handling otherwise depends on the rule:

- Single-column uniqueness excludes missing values.
- Multi-column uniqueness includes missing-value combinations.
- Single-column regex checks exclude nulls and blank strings.
- Date-range checks exclude missing or unparseable dates.
- Recency checks count missing or unparseable dates as failures.

Date parsing follows Spark's timestamp rules. For date-specific
suggestions, use date or timestamp columns rather than unparsed strings.

## Finish a Standalone Script

If your standalone script created and owns the Spark session, stop it
when finished:

```python
spark.stop()
```

Do not stop a shared notebook or platform-managed session unless you
intend to end it.

## Next Steps

- Run `python examples.py` from the project root for examples of:
  - Single-column and multi-column validations.
  - Suggestions and JSON rules.
  - Dataset reconciliation and similarity analysis.
  - Pipeline comparisons using DataFrames, CSV paths, and multiple snapshots.
- In an existing Spark notebook:

  ```python
  from examples import run_examples

  run_examples(spark)
  ```

  The temporary CSV section is intended for local execution. For a remote
  cluster, adapt it to use storage accessible to that cluster.

- Read the [full usage reference](USAGE.md).
- Review the [architecture](ARCHITECTURE.md).
- Consult the [validations and dimensions reference](VALIDATIONS_AND_DIMENSIONS.md).
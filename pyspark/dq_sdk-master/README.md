# PySpark Modularized Data Quality Checker

![Version](https://img.shields.io/badge/version-0.1.1-blue.svg)

Run data quality expectations, similarity analysis, and cross-dataset
comparisons on PySpark DataFrames. Generate validation suggestions, build
comprehensive reports, and compare dataset snapshots in ingestion pipelines.

## Requirements

- Apache Spark / PySpark 3.5 or later.
- A Python and Java environment compatible with your Spark version.
- An existing SparkSession when using the library.
- pytest for running the test suite.
- The optional `markdown` package for rendering documentation as HTML.

The library operates on `pyspark.sql.DataFrame`, not pandas DataFrames or
the pandas API on Spark.

## Install

From the project root:

```bash
pip install -e .
```

If your project configuration does not declare these dependencies, install
them separately:

```bash
pip install "pyspark>=3.5" pytest
```

For optional HTML documentation rendering:

```bash
pip install markdown
```

If you do not have a `pyproject.toml` or `setup.py`, add the project root
to `PYTHONPATH` or run your Python entry point from the project root so
`import data_quality` resolves.

In managed Spark environments, use the environment's compatible Spark
installation rather than installing a conflicting PySpark version.

## Quick Start

Create a Spark session in a standalone script, or reuse the session
provided by your notebook or platform:


```python
# Importing Data Quality
# Please make sure the PROJECT_ROOT path points to dq_sdk-master folder

import sys
from pathlib import Path

# Change path here
PROJECT_ROOT = Path(
    "/Workspace/.../dq_sdk-master"
)

assert (PROJECT_ROOT / "data_quality" / "__init__.py").is_file(), f"SDK not found at {PROJECT_ROOT}"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import data_quality
from data_quality import DataQualityChecker

spark.conf.set("spark.sql.session.timeZone", "UTC")
print("UDQT loaded from:", data_quality.__file__)
print("Spark:", spark.version, "| timezone:", spark.conf.get("spark.sql.session.timeZone"))

-------------------------------------------------------------------------------------------
# Using Data Quality

import data_quality
from data_quality import DataQualityChecker

df = spark.createDataFrame(
    [(1, "active", 25.0), (2, "inactive", 50.0), (3, "active", 75.0)],
    schema="id long, status string, score double",
)

checker = DataQualityChecker(df, dataset_name="My Dataset", critical_columns=["id"])
checker.expect_column_values_to_not_be_null("id")
checker.expect_column_values_to_be_unique("id")
checker.expect_column_values_to_be_in_set("status", allowed_values=["active", "inactive"])
checker.expect_column_values_to_be_in_range("score", min_val=0, max_val=100)

checker.get_results().show(truncate=False)
report = checker.get_comprehensive_results(title="Weekly Quality Report")
print(report["key_metrics"])

```

The library does not create or stop Spark sessions automatically.
The standalone sample-data script and pytest fixture manage their own sessions.

## Load CSV Data

Read directly with Spark when you need full control over input options:

```python
df = (
    spark.read
    .option("header", True)
    .schema("id long, status string, score double")
    .csv("data/your_data.csv")
)
```

Alternatively, use the package helper:

```python
from data_quality import load_dataframe

df = load_dataframe(
    "data/your_data.csv",
    spark=spark,
    schema="id long, status string, score double",
)
```

For paths, `load_dataframe()` defaults to `header=True` and
`inferSchema=True`. Providing a schema disables inference.

CSV options use Spark names and semantics, not pandas `read_csv`
arguments:

```python
df = load_dataframe(
    "data/your_data.tsv",
    spark=spark,
    sep="\t",
    encoding="UTF-8",
)
```

Passing an existing Spark DataFrame returns it unchanged. File paths and
URIs must be readable by your Spark environment.

## Run Expectations

Available checks include:

- Non-null values.
- Unique values.
- Membership in an allowed set.
- Python regular-expression matching.
- Inclusive numeric and date ranges.
- Date recency.
- Membership in reference values.
- Multi-column completeness, uniqueness, patterns, sets, and ranges.

Rules can also be supplied as a Python dictionary:

```python
checker.run_rules_from_json(
    {
        "expect_column_values_to_not_be_null": [
            {"column": "id"}
        ],
        "expect_column_values_to_be_in_range": [
            {"column": "score", "min_val": 0, "max_val": 100}
        ],
    }
)
```

Despite the method name, `run_rules_from_json()` accepts a dictionary.
Use `json.loads()` first when starting with serialized JSON text.

Calling additional checks appends results to the checker; it does not
replace previous results.

## Generate and Apply Suggestions

```python
suggestions = checker.generate_suggestions(
    columns=["id", "status", "score"],
    options={
        "null_rate_threshold": 0.05,
        "uniqueness_threshold": 0.95,
        "pattern_detection_enabled": True,
    },
)

# Apply suggestions with confidence >= 0.8.
applied_count = checker.apply_suggestions(
    suggestions,
    auto_apply=False,
)

# Generate suggestions and attempt all of them.
outcome = checker.suggest_and_apply(auto_apply=True)

print(outcome["applied_count"])
```

Suggestions are inferred from observed data, not a business contract.
Review them before using them as production requirements.

`auto_apply=False` still applies suggestions with confidence of at least
0.8; it does not mean "generate only." Call `generate_suggestions()` when
you do not want to execute checks.

String-pattern detection uses bounded samples. Numeric profiling and
cardinality calculations use Spark aggregations.

## Analyze Similarity

```python
analysis = checker.analyze_column_similarity_levenshtein(
    "name",
    "reference_name",
    similarity_threshold=0.8,
)

summary_df = checker.get_similarity_summary_table()

detail_df = checker.get_detailed_similarity_comparisons(
    "name",
    "reference_name",
    min_similarity=0.0,
    max_similarity=0.8,
)

summary_df.show(truncate=False)
detail_df.show(truncate=False)
```

Use column names that exist in your dataset.

Similarity is calculated as:

```text
1 - levenshtein_distance / max(length(value1), length(value2))
```

Two empty strings have similarity 1.0. Nulls and floating-point NaN are
converted to empty strings for this analysis.

Detailed comparisons remain a Spark DataFrame. Their `row_index` values
are generated identifiers, not stable business keys or pandas-style
positional indexes.

Comprehensive reports include descriptive metadata for distributed
comparison tables rather than collecting their rows.

## Compare Two Datasets

```python
from data_quality import DatasetComparator

comparator = DatasetComparator(
    df_a,
    df_b,
    key_column="id",
    name_a="Baseline",
    name_b="Current",
)

summary = comparator.reconcile(
    columns_to_compare=["status", "score"],
    include_similarity=False,
)

print(summary["join_quality"])
print(summary["overall_match_rate"])
```

`df_a` and `df_b` must be Spark DataFrames available in your environment.

Join-quality metrics count distinct, complete keys. Reconciliation metrics
operate on joined rows, so duplicate keys can produce many-to-many
comparisons.

Other helpers support:

- Automatic candidate-key selection.
- Field-level reconciliation differences.
- Running the same rules on both datasets.
- Comparing comprehensive report scores.

## Pipeline Integration

Compare a baseline snapshot with a current snapshot:

```python
from data_quality import compare_snapshots
from data_quality import expectations as exp

def rules_runner(df, results):
    exp.expect_column_values_to_not_be_null(df, results, "id")
    exp.expect_column_values_to_be_unique(df, results, "id")

outcome = compare_snapshots(
    df_baseline,
    df_current,
    rules_runner,
    min_overall_health=80,
    fail_on_volume_drop_pct=-25,
    fail_on_schema_change=True,
    warn_on_stale=True,
    stale_key_column="id",
)

if not outcome["passed"]:
    raise RuntimeError(outcome["warnings"])
```

Snapshots may also be CSV paths. Pass `spark=spark` and use
`read_csv_kwargs` for Spark CSV options when needed.

Use `compare_snapshots_multi()` to compare consecutive snapshots or
compare every snapshot against the first.

Important behavior:

- Thresholds are optional unless `use_default_thresholds=True`.
- Default thresholds are overall health >= 80 and volume change >= -25%.
- Stale-data detection produces warnings; it does not fail a comparison
  by itself.
- A `date_column` check fails the comparison when no newer valid
  timestamp is found.
- Added or removed columns fail when `fail_on_schema_change=True`.
- Type changes are reported when `schema_check_dtypes=True`, but remain
  warnings.
- Staleness is based on row counts and optional key overlap, not equality
  of every field value.

## Reports and CSV Exports

```python
checker.save_comprehensive_results_to_csv(
    title="Weekly Quality Report",
    csv_filename="data_quality_history.csv",
    include_field_summary=True,
)
```

This appends report history to:

```text
data_quality_history.csv
data_quality_history_field_details.csv
```

Export only field summaries with:

```python
checker.save_field_summary_to_csv(
    title="Weekly Quality Report",
    csv_filename="field_summary_history.csv",
)
```

These are small report exports written through Python on the Spark
driver. They are single CSV files, not distributed Spark CSV output
directories.

Use driver-accessible filesystem paths. URI-style object-storage paths
are not supported by these export helpers unless exposed through a
suitable filesystem mount.

Exports validate existing CSV headers. If the flattened report fields
change, use a new history file or migrate the existing header. Concurrent
writes to the same history file are not coordinated.

## Result Types and Scoring

- `checker.results`: Python list of rule-result dictionaries.
- `checker.get_results()`: PySpark DataFrame with `column`, `rule`,
  `success_rate`, `dimension`, and JSON-text `details`.
- `checker.get_comprehensive_results()`: Python report dictionary.
- Similarity summary and detail helpers: PySpark DataFrames.

The package uses six quality dimensions:

- Accuracy
- Completeness
- Consistency
- Timeliness
- Validity
- Uniqueness

Overall health is the mean of the rounded per-dimension rule scores.
Only dimensions with applicable numeric scores contribute. An optional
`dimensions_filter` restricts which dimensions contribute.

Column-profile quality scores are separate from expectation scores.
For example, profile uniqueness is distinct non-null values divided by
all rows, while the uniqueness expectation measures rows whose values
occur only once.

Rules with `success_rate=None` are treated as not applicable in reporting,
not as failed rules.

## Missing Values and Dates

- Floating-point NaN is normalized to null for profiling and checks.
- Single-column uniqueness excludes missing values.
- Multi-column uniqueness includes missing-value combinations.
- Single-column regex checks exclude nulls and blank strings.
- Multi-column regex checks treat nulls as failures.
- Date-range checks exclude missing or unparseable dates.
- Recency checks count missing or unparseable dates as failures.
- Future dates pass the current recency check.

Date parsing follows Spark's timestamp rules, not pandas' flexible date
inference. Use a consistent session timezone, for example:

```python
spark.conf.set("spark.sql.session.timeZone", "UTC")
```

Date-like string columns are not automatically classified as dates for
suggestion generation. Parse or cast them to a date/timestamp type first.

## Sample Data

Generate the sample CSV from the project root:

```bash
python scripts/generate_sample_data.py
```

The script starts a local Spark session and writes one file:

```text
data/sample_data.csv
```

It contains 1,000 rows and six columns:

- `id`: fully populated.
- `customer_id`, `region`, `status`, `amount`: approximately 90% populated.
- `notes`: entirely null.

## Tests

Run the test suite from the project root:

```bash
python -m pytest tests/ -v
```

Exclude end-to-end tests:

```bash
python -m pytest tests/ -v -m "not e2e"
```

Run only end-to-end tests:

```bash
python -m pytest tests/ -v -m e2e
```

The shared fixture in `tests/conftest.py` starts a local Spark session,
uses UTC, and stops the session after the test run.

Register the `e2e` marker in your existing pytest configuration if it is
not already registered.

Test filenames should follow pytest's discovery conventions, such as
`tests/test_suggestion.py`.

## Documentation

- [Getting started](docs/GETTING_STARTED.md)
- [Functionality and usage](docs/USAGE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Validations and dimensions](docs/VALIDATIONS_AND_DIMENSIONS.md)

Documentation helpers are available from the package:

```python
from data_quality import (
    print_docs_overview,
    get_getting_started_markdown,
    get_usage_html,
)

print_docs_overview()
print(get_getting_started_markdown())

# Requires the optional markdown package.
html = get_usage_html()
```

HTML helpers return strings in memory; they do not write HTML files.

The Markdown files and `get_getting_started_guide()` text must be updated
separately if they still contain pandas examples. Documentation helpers
do not translate their contents automatically.

## Demo

To see the UDQT SDK in action, run the **UDQT SDK Examples** notebook.

You can also run `examples.py` from the project root or paste its code into a Spark notebook. Your environment must support Spark DataFrames.


## Project Layout

```text
data_quality/
    __init__.py
    checker.py
    comparison.py
    dimensions.py
    docs_utils.py
    expectations.py
    getting_started.py
    pipeline.py
    reporting.py
    similarity.py
    suggestion.py
    utils.py

scripts/
    generate_sample_data.py

tests/
    conftest.py
    test_checker.py
    test_comparison.py
    test_e2e.py
    test_expectations.py
    test_pipeline.py
    test_reporting.py
    test_similarity.py
    test_suggestion.py
    test_utils.py

docs/
    ARCHITECTURE.md
    GETTING_STARTED.md
    USAGE.md
    VALIDATIONS_AND_DIMENSIONS.md

README.md
```

## Performance Notes

Dataset operations use Spark, but the package is not entirely
driver-free:

- Rule results and report dictionaries remain on the driver.
- Text classification and pattern inference collect bounded samples.
- Large reference datasets should be passed as one-column Spark
  DataFrames rather than large local collections.
- Numeric median and percentile calculations use exact aggregation.
- Profiling and repeated comparisons can trigger multiple Spark jobs.
- The library does not automatically cache datasets.
- Distributed similarity details are lazy and may be recomputed.
- Large dataset exports should use Spark's distributed writers rather
  than the report-history CSV helpers.
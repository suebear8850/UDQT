# Data Quality Tool Walkthrough

This walkthrough introduces the package structure, PySpark migration,
quality dimensions, validations, suggestions, runnable examples,
documentation, and testing.

It describes the implementation supplied during the migration. It does
not establish that the converted package has passed testing on every
target environment.

## 1. From a Single Script to a PySpark Package

The original implementation was organized around a single script,
`data_quality_checker.py`. Its responsibilities are now separated into
the `data_quality` package.

The migration retains many public method names but changes the dataset
execution model from pandas to PySpark.

```mermaid
flowchart LR
    Original["Single-script implementation"] --> Package["Modular data_quality package"]
    Package --> Checker["Stateful checker facade"]
    Package --> Validation["Validation and similarity"]
    Package --> Reporting["Profiling and reporting"]
    Package --> Comparison["Dataset and snapshot comparison"]
```

### Package Layout

| Module | Responsibility |
|---|---|
| `checker.py` | Hold dataset state and delegate checks, suggestions, similarity, and reporting. |
| `expectations.py` | Execute single-column and multi-column validations. |
| `similarity.py` | Calculate Levenshtein metrics and return distributed comparison details. |
| `reporting.py` | Build report dictionaries, flatten metrics, and export CSV history. |
| `suggestion.py` | Infer validation suggestions from observed data. |
| `comparison.py` | Reconcile datasets on keys and compare reports. |
| `pipeline.py` | Compare schemas, volumes, staleness, and quality thresholds across snapshots. |
| `utils.py` | Provide local helpers and single-column Spark profiling utilities. |
| `dimensions.py` | Define shared quality dimensions. |
| `docs_utils.py` | Load Markdown and render HTML strings. |
| `getting_started.py` | Provide the printable getting-started guide. |
| `__init__.py` | Expose the package-level public API. |

### Important Migration Changes

- Datasets are `pyspark.sql.DataFrame` objects.
- Result-table helpers return Spark DataFrames.
- Comprehensive reports remain Python dictionaries.
- Rule results remain a driver-side Python list.
- Profiling utilities accept single-column Spark DataFrames, not pandas
  Series.
- Detailed similarity comparisons remain distributed rather than becoming
  a Python list.
- Report-history exports remain single files written by Python on the
  driver.
- Dates and string conversions follow Spark behavior, which is not always
  identical to pandas.

See [Architecture](ARCHITECTURE.md) for dependency and data-flow details.

## 2. Start with a Spark Session

The converted package requires Spark / PySpark 3.5 or later and a compatible
Python and Java environment.

For a standalone local script:

```python
from pyspark.sql import SparkSession
from data_quality import DataQualityChecker

spark = (
    SparkSession.builder
    .master("local[1]")
    .appName("DataQualityWalkthrough")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

df = spark.createDataFrame(
    [
        (1, "active", 85),
        (2, "inactive", 92),
        (3, "pending", 78),
    ],
    schema="id long, status string, score long",
)

checker = DataQualityChecker(
    df,
    dataset_name="Walkthrough",
    critical_columns=["id"],
)

checker.expect_column_values_to_not_be_null("id")
checker.expect_column_values_to_be_unique("id")
checker.expect_column_values_to_be_in_set(
    "status",
    allowed_values=["active", "inactive", "pending"],
)
checker.expect_column_values_to_be_in_range("score", 0, 100)

checker.get_results().select(
    "column",
    "rule",
    "success_rate",
    "dimension",
).show(truncate=False)
```

In a managed notebook, reuse the provided Spark session.

The library does not create or stop sessions automatically. At the end of
a standalone script, stop the session only if that script owns it:

```python
spark.stop()
```

The remaining examples assume an active session and loaded datasets.

## 3. Quality Dimensions and Health Scores

Each rule is tagged with one of six dimensions.

| Dimension | Meaning |
|---|---|
| Accuracy | Values agree with reference data or expected representations. |
| Completeness | Required values are present. |
| Consistency | Related fields or datasets agree. |
| Timeliness | Dates satisfy recency requirements. |
| Validity | Values satisfy formats, sets, ranges, or constraints. |
| Uniqueness | Values or combinations avoid unintended duplication. |

### How Overall Health Is Calculated

```mermaid
flowchart TB
    Rules["Executed rule results"] --> Applicable["Applicable numeric success rates"]
    Applicable --> Group["Group by dimension"]
    Group --> DimensionScores["Mean score per dimension, rounded to 1 decimal"]
    DimensionScores --> Overall["Mean of contributing dimension scores"]
```

Overall health:

- Weights contributing dimensions equally.
- Omits dimensions without applicable numeric scores.
- Treats `success_rate=None` as not applicable, not poor.
- Can be restricted using `dimensions_filter`.

```python
report = checker.get_comprehensive_results(
    title="Walkthrough Report",
    dimensions_filter=["Completeness", "Uniqueness"],
)

print(report["key_metrics"]["per_dimension_scores"])
print(report["key_metrics"]["overall_health_score"])
```

Column-profile scores are separate from expectation scores. For example,
profile uniqueness counts distinct non-null values divided by all rows;
the uniqueness expectation measures rows whose values occur only once.

See [Validations and Dimensions](VALIDATIONS_AND_DIMENSIONS.md).

## 4. Validations and Similarity

The package supports several related workflows.

```mermaid
flowchart LR
    Checks["Data quality workflows"] --> Single["Single-column expectations"]
    Checks --> Multi["Multi-column expectations"]
    Checks --> Similarity["Within-dataset column similarity"]
    Checks --> Cross["Cross-dataset reconciliation"]
    Checks --> Pipeline["Snapshot pipeline checks"]
```

### Single-Column Expectations

- Not-null checks.
- Uniqueness.
- Allowed-set membership.
- Python regex matching.
- Numeric and date ranges.
- Recency.
- Reference membership.

### Multi-Column Expectations

- All selected values present.
- Unique value combinations.
- Per-column allowed sets.
- Per-column regex patterns.
- Per-column numeric ranges.

### Similarity and Dataset Comparison

- `DataQualityChecker` analyzes two columns within one DataFrame.
- `reconcile_on_key()` compares fields after joining two datasets.
- `DatasetComparator` wraps cross-dataset comparison helpers.
- Same-rules execution produces reports that can be compared by overall,
  dimension, and rule scores.

The checker delegates to expectations, similarity, suggestions, and
reporting. Cross-dataset comparison is exposed separately rather than as
a checker method.

### Rule Semantics Matter

The rules do not all use the same denominator:

- Single-column uniqueness excludes missing values.
- Multi-column uniqueness includes null-containing combinations.
- Single-column regex excludes nulls and blank strings.
- Date-range checks exclude missing or unparseable dates.
- Recency checks count missing or unparseable dates as failures.
- Future dates pass the current recency check.

Floating-point NaN is normalized to null.

Consult the validation reference before interpreting a success rate.

## 5. Auto-Suggestions and JSON Rules

Suggestions infer possible validations from observed data.

```mermaid
flowchart LR
    Data["Spark DataFrame"] --> Profile["Aggregates and bounded samples"]
    Profile --> Suggestions["Suggestion dictionaries"]
    Suggestions --> Review["Review methods, parameters, and confidence"]
    Review --> Apply["Apply selected suggestions"]
    Review --> Rules["Convert to rule dictionary"]
    Rules --> Execute["run_rules_from_json"]
```

### Generate, Review, and Apply

```python
checker = DataQualityChecker(df, dataset_name="Suggestions")

suggestions = checker.generate_suggestions()

for suggestion in suggestions:
    print(
        suggestion["column"],
        suggestion["method"],
        suggestion["confidence"],
        suggestion["reason"],
    )

applied_count = checker.apply_suggestions(
    suggestions,
    auto_apply=False,
)
```

`auto_apply=False` attempts suggestions with confidence of at least 0.8.
It does not mean “generate only.”

Use `generate_suggestions()` without applying anything when you want
review-only behavior.

### Convert to JSON-Compatible Rules

```python
import json
from data_quality.suggestion import suggestions_to_json

rules = suggestions_to_json(suggestions)
json_text = json.dumps(rules, indent=2)

configured_checker = DataQualityChecker(df)
configured_checker.run_rules_from_json(json.loads(json_text))
```

`suggestions_to_json()` returns a dictionary and does not filter by
confidence.

Generated suggestions are hypotheses, not business requirements.
Patterns use bounded samples, and numeric ranges reflect observed values.

## 6. Cross-Dataset and Pipeline Workflows

### Reconciliation

```python
from data_quality import DatasetComparator

comparator = DatasetComparator(
    df_left,
    df_right,
    key_column="id",
    name_a="Baseline",
    name_b="Current",
)

summary = comparator.reconcile(
    columns_to_compare=["status"],
    include_similarity=True,
)

print(summary["join_quality"])
print(summary["overall_match_rate"])
```

`df_left` and `df_right` must contain the referenced columns.

Join quality counts distinct complete keys. Field reconciliation counts
joined row pairs, so duplicate keys can produce many-to-many comparisons.

### Pipeline Decisions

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

print(outcome["passed"])
print(outcome["warnings"])
```

The pipeline returns a decision dictionary; your application decides
whether to alert, stop, or proceed.

Important behavior:

- Stale warnings alone do not fail a comparison.
- Staleness is based on row counts and optional key overlap, not full-row
  equality.
- No newer valid timestamp can fail the comparison when `date_column` is
  configured.
- Added/removed columns fail when `fail_on_schema_change=True`.
- Type changes remain warnings.
- Health thresholds apply to current scores, not automatically to the
  size of a baseline-to-current decline.
- Default thresholds apply only when explicitly enabled.

See [Usage](USAGE.md) for complete behavior.

## 7. Reports and CSV Output

```python
report = checker.get_comprehensive_results(
    title="Walkthrough Report"
)

print(report["key_metrics"])

checker.save_comprehensive_results_to_csv(
    title="Walkthrough Report",
    csv_filename="data_quality_history.csv",
    include_field_summary=True,
)
```

The export appends to:

```text
data_quality_history.csv
data_quality_history_field_details.csv
```

These are small driver-local report exports, not distributed dataset
exports.

### Result Representations

| Output | Representation |
|---|---|
| `checker.results` | Python list of rule dictionaries |
| `checker.get_results()` | Spark DataFrame with JSON-text `details` |
| Comprehensive report | Python dictionary |
| Similarity summary | Spark DataFrame |
| Similarity details | Spark DataFrame |

Similarity analysis retains a live detailed-comparison DataFrame in the
original results. Report serialization replaces that object with
descriptive metadata through `report_safe_value()`.

No automatic collection of all detailed comparison rows is required.

### Export Limitations

- Paths must be accessible to the Python driver.
- Existing CSV headers must match the exported fields.
- Changed flattened fields require a new file or header migration.
- Concurrent appends are not coordinated.
- Comprehensive and field-summary writes are not one atomic transaction.

Use Spark's distributed writers for large dataset exports.

## 8. Runnable Examples and Sample Data

### Main Examples

From the project root:

```bash
python examples.py
```

The converted script contains 16 sections covering:

| Sections | Topics |
|---|---|
| 0 | Documentation helpers |
| 1–4 | Basic, single-column, multi-column, and date validations |
| 5–6 | Reports and suggestions |
| 7–10 | Pipeline helpers, snapshot comparisons, CSV inputs, and thresholds |
| 11 | Suggestion-to-JSON rules |
| 12–13 | Reconciliation and shared-column report comparison |
| 14 | Similarity summaries and drill-down |
| 15 | Optional HTML documentation rendering |

The standalone entry point starts and stops a local Spark session.

In an existing notebook:

```python
from examples import run_examples

run_examples(spark)
```

This leaves the supplied session running.

The temporary CSV section assumes local execution. For remote clusters,
adapt it to use storage accessible to the cluster.

### Sample CSV

Generate a sample dataset with:

```bash
python scripts/generate_sample_data.py
```

It writes `data/sample_data.csv` with 1,000 rows and six columns:

- `id`: fully populated.
- `customer_id`, `region`, `status`, `amount`: approximately 90% populated.
- `notes`: entirely null.

### Other Demo Scripts

Scripts such as `run_demo.py`, `quick_start_example.py`, and
`run_analysis.py` must be reviewed and migrated separately before being
presented as compatible with this PySpark version.

Their commands and output paths are not verified by this walkthrough.

## 9. Documentation

Documentation sources are Markdown files.

- [README](../README.md): installation, overview, and quick start.
- [Getting Started](GETTING_STARTED.md): first validation workflow.
- [Usage](USAGE.md): complete functionality and operational behavior.
- [Architecture](ARCHITECTURE.md): modules, dependencies, and execution model.
- [Validations and Dimensions](VALIDATIONS_AND_DIMENSIONS.md): rule semantics.

### In-Memory HTML

```python
from data_quality import (
    print_docs_overview,
    get_usage_html,
    get_architecture_html,
)

print_docs_overview()

usage_html = get_usage_html()
architecture_html = get_architecture_html()
```

HTML rendering requires the optional `markdown` package:

```bash
pip install markdown
```

The helpers return HTML strings; they do not generate `.html` files on disk.
Links to pre-generated HTML files should only be added if a separate build
process actually produces them.

Documentation helpers load the source text as written. They do not
automatically convert remaining pandas examples.

Mermaid rendering depends on the viewer. The architecture HTML helper
enables Mermaid; this walkthrough does not currently have its own dedicated
package rendering helper.

## 10. Testing

The pytest suite lives in `tests/`.

### Coverage Areas

- Unit tests for utilities, expectations, similarity, suggestions, and
  checker behavior.
- Integration tests for reports, CSV exports, reconciliation, and pipeline
  comparison.
- End-to-end tests for complete validation and suggestion workflows.

Run the full suite:

```bash
python -m pytest tests/ -v
```

Exclude end-to-end tests:

```bash
python -m pytest tests/ -v -m "not e2e"
```

Run one test file:

```bash
python -m pytest tests/test_expectations.py -v
```

The shared fixture:

- Uses a local Spark session.
- Sets the session timezone to UTC.
- Uses reduced shuffle partitions for small datasets.
- Stops the session after the test run.

Keep the `e2e` marker registered in your pytest configuration.

The converted test files have been supplied, but successful execution
must be confirmed in your environment. No cross-platform or
multi-Python-version test matrix is established by these edits alone.

## 11. Runtime and Portability Boundaries

The converted implementation requires Spark, not merely Python.

### Local Development and CI

Use a compatible Python/Java/PySpark setup. The supplied standalone
examples and test fixture start local Spark sessions.

### Managed Spark Environments

Reuse the platform's Spark session and compatible runtime.

Install the package where both the driver and workers can access it when
Python UDFs are used. Use storage paths appropriate for the environment.

### Environments Without Spark

A Python-capable application, including a custom scripting or lookup
environment, is not automatically a supported execution target.

For example, running inside Splunk would require a suitable Spark runtime
or a separate integration with Spark. No such integration has been
provided or verified here.

### Dependencies

The converted core uses:

- Python's standard library.
- PySpark.

Optional tooling includes:

- `pytest` for tests.
- `markdown` for HTML rendering.

Pandas and NumPy are no longer required by the converted core modules.
Packaging metadata and unreviewed scripts must be checked separately for
remaining dependencies.

### Performance and Storage

- Dataset-scale checks use Spark operations.
- Text heuristics collect bounded samples.
- Numeric percentile calculations are exact.
- Reports and rule metadata remain on the driver.
- Repeated checks may trigger repeated Spark jobs.
- The library does not automatically cache datasets.
- Lazy DataFrames are not durable snapshots of changing sources.
- Dataset inputs must be Spark-accessible.
- Report-history output paths must be driver-accessible.

Python and Java support should be documented from the selected Spark
runtime and project configuration, not assumed from the original pandas
implementation.

## Summary

The package separates validation, similarity, suggestions, reporting,
reconciliation, and pipeline orchestration while moving dataset operations
to PySpark.

The migration preserves many entry points but changes important contracts:
Spark DataFrames replace pandas objects, similarity details remain
distributed, and report exports retain a driver-local single-file model.

Use the examples and tests to validate the complete workflow in your
target environment before treating the migration as production-ready.
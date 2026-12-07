# Data Quality Package — Architecture

## Overview

The `data_quality` package separates validation, profiling, similarity,
reporting, dataset comparison, suggestions, and pipeline integration.

Datasets are `pyspark.sql.DataFrame` objects. Expectation and analysis
functions generally accept `(df, results, ...)`, execute Spark operations,
and append rule-result dictionaries to a Python list.

`DataQualityChecker` holds state and delegates to these functions.
`DatasetComparator` provides a separate facade for cross-dataset comparison.

The package requires Spark 3.5 or later.

## Module Roles

| Module | Responsibility |
|---|---|
| `checker` | Stateful `DataQualityChecker` facade for expectations, similarity, suggestions, and reports. |
| `expectations` | Single-column and multi-column validation functions. |
| `similarity` | Native Spark Levenshtein analysis, aggregate summaries, and distributed row-level comparisons. |
| `suggestion` | Suggest validations from column counts, cardinality, numeric/date ranges, and sampled text patterns. |
| `comparison` | Key-based reconciliation, candidate-key suggestions, field differences, same-rules execution, and report comparison. |
| `pipeline` | CSV loading, schema and volume comparisons, stale-data heuristics, threshold evaluation, and multi-snapshot comparison. |
| `reporting` | Comprehensive report dictionaries, flattened report rows, and driver-local CSV history exports. |
| `utils` | Column normalization, Python Levenshtein functions, Spark column classification, quality scoring, critical-element detection, and report-safe value conversion. |
| `dimensions` | Shared quality-dimension definitions. |
| `docs_utils` | Read Markdown documentation and render HTML strings on demand. |
| `getting_started` | Provide the printable getting-started guide. |
| `__init__` | Expose the package-level public API. |

### Checker State

`DataQualityChecker` stores:

- `df`: the Spark DataFrame being checked.
- `spark`: the session associated with that DataFrame.
- `results`: a driver-side list of rule-result dictionaries.
- `dataset_name`: a human-readable dataset label.
- `user_specified_critical_columns`: optional explicit critical-column names.

Checks append results. They do not automatically clear previous results or
modify the input dataset.

### Validation and Profiling Utilities

The profiling utilities accept a single-column Spark DataFrame:

```python
column_df = df.select("amount")

data_type = classify_data_type(column_df)
scores = calculate_quality_scores(column_df)
critical = is_critical_data_element("amount", column_df, ["amount"])
```

These functions are not purely local Python helpers: they can execute Spark
aggregations or collect bounded samples.

`normalize_columns()`, `levenshtein_distance()`, and
`levenshtein_ratio()` remain ordinary Python functions.

## Data and Result Contracts

### Rule Results

Expectations and analyses append dictionaries with the following fields:

```python
{
    "column": "column_name",
    "rule": "rule label",
    "success_rate": 100.0,
    "details": {
        "total": 5,
        "passed": 5,
        "failed": 0,
    },
    "dimension": "Completeness",
}
```

`success_rate` is normally a percentage from 0 to 100. A rule that is not
applicable may return `None`.

Rule-result metadata is kept on the driver. Dataset rows remain distributed,
except for explicitly bounded samples used by text heuristics and small
standalone examples.

### Tabular Results

`DataQualityChecker.get_results()` returns a Spark DataFrame with an
explicit schema:

- `column`: string.
- `rule`: string.
- `success_rate`: nullable double.
- `dimension`: string.
- `details`: JSON text.

The explicit schema also supports returning an empty result DataFrame.

### Comprehensive Reports

`get_comprehensive_results()` returns a Python dictionary containing:

- `metadata`.
- `key_metrics`.
- `overall_data_quality`.
- `critical_data_elements`.
- `other_fields`.
- `column_type_distribution`.
- `rule_execution_summary`.
- `detailed_results`.

Overall health and dimension scores are located under:

```python
report["key_metrics"]["overall_health_score"]
report["key_metrics"]["per_dimension_scores"]
```

Report comparison expects `detailed_results` to remain a list of
dictionaries.

### Similarity Details

Similarity analysis stores a Spark DataFrame in:

```python
analysis["detailed_comparisons"]
```

This DataFrame contains row-level values, edit distances, similarity ratios,
and threshold flags.

Summary helpers return Spark DataFrames. Detailed comparison rows are not
automatically collected into Python lists.

Before building report dictionaries or JSON-text result details,
`report_safe_value()` replaces live Spark DataFrames with descriptive
metadata. This conversion must not mutate the original checker results.

Generated `row_index` values are identifiers for the Spark query, not stable
business keys or guaranteed consecutive positional indexes.

## Data Flow

```mermaid
flowchart LR
    User[User code] --> Checker[DataQualityChecker]
    Data[Spark DataFrame] --> Checker

    Checker --> Expectations[expectations]
    Checker --> Similarity[similarity]
    Checker --> Suggestion[suggestion]
    Checker --> Reporting[reporting]

    Suggestion --> SuggestedRules[Suggestion dictionaries]
    SuggestedRules --> Checker

    Expectations --> Results[Driver-side results list]
    Similarity --> Results
    Similarity --> DetailDF[Distributed comparison DataFrame]

    Results --> Reporting
    Data --> Reporting
    Reporting --> Report[Python report dictionary]
    Reporting --> CSV[Driver-local CSV files]

    User --> Comparison[comparison / DatasetComparator]
    Comparison --> Reconciliation[Join and field metrics]
    Comparison --> Reporting

    User --> Pipeline[pipeline]
    Pipeline --> Comparison
    Pipeline --> SchemaVolume[Schema, volume, stale checks]
    Pipeline --> Decision[Passed, warnings, comparison details]
```

## Dependency Structure

The main implementation dependencies are:

- `utils`: no internal package imports.
- `dimensions`: shared dimension definitions.
- `expectations`: uses `utils.normalize_columns`.
- `similarity`: uses native Spark functions for Levenshtein analysis.
- `suggestion`: uses Spark profiling and Python regex inference.
- `reporting`: uses `utils` and `dimensions`.
- `comparison`: uses `utils`; imports `reporting` locally for same-rules reports.
- `pipeline`: uses `comparison` and `utils`.
- `checker`: uses `expectations`, `similarity`, `suggestion`, `reporting`,
  and `utils.report_safe_value`.
- `docs_utils`: uses standard-library file handling and optional Markdown
  rendering.
- `__init__`: re-exports public names from the implementation and
  documentation modules.

The implementation modules do not depend on the checker facade.
The package initializer exposes the API but should not contain processing
logic or Spark-session initialization.

## Execution Model

### Distributed Operations

Dataset-scale work uses Spark:

- Counts and distinct counts.
- Missing-value checks.
- Grouping for uniqueness.
- Numeric statistics and exact percentiles.
- Key joins and reconciliation.
- Levenshtein distance and normalized similarity.
- Timestamp parsing and date comparisons.

Some checks use scalar Python UDFs to preserve existing Python semantics:

- Regex expectations use Python `re.match()`.
- Reconciliation similarity currently wraps the Python
  `levenshtein_ratio()` utility.

The required Python package and any UDF dependencies must be available on
Spark workers.

### Driver-Side Work

The driver holds:

- Rule-result dictionaries.
- Suggestion dictionaries.
- Report dictionaries.
- Flattened CSV export rows.
- Bounded samples for text classification and pattern inference.

Current sample limits include:

- Up to 100 non-null values for string classification.
- Up to 200 non-null values for text-consistency scoring.
- Up to 1,000 non-null values for regex detection.
- Up to 100 values within custom-ID pattern inference.

Samples do not establish business constraints or guarantee reproducible
selection without an explicit ordering.

### Lazy Evaluation and Repeated Work

Checks execute Spark actions to obtain metrics, but returned DataFrames
remain lazy.

Detailed similarity queries may be recomputed when displayed, filtered,
or exported. They are not durable snapshots of a changing source.

The library does not automatically cache datasets. Profiling, rule
execution, and repeated snapshot comparisons may trigger multiple Spark
jobs.

## Scoring

The package uses six dimensions:

- Accuracy.
- Completeness.
- Consistency.
- Timeliness.
- Validity.
- Uniqueness.

Overall health is the mean of rounded per-dimension rule scores. Only
dimensions with applicable numeric scores contribute.

`dimensions_filter` restricts scoring without removing executed-rule details
from the report.

Column-profile scores are separate from rule scores. For example:

- Profile uniqueness is distinct non-null values divided by total rows.
- The uniqueness expectation measures rows belonging to values that occur
  exactly once, excluding missing values from its denominator.

Rules with `success_rate=None` are counted as not applicable in reporting,
rather than poor.

## Comparison and Pipeline Semantics

Key reconciliation distinguishes two quantities:

- Join quality counts distinct, complete keys.
- Field reconciliation evaluates joined row pairs.

Duplicate keys can create many-to-many comparisons. Join-quality counts
therefore need not equal reconciliation row counts.

Stale-data detection is a heuristic based on equal row counts and optional
key-set overlap. Its `identical` flag does not prove full-row equality.

Pipeline comparisons return a decision dictionary; they do not send alerts
or stop ingestion themselves.

Important behavior:

- Stale warnings alone do not fail the comparison.
- No newer valid timestamp can fail the comparison when `date_column` is
  configured.
- Added/removed columns fail only when `fail_on_schema_change=True`.
- Type changes are optional diagnostics and remain warnings.
- Default quality and volume thresholds apply only when
  `use_default_thresholds=True` and the corresponding arguments are unset.

## Session Ownership and Environments

Application code supplies a Spark DataFrame or a SparkSession.

The library does not create or stop sessions automatically:

- `DataQualityChecker` uses `df.sparkSession`.
- CSV-loading helpers accept an explicit `spark` argument.
- Helpers creating result DataFrames accept a session or resolve one from
  available context.

The standalone sample-data script, examples entry point, and pytest fixture
manage their own local sessions.

In notebooks or managed Spark environments, reuse the provided session.
Do not stop a shared session from library code.

The runtime requires PySpark and a compatible Python/Java environment.
NumPy and pandas are not required by the converted core modules.
HTML documentation rendering additionally requires the optional `markdown`
package.

Environments without a Spark runtime require a separate integration layer;
compatibility with a particular platform is not implied by the package API.

## Filesystem and Export Boundaries

### Dataset Inputs

Spark CSV readers handle input files or directories through Spark's
filesystem support. Paths must be accessible to the Spark execution
environment.

String URIs are passed directly to Spark. CSV reader options follow Spark,
not pandas, semantics.

### Report Exports

Report-history helpers use Python's CSV writer to append small summaries
to single files on the driver.

They do not use Spark's distributed CSV writer.

Consequences:

- Use driver-accessible local or mounted paths.
- Object-storage URIs are not directly supported by these export helpers.
- Existing CSV headers are validated before appending.
- Changes in flattened report fields require a new file or header migration.
- Concurrent appends are not coordinated.
- Comprehensive and field-detail writes are not a single atomic transaction.

Use distributed Spark writers for large dataset exports rather than these
report-history helpers.

## Documentation

`docs_utils` reads Markdown files and renders HTML strings in memory.
It does not write HTML files or automatically migrate documentation text.

Documentation and example updates must be maintained alongside code changes.

## Testing

Tests use a shared session-scoped Spark fixture in `tests/conftest.py`.

The fixture:

- Starts local Spark with two worker threads.
- Sets the session timezone to UTC.
- Reduces shuffle partitions for small fixtures.
- Stops the session after the test run.

Individual tests construct explicit-schema Spark DataFrames and inspect
aggregate outputs or small result tables.

CSV integration tests use temporary driver-local files.
# Functionality and Use

This document describes the PySpark version of the data quality library.
For installation and a quick overview, see the [README](../README.md).
For a first walkthrough, see [Getting Started](GETTING_STARTED.md).

The library requires Spark / PySpark 3.5 or later.

## Spark Session and Dataset Setup

Create a local session for a standalone script, or reuse the session
provided by your Spark environment:

```python
from pyspark.sql import SparkSession
from data_quality import DataQualityChecker, DIMENSIONS

spark = (
    SparkSession.builder
    .master("local[1]")
    .appName("DataQualityUsage")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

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
```

The library accepts `pyspark.sql.DataFrame` objects, not pandas DataFrames
or pandas-on-Spark DataFrames.

The library does not create or stop Spark sessions automatically. Stop a
session only when your application owns it.

Examples using names such as `df_a`, `df_b`, or `df_baseline` assume those
datasets have already been loaded.

## Data Quality Dimensions

Each executed rule has a dimension.

| Dimension | Meaning |
|---|---|
| Accuracy | Values match an authoritative reference or expected real-world representation. |
| Completeness | Required values are present. |
| Consistency | Related values agree or follow consistent representations. |
| Timeliness | Date values satisfy recency requirements. |
| Validity | Values conform to formats, sets, ranges, or constraints. |
| Uniqueness | Values or combinations do not contain unintended duplicates. |

Rules are evidence about a dimension, not proof that the dataset satisfies
every aspect of that dimension. For example, reference membership checks
do not independently verify the correctness of the reference.

### Overall Health Scoring

Reporting:

1. Groups applicable numeric success rates by dimension.
2. Calculates each dimension's mean and rounds it to one decimal place.
3. Calculates overall health as the mean of those dimension scores.

Dimensions with no applicable numeric scores are omitted. Rules with
`success_rate=None` are counted as not applicable rather than poor.

Overall health weights contributing dimensions equally, not individual
rules equally across the whole report.

```python
checker = DataQualityChecker(df, dataset_name="My Dataset")

checker.expect_column_values_to_not_be_null("id")
checker.expect_column_values_to_be_unique("id")

report = checker.get_comprehensive_results()

print(report["key_metrics"]["per_dimension_scores"])
print(report["key_metrics"]["overall_health_score"])
```

Restrict the scoring dimensions with `dimensions_filter`:

```python
report = checker.get_comprehensive_results(
    dimensions_filter=["Completeness", "Validity"],
)
```

The filter affects dimension and overall scores. It does not remove
executed rules from `detailed_results`.

Use `DIMENSIONS` for the package's dimension names.

## Validations (Expectations)

Single-column methods accept a column name. Multi-column methods accept
a string, list, or tuple through column normalization.

For the validation reference, see
[Validations and Dimensions](VALIDATIONS_AND_DIMENSIONS.md).

### Available Methods

| Dimension | Method | Purpose |
|---|---|---|
| Completeness | `expect_column_values_to_not_be_null(column)` | Check one column for missing values. |
| Completeness | `expect_columns_values_to_not_be_null(columns)` | Require every specified column to be present in a row. |
| Uniqueness | `expect_column_values_to_be_unique(column)` | Check non-missing values for duplicates. |
| Uniqueness | `expect_columns_values_to_be_unique(columns)` | Check uniqueness of value combinations. |
| Validity | `expect_column_values_to_be_in_set(column, allowed_values)` | Check membership in allowed values. |
| Validity | `expect_column_values_to_match_regex(column, pattern)` | Apply Python regex matching. |
| Validity | `expect_column_values_to_be_in_range(column, min_val, max_val)` | Check an inclusive numeric range. |
| Validity | `expect_column_values_to_be_in_date_range(column, min_date, max_date)` | Check an inclusive timestamp range. |
| Validity | `expect_columns_values_to_be_in_sets(columns, allowed_values)` | Check configured allowed sets across columns. |
| Validity | `expect_columns_values_to_match_patterns(columns, patterns_dict)` | Check configured patterns across columns. |
| Validity | `expect_columns_values_to_be_in_ranges(columns, ranges_dict)` | Check configured ranges across columns. |
| Timeliness | `expect_column_values_to_be_recent(column, max_age_days, reference_date=None)` | Reject dates older than a cutoff. |
| Accuracy | `expect_column_values_to_match_reference(column, reference_series_or_set)` | Check membership in reference values. |
| Consistency | `analyze_column_similarity_levenshtein(column1, column2, similarity_threshold=0.8)` | Analyze normalized edit-distance similarity. |

Each check appends a result to `checker.results`. Repeated execution
accumulates results rather than replacing them.

### Missing Values and Denominators

Floating-point NaN is normalized to null before checks.

| Check | Missing-value behavior and denominator |
|---|---|
| Single-column not-null | All rows count; missing values fail. |
| Single-column unique | Missing values are excluded. Every occurrence of a duplicated non-null value fails. |
| Multi-column unique | All rows count, including combinations containing nulls. Every occurrence of a repeated combination fails. |
| Allowed set | All rows count. A local allowed collection can explicitly include missing values using `None` or NaN. |
| Single-column regex | Nulls, empty strings, and whitespace-only values are excluded. No eligible values produces `success_rate=None`. |
| Multi-column patterns | All rows count. Nulls fail configured patterns; blank strings are evaluated normally. |
| Numeric range | All rows count; missing values fail. |
| Date range | Missing and unparseable dates are excluded. No valid dates produces a zero success rate. |
| Recency | All rows count; missing and unparseable dates fail. |

For multi-column set, pattern, and range checks, a row must satisfy every
configured condition. Columns omitted from the configuration impose no
additional condition.

### Dates and Timezones

Date checks use Spark timestamp parsing rather than pandas date inference.
Invalid inputs become null.

Bounds and explicit reference dates accept strings, `datetime.date`, or
`datetime.datetime` values.

Use a consistent `spark.sql.session.timeZone`, such as UTC.

A date-only upper bound represents midnight, not the end of that day.
For timestamp columns, supply an explicit timestamp upper bound when
necessary.

Recency is a lower-bound check:

```text
value >= reference_date - max_age_days
```

Future dates pass. With `reference_date=None`, the check uses the current
UTC time captured when the check is called.

### Reference Values

The legacy parameter name `reference_series_or_set` is retained for
keyword-call compatibility. Supported inputs are:

- Local iterables such as lists, tuples, or sets.
- A single-column Spark DataFrame.

For large references, pass a Spark DataFrame:

```python
reference_ids = spark.createDataFrame(
    [(1,), (2,), (3,), (3,), (None,)],
    schema="allowed_id long",
)

checker.expect_column_values_to_match_reference(
    "id",
    reference_ids,
)
```

Spark reference DataFrames are deduplicated, and missing reference values
are excluded. Matching uses a semi join so duplicate reference rows do not
multiply dataset rows.

Pandas Series are not an explicitly supported input.

### Running Expectations from JSON Configuration

`run_rules_from_json()` accepts a Python dictionary mapping method names
to lists of parameter dictionaries:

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
    "expect_column_values_to_be_in_range": [
        {"column": "score", "min_val": 0, "max_val": 100},
    ],
}

checker = DataQualityChecker(df)
checker.run_rules_from_json(rules)
```

If starting with serialized JSON, parse it first:

```python
import json

rules = json.loads(json_text)
checker.run_rules_from_json(rules)
```

Configuration requirements:

- Each top-level key names a callable checker method.
- Each value should be a list of parameter dictionaries.
- Parameter names must match the selected method.
- Single-column rules usually require `column`.
- Multi-column rules require `columns`, not `column`.
- Multiple configurations can use the same method.

Unknown methods produce warnings and are skipped. Invalid arguments or
malformed configuration structures can raise exceptions; this interface
does not provide full configuration-schema validation.

Only JSON-compatible parameter values can be stored in JSON text.
For example, a live Spark reference DataFrame must be supplied through
Python code rather than serialized JSON.

## Results and Reporting

### Rule Results

`checker.results` is a driver-side Python list of dictionaries:

```python
{
    "column": "id",
    "rule": "not null",
    "success_rate": 100.0,
    "details": {"total": 5, "passed": 5, "failed": 0},
    "dimension": "Completeness",
}
```

`checker.get_results()` returns a Spark DataFrame:

```python
results_df = checker.get_results()

results_df.select(
    "column",
    "rule",
    "success_rate",
    "dimension",
).show(truncate=False)
```

Its schema contains:

- `column`: string.
- `rule`: string.
- `success_rate`: nullable double.
- `dimension`: string.
- `details`: JSON text.

The method returns an explicit-schema empty DataFrame when no rules have
run.

### Comprehensive Reports

```python
report = checker.get_comprehensive_results(
    title="Weekly Quality Report",
    dimensions_filter=None,
)
```

The returned Python dictionary contains:

- `metadata`.
- `key_metrics`.
- `overall_data_quality`.
- `critical_data_elements`.
- `other_fields`.
- `column_type_distribution`.
- `rule_execution_summary`.
- `detailed_results`.

Health status labels use these thresholds:

| Score | Status |
|---|---|
| 90 or higher | Excellent |
| 75 to below 90 | Good |
| 50 to below 75 | Fair |
| Below 50 | Poor |

Column-profile quality scores are separate from expectation success rates.
In particular, profile uniqueness is distinct non-null values divided by
all rows, not the percentage of rows belonging to singleton values.

A non-empty `critical_columns` list overrides automatic critical-column
selection:

```python
checker = DataQualityChecker(
    df,
    dataset_name="Orders",
    critical_columns=["id"],
)
```

Without an explicit list, critical-element selection uses the utility's
completeness and density conditions.

### CSV History Exports

```python
checker.save_comprehensive_results_to_csv(
    title="Weekly Quality Report",
    csv_filename="data_quality_history.csv",
    include_field_summary=True,
)
```

This appends to:

```text
data_quality_history.csv
data_quality_history_field_details.csv
```

For field summaries only:

```python
checker.save_field_summary_to_csv(
    title="Weekly Quality Report",
    csv_filename="field_summary_history.csv",
)
```

Export behavior:

- Files are written by Python on the Spark driver.
- Paths must be driver-accessible local or mounted filesystem paths.
- URI-style object-storage paths are not directly supported.
- These are single CSV files, not Spark output directories.
- Existing headers must match the export fields.
- Dynamic changes in type-distribution fields can cause a header mismatch.
- Concurrent appends are not coordinated.
- Comprehensive and field-detail writes are not one atomic transaction.

Use new files or migrate existing headers when the flattened report schema
changes.

## Auto-generating validations

Generate suggestions without executing them:

```python
checker = DataQualityChecker(df, dataset_name="My Dataset")

suggestions = checker.generate_suggestions(
    columns=["id", "status", "score"],
)

for suggestion in suggestions:
    print(
        suggestion["column"],
        suggestion["method"],
        suggestion["confidence"],
        suggestion["reason"],
    )
```

Apply the existing suggestion list:

```python
# Attempt only suggestions with confidence >= 0.8.
applied_count = checker.apply_suggestions(
    suggestions,
    auto_apply=False,
)
```

Or generate and apply in one call:

```python
outcome = checker.suggest_and_apply(auto_apply=True)

print(outcome["applied_count"])
print(outcome["applied_suggestions"])
```

`auto_apply=True` attempts all suggestions. `auto_apply=False` still
applies suggestions with confidence of at least 0.8.

Execution failures are printed as warnings. The applied count and
`applied_suggestions` track successful method executions, not necessarily
rules whose data-quality success rate is 100%.

### Suggestion Options

| Option | Default | Meaning |
|---|---|---|
| `null_rate_threshold` | `0.05` | Suggest not-null when the inferred null rate is strictly below this threshold. |
| `uniqueness_threshold` | `0.95` | Suggest unique when distinct non-null values divided by all rows is at least this threshold. |
| `categorical_max_distinct` | `20` | Maximum string cardinality for an allowed-set suggestion. |
| `categorical_coverage_threshold` | `0.8` | Minimum coverage of selected categorical values. |
| `use_percentiles_for_ranges` | `False` | Use exact 1st/99th percentiles instead of min/max for numeric bounds. |
| `range_padding_factor` | `0.1` | Padding added to each side of an inferred numeric range. |
| `pattern_detection_enabled` | `True` | Enable common-pattern inference. |
| `pattern_match_threshold` | `0.8` | Minimum match fraction in the non-null pattern sample. |
| `min_samples_for_suggestion` | `3` | Minimum non-null row count before suggesting rules for a column. |
| `timeliness_max_age_days` | `365` | Recency window used in inferred timeliness checks. |

Completeness and uniqueness thresholds use the utility-equivalent
percentages rounded to one decimal place.

```python
suggestions = checker.generate_suggestions(
    options={
        "null_rate_threshold": 0.1,
        "uniqueness_threshold": 0.98,
        "pattern_detection_enabled": True,
    }
)
```

### What Gets Suggested

- Low null rates: not-null checks.
- High distinct-value ratios: uniqueness checks.
- Low-cardinality strings: allowed-set checks.
- Numeric columns: padded numeric ranges.
- Date/timestamp columns: observed date ranges.
- Email, UUID, phone, or custom-ID patterns: regex checks.
- Recently observed date/timestamp values: recency checks.

Date-like strings are treated as strings unless parsed into a date or
timestamp column first.

For categorical suggestions, the implementation selects all distinct
values only when cardinality is below the configured limit. Their coverage
is therefore normally 100% of non-null rows; this is not a high-cardinality
top-category inference feature.

Pattern inference collects up to 1,000 non-null values per string column.
Custom-ID inference uses at most 100 of those values. Unordered samples
may vary across executions.

Numeric bounds are converted to Python floats, which can lose precision
for very large integers or high-precision decimals.

Suggestions describe observed data, not a business contract. Review them
before making them production requirements.

### Converting Suggestions to Rules

```python
from data_quality.suggestion import suggestions_to_json

suggestions = checker.generate_suggestions()
rules = suggestions_to_json(suggestions)

new_checker = DataQualityChecker(df)
new_checker.run_rules_from_json(rules)
```

`suggestions_to_json()` returns a dictionary, not a JSON string.

It does not apply confidence filtering. Running its output directly
executes all included suggestions.

## Similarity Analysis

```python
analysis = checker.analyze_column_similarity_levenshtein(
    "name",
    "reference_name",
    similarity_threshold=0.8,
)
```

The referenced columns must exist in the dataset.

Similarity is:

```text
1 - levenshtein_distance / max(length(value1), length(value2))
```

Two empty strings have similarity 1.0. Nulls and floating-point NaN become
empty strings.

Other values use Spark string casting, which can format some types
differently from pandas.

The analysis includes:

- Total and similar-pair counts.
- Exact-match and threshold-band counts.
- Similarity and distance statistics.
- Population standard deviation of similarity.
- Fixed similarity-distribution buckets.
- A distributed detailed-comparison DataFrame.

### Summary and Drill-Down

```python
summary_df = checker.get_similarity_summary_table()

details_df = checker.get_detailed_similarity_comparisons(
    "name",
    "reference_name",
    min_similarity=0.0,
    max_similarity=0.8,
)

summary_df.show(truncate=False)
details_df.show(truncate=False)
```

The detail band is inclusive. Filtering uses the original ratio; returned
ratios are then rounded to three decimals.

The summary helper's `similarity_threshold` parameter is retained for
compatibility. It does not recompute metrics: each summary row reports the
threshold used in its stored analysis.

If the same pair has been analyzed multiple times, the detail helper
returns the first matching analysis.

Detailed comparisons remain lazy Spark DataFrames. Their generated
`row_index` values are not stable business identifiers.

Reports and JSON-text result details replace live DataFrames with
descriptive metadata. The original checker results retain the DataFrame
for drill-down.

## Comparing Two Datasets

Reconciliation assesses distinct-key overlap and joined-field agreement.

### Reconciliation on a Key

```python
from data_quality import reconcile_on_key, DataQualityChecker

df_left = (
    spark.read
    .option("header", True)
    .schema("order_id string, amount double")
    .csv("warehouse_orders.csv")
)

df_right = (
    spark.read
    .option("header", True)
    .schema("order_id string, amount double")
    .csv("source_orders.csv")
)

results = []

summary = reconcile_on_key(
    df_left,
    df_right,
    key_column="order_id",
    results=results,
    columns_to_compare=["amount"],
    right_name="source",
    include_similarity=True,
    similarity_threshold=0.9,
)

checker = DataQualityChecker(
    df_left,
    dataset_name="Warehouse",
)
checker.results = results

report = checker.get_comprehensive_results()

print(summary["join_quality"])
print(summary["overall_match_rate"])
```

Important distinctions:

- Join quality counts distinct keys with no missing key components.
- `matched_pairs` is a distinct-key count, not a joined-row count.
- Reconciliation evaluates inner-joined row pairs.
- Duplicate keys produce many-to-many comparisons.
- Missing keys are excluded from join-quality counts, but field
  reconciliation uses null-safe key matching.
- If there are no matched complete keys, reconciliation returns early.
- Both missing field values count as an exact match.
- Optional similarity currently runs for every compared field after
  string conversion, not only schema-defined string columns.
- Requested comparison columns absent from the shared non-key columns
  are ignored.

Use known keys for production comparisons.

### Reconciliation Differences

```python
from data_quality import get_reconciliation_diffs

diffs = get_reconciliation_diffs(
    df_left,
    df_right,
    key_column="order_id",
    column="amount",
)

diffs.show(truncate=False)
```

The result is a Spark DataFrame with:

- The single key column, or a composite `key` string.
- `value_left`.
- `value_right`.

Composite key strings join components with `|`; this display format is not
a collision-proof key encoding.

The helper compares string-cast values with null-safe equality. This can
differ from the typed exact comparison used by reconciliation.

Missing requested columns raise `ValueError`.

### Automatic Key Selection

```python
from data_quality import reconcile_with_auto_key

results = []

summary = reconcile_with_auto_key(
    df_left,
    df_right,
    results,
    right_name="source",
)

print(summary["auto_key_column"])
print(summary["join_quality"])
```

Candidate columns must be shared and satisfy uniqueness and null-rate
thresholds on both sides. The strongest candidate is selected.

The default uniqueness requirement is 0.9 and the maximum null rate is 0.1.
A candidate can therefore contain duplicates or missing values; it is not
a guaranteed primary key.

### DatasetComparator Facade

```python
from data_quality import DatasetComparator

comparator = DatasetComparator(
    df_left,
    df_right,
    key_column="order_id",
    name_a="Warehouse",
    name_b="Source",
)

summary = comparator.reconcile(include_similarity=True)

print(summary)
print(comparator.results)
```

Repeated reconciliation appends to `comparator.results`.

### Run the Same Rules and Compare Reports

```python
from data_quality import (
    run_same_rules_on_two_datasets,
    compare_two_reports,
)

def my_rules(df, results):
    checker = DataQualityChecker(df)
    checker.results = results
    checker.expect_column_values_to_not_be_null("id")
    checker.expect_column_values_to_be_unique("id")

report_a, report_b = run_same_rules_on_two_datasets(
    df_a,
    df_b,
    my_rules,
    dataset_name_a="A",
    dataset_name_b="B",
)

difference = compare_two_reports(report_a, report_b)

print(difference["overall_health_score_a"])
print(difference["overall_health_score_b"])
print(difference["delta"])
print(difference["per_dimension_diffs"])
print(difference["per_rule_diffs"])
```

Numeric deltas are B minus A.

Per-rule matching uses `(column, rule)` as its key. Repeated entries with
the same key are collapsed to the last entry for report comparison.
This helper does not align separate execution histories.

### Compare Shared Columns Only

```python
shared_columns = sorted(set(df_a.columns) & set(df_b.columns))

def shared_rules(df, results):
    checker = DataQualityChecker(df)
    checker.results = results

    if "id" in shared_columns:
        checker.expect_column_values_to_not_be_null("id")
        checker.expect_column_values_to_be_unique("id")

    if "status" in shared_columns:
        checker.expect_column_values_to_not_be_null("status")

report_a, report_b = run_same_rules_on_two_datasets(
    df_a.select(*shared_columns),
    df_b.select(*shared_columns),
    shared_rules,
)

difference = compare_two_reports(report_a, report_b)
```

Using identical rules on shared columns makes the rule-score comparison
easier to interpret. It does not prove record-level agreement.

## Pipeline integration

Compare a current dataset to a baseline and evaluate schema, volume,
staleness, and absolute health thresholds.

Your orchestration layer decides whether to alert, stop ingestion, or
continue. These helpers return decisions and details; they do not send
alerts or terminate jobs.

This section is also used by `get_pipeline_markdown()` and
`get_pipeline_html()`.

### Core Helpers

| Helper | Purpose |
|---|---|
| `compare_schema(df_baseline, df_current, check_dtypes=False)` | Return added/removed columns and optional Spark type changes. |
| `compare_volume(df_baseline, df_current, date_column=None)` | Return row counts, percent change, and optional latest-timestamp comparison. |
| `detect_identical_or_stale(df_baseline, df_current, key_column=None, tolerance_pct=0.0)` | Detect possible staleness using equal row counts and optional distinct-key overlap. |
| `load_dataframe(source, spark=None, **read_csv_kwargs)` | Pass through a Spark DataFrame or load a CSV path using Spark. |
| `compare_snapshots(...)` | Run schema/volume/stale checks, execute the same rules, compare reports, and apply thresholds. |
| `compare_snapshots_multi(...)` | Compare consecutive snapshots or compare each snapshot against the first. |

Schema comparison reports Spark data types. It does not compare top-level
field metadata or nullability as separate schema-change categories.

### Typical Pipeline Call

```python
from data_quality import compare_snapshots
from data_quality import expectations as exp

def pipeline_rules(df, results):
    exp.expect_column_values_to_not_be_null(df, results, "id")
    exp.expect_column_values_to_be_unique(df, results, "id")

result = compare_snapshots(
    df_baseline,
    df_current,
    pipeline_rules,
    min_overall_health=80,
    min_per_dimension={"Completeness": 95},
    fail_on_volume_drop_pct=-25,
    fail_on_schema_change=True,
    schema_check_dtypes=True,
    date_column="updated_at",
    warn_on_stale=True,
    stale_key_column="id",
)

if not result["passed"]:
    print(result["warnings"])
```

Thresholds constrain current scores, not the size of the decline from
baseline. Baseline-to-current score deltas are available in `comparison`
but do not independently cause failure.

### CSV Inputs

```python
result = compare_snapshots(
    "baseline.csv",
    "current.csv",
    pipeline_rules,
    spark=spark,
    read_csv_kwargs={
        "header": True,
        "schema": "id long, updated_at timestamp",
    },
    date_column="updated_at",
    warn_on_stale=False,
)
```

`load_dataframe()`:

- Returns an existing Spark DataFrame unchanged.
- Uses an explicit session, an input DataFrame's session where available
  through the comparison wrapper, or an active session.
- Does not create a session automatically.
- Defaults to `header=True` and `inferSchema=True`.
- Uses Spark CSV options, not pandas arguments.
- Passes string paths and URIs directly to Spark.

Dataset input paths must be readable by Spark. This differs from report
CSV exports, which use driver-local Python file operations.

### Volume and No-New-Data Semantics

Percent change is:

```text
(current rows - baseline rows) / baseline rows * 100
```

When baseline has zero rows, the implementation returns `0.0` rather than
an infinite or undefined percentage.

With a date column present on both sides:

- Invalid or missing timestamps are ignored when computing the maximum.
- No valid current timestamp produces `no_new_data=True`.
- No valid baseline timestamp with a valid current timestamp produces
  `False`.
- Otherwise, current maximum <= baseline maximum produces `True`.

Without a usable date column on both sides, `no_new_data` is `None`.

This is a latest-timestamp heuristic, not proof that new rows did or did
not arrive.

### Stale-Data Semantics

Stale detection first requires equal dataset row counts.

With keys, it computes:

```text
distinct complete key intersection / distinct complete key union * 100
```

An overlap of at least `100 - tolerance_pct` produces an `identical` flag
and a stale warning.

Without keys, equal row counts produce a possible-staleness warning.

If neither side has complete keys, a warning is produced without setting
`identical=True`.

The `identical` flag does not establish full-row equality.

`compare_snapshots()` uses zero stale-key tolerance. To use another
tolerance, call `detect_identical_or_stale()` directly.

### Threshold Behavior

- Added/removed columns fail only when `fail_on_schema_change=True`.
- Type changes are reported when `schema_check_dtypes=True`, but remain
  warnings even when `fail_on_schema_change=True`.
- `no_new_data=True` fails the comparison.
- Volume change strictly below `fail_on_volume_drop_pct` fails.
- Overall health strictly below `min_overall_health` fails.
- Present dimension scores below their configured minimum fail.
- Missing dimension scores are skipped, not treated as automatic failures.
- Stale warnings alone do not fail the comparison.
- Report dictionaries containing errors fail the comparison.
- Unexpected exceptions from readers, rules, or Spark operations can
  propagate rather than becoming a returned warning.

### Default Thresholds

```python
from data_quality import DEFAULT_THRESHOLDS

print(DEFAULT_THRESHOLDS)
```

Current defaults:

```python
{
    "min_overall_health": 80,
    "fail_on_volume_drop_pct": -25,
}
```

Enable them with:

```python
result = compare_snapshots(
    df_baseline,
    df_current,
    pipeline_rules,
    use_default_thresholds=True,
)
```

Defaults only fill arguments that are `None`. Explicit values are not
overridden.

### Multiple Snapshots

```python
from data_quality import compare_snapshots_multi

result = compare_snapshots_multi(
    [df_week1, df_week2, df_week3],
    pipeline_rules,
    mode="consecutive",
    use_default_thresholds=True,
    warn_on_stale=False,
)
```

Modes:

- `consecutive`: `(s0, s1)`, `(s1, s2)`, ...
- `baseline`: `(s0, s1)`, `(s0, s2)`, ...

List order determines chronology; the helper does not sort snapshots.

Paths are supported with `spark=spark` and `read_csv_kwargs`.

Results contain one entry per pair, annotated with:

- `baseline_index`.
- `current_index`.
- `baseline_label`.
- `current_label`.

The top-level `passed` is true only when every pair passes. Warnings are
prefixed with the corresponding snapshot labels.

With fewer than two snapshots, the result contains no pairs and
`passed=True`.

### Pipeline Result Dictionary

```python
{
    "passed": True,
    "warnings": [],
    "schema_changes": {
        "added": [],
        "removed": [],
        "type_changes": [],
    },
    "volume": {
        "row_count_baseline": 100,
        "row_count_current": 110,
        "pct_change": 10.0,
        "no_new_data": None,
    },
    "stale": {},
    "comparison": {
        # Overall, per-dimension, and per-rule comparisons.
    },
    "below_threshold": {
        "overall": False,
        "dimensions": [],
    },
}
```

Examples of these scenarios are available in
[`examples.py`](../examples.py), Sections 7–10.

The temporary CSV examples use driver-local files and are intended for
local Spark execution. Remote clusters require accessible shared storage.

## Test Suite

Tests live in `tests/` and use pytest with a shared local Spark fixture.

From the project root:

```bash
pip install -e .
pip install pytest
python -m pytest tests/ -v
```

Install PySpark separately if it is not declared by the project.

Use a development extra only if your packaging configuration actually
defines one:

```bash
pip install -e ".[dev]"
```

Useful selections:

```bash
# Exclude end-to-end tests.
python -m pytest tests/ -v -m "not e2e"

# Only end-to-end tests.
python -m pytest tests/ -v -m e2e

# One test module.
python -m pytest tests/test_expectations.py -v
```

Register `e2e` in your existing pytest configuration if necessary.

Use discoverable filenames such as `test_suggestion.py`, not
`test-suggestion.py`.

### Test Coverage

| File | Focus |
|---|---|
| `test_utils.py` | Normalization, Python Levenshtein, Spark classification, quality scoring, and critical-element detection. |
| `test_expectations.py` | Single/multi-column checks, null handling, regex exclusions, reference inputs, and empty datasets. |
| `test_similarity.py` | Similarity metrics, distributed detail tables, filtering, and empty outputs. |
| `test_reporting.py` | Report structure, scoring, profiling, flattening, serialization, and CSV exports. |
| `test_checker.py` | Facade state, delegation, JSON rules, suggestions, and integrated report flows. |
| `test_suggestion.py` | Suggestion thresholds, patterns, ranges, JSON conversion, and edge cases. |
| `test_comparison.py` | Key reconciliation, differences, duplicate/null behavior, and report comparison. |
| `test_pipeline.py` | Schema, volume, stale detection, paths, defaults, and multi-snapshot comparisons. |
| `test_e2e.py` | Complete workflows including driver-local CSV output; marked `@pytest.mark.e2e`. |

The session-scoped fixture uses local Spark, UTC, and reduced shuffle
partitions. It stops its session after the run.

The converted tests must be executed in your environment; documentation
does not establish that the suite has passed.

## Modularization and Migration Notes

The package retains the main facade and helper names, but this migration
is not a drop-in replacement for every pandas behavior.

| Module | Responsibility |
|---|---|
| `utils.py` | Local helpers and single-column Spark profiling utilities. |
| `expectations.py` | Validation functions accepting `(df, results, ...)`. |
| `similarity.py` | Native Spark Levenshtein analysis and distributed detail helpers. |
| `reporting.py` | Report dictionaries, flattening, and driver-local CSV history. |
| `checker.py` | Stateful facade and JSON/suggestion orchestration. |
| `suggestion.py` | Spark profiling and bounded-sample validation inference. |
| `comparison.py` | Reconciliation, key suggestions, differences, and report comparison. |
| `pipeline.py` | Snapshot loading, diagnostics, thresholds, and multi-snapshot orchestration. |

Important migration boundaries:

- Input and returned dataset tables are Spark DataFrames.
- Profiling utilities accept single-column Spark DataFrames, not Series.
- Detailed similarity rows remain distributed.
- `get_results().details` contains JSON text.
- Reports replace live DataFrames with metadata through
  `report_safe_value()`.
- Dates follow Spark parsing and timezone rules.
- Text heuristics use bounded, unordered samples.
- Report-history exports remain single driver-local files.
- Exact numeric percentiles and repeated profiling can trigger substantial
  Spark work.
- The library does not automatically cache datasets or coordinate concurrent
  report-file writes.

See [Architecture](ARCHITECTURE.md) for dependency and execution details.
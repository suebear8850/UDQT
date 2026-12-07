# Validations and Dimensions Reference

This document describes the quality dimensions and validations implemented
by the PySpark version of the package.

Unless stated otherwise, methods are called on `DataQualityChecker`.
Input datasets are `pyspark.sql.DataFrame` objects.

For setup and examples, see [Getting Started](GETTING_STARTED.md).
For detailed workflows, see [Usage](USAGE.md).

## Dimensions

Each executed rule is tagged with one dimension.

| Dimension | Definition |
|---|---|
| Accuracy | Values agree with an authoritative reference or expected real-world representation. |
| Completeness | Required data is present. |
| Consistency | Related values agree across fields or datasets. |
| Timeliness | Date values satisfy recency requirements. |
| Validity | Values conform to defined formats, sets, ranges, or constraints. |
| Uniqueness | Values or combinations do not contain unintended duplicates. |

A rule provides evidence about a dimension; it does not establish every
aspect of that dimension. For example, matching a reference set does not
verify that the reference itself is correct.

### Dimension and Overall Scores

Reporting calculates each dimension score as the mean of its applicable
numeric rule success rates, rounded to one decimal place.

Overall health is the mean of those rounded dimension scores, rounded to
one decimal place. Contributing dimensions have equal weight.

Dimensions without applicable numeric scores are omitted. Rules with
`success_rate=None` are counted as not applicable rather than poor.

Use `dimensions_filter` to restrict which dimensions contribute:

```python
report = checker.get_comprehensive_results(
    dimensions_filter=["Completeness", "Validity"],
)

print(report["key_metrics"]["per_dimension_scores"])
print(report["key_metrics"]["overall_health_score"])
```

This filter does not remove executed rules from `detailed_results`.

## Shared Validation Behavior

- Each expectation appends one result dictionary to the supplied results
  list or the checker's `results`.
- Repeated calls accumulate results.
- Success rates are percentages from 0 to 100 unless a check is not
  applicable.
- Floating-point NaN is normalized to null before validation.
- Numeric and date range boundaries are inclusive.
- Multi-column rules evaluate a row as a whole.
- Multi-column column arguments accept a string, list, or tuple.
- Multi-column expectations require at least one column.
- Missing required columns raise an error.

Typical result:

```python
{
    "column": "id",
    "rule": "not null",
    "success_rate": 100.0,
    "details": {
        "total": 5,
        "passed": 5,
        "failed": 0,
    },
    "dimension": "Completeness",
}
```

`details` may contain additional rule-specific fields.

## Completeness

| Method | Pass condition | Missing values and denominator |
|---|---|---|
| `expect_column_values_to_not_be_null(column)` | The value is present. | All rows count; null/NaN values fail. |
| `expect_columns_values_to_not_be_null(columns)` | Every specified column is present in the row. | All rows count; a missing value in any selected column fails the row. |

An empty dataset produces a zero success rate.

## Uniqueness

| Method | Pass condition | Missing values and denominator |
|---|---|---|
| `expect_column_values_to_be_unique(column)` | The non-null value occurs exactly once. | Missing values are excluded from the denominator. |
| `expect_columns_values_to_be_unique(columns)` | The selected value combination occurs exactly once. | All rows count, including combinations containing nulls. |

Every occurrence of a duplicated value or combination fails.

For example:

```text
Values:[1][2]
Passed: 1
Failed: 2
Success rate: 33.33...%
```

This is not a count of duplicates after retaining the first occurrence.

If single-column uniqueness has no non-null values, its success rate is
zero.

### Difference from Profile Uniqueness

The uniqueness score in column profiling is:

```text
distinct non-null values / all rows * 100
```

It is separate from the uniqueness expectation.

For `[1, 1, 2, null]`:

- Profile uniqueness is `2 / 4 = 50%`.
- Single-column uniqueness expectation is `1 / 3 = 33.33...%`.

## Validity

### Allowed Values

| Method | Pass condition |
|---|---|
| `expect_column_values_to_be_in_set(column, allowed_values)` | The value belongs to the supplied allowed collection. |
| `expect_columns_values_to_be_in_sets(columns, allowed_values)` | Every configured column belongs to its respective allowed collection. |

All rows count. A local allowed collection can explicitly allow missing
values by including `None` or NaN.

For multi-column checks, `allowed_values` can be:

- A dictionary mapping column names to collections.
- A list of collections aligned with the selected columns.

```python
checker.expect_columns_values_to_be_in_sets(
    columns=["status", "region"],
    allowed_values={
        "status": ["active", "inactive"],
        "region": ["North", "South"],
    },
)
```

Columns absent from a configuration dictionary impose no condition.

An empty dataset produces a zero success rate.

### Regular Expressions

| Method | Pass condition | Missing-value behavior |
|---|---|---|
| `expect_column_values_to_match_regex(column, pattern)` | Python `re.match()` finds a match starting at the beginning of the string representation. | Nulls, empty strings, and whitespace-only strings are excluded. |
| `expect_columns_values_to_match_patterns(columns, patterns_dict)` | Every configured pattern matches its column's string representation. | Nulls fail; blank strings are evaluated against their patterns. |

The implementation preserves Python regex semantics through scalar Python
UDFs.

`re.match()` does not require a full-string match unless the pattern
expresses that requirement, for example with `^...$`.

```python
checker.expect_column_values_to_match_regex(
    "customer_id",
    pattern=r"^CUST-\d+$",
)
```

For case-insensitive validation, include a flag in the pattern:

```python
checker.expect_column_values_to_match_regex(
    "customer_id",
    pattern=r"(?i)^CUST-\d+$",
)
```

When single-column regex validation has no eligible values:

- `total` is zero.
- `excluded` records the excluded row count.
- `success_rate` is `None`.

Multi-column patterns use all rows. Columns not present in `patterns_dict`
impose no condition.

### Numeric Ranges

| Method | Pass condition |
|---|---|
| `expect_column_values_to_be_in_range(column, min_val, max_val)` | `min_val <= value <= max_val`. |
| `expect_columns_values_to_be_in_ranges(columns, ranges_dict)` | Every configured numeric range passes. |

All rows count, and missing values fail.

```python
checker.expect_columns_values_to_be_in_ranges(
    columns=["score", "age"],
    ranges_dict={
        "score": (0, 100),
        "age": (0, 120),
    },
)
```

Columns omitted from `ranges_dict` impose no condition.

Use numeric columns and compatible bounds; these checks do not provide a
general-purpose cleanup step for arbitrary numeric text.

### Date Ranges

| Method | Pass condition |
|---|---|
| `expect_column_values_to_be_in_date_range(column, min_date, max_date)` | The parsed timestamp falls within the inclusive bounds. |

Behavior:

- Date conversion follows Spark timestamp parsing.
- Missing and unparseable values are excluded from the denominator.
- Invalid scalar bounds raise an error.
- No valid dataset timestamps produces a zero success rate.
- Bounds accept strings, `datetime.date`, or `datetime.datetime`.

A date-only timestamp bound represents midnight. For timestamp columns,
use an explicit upper timestamp if later times on the final date should
be included.

```python
checker.expect_column_values_to_be_in_date_range(
    "created_at",
    min_date="2024-01-01T00:00:00Z",
    max_date="2024-12-31T23:59:59.999999Z",
)
```

Use a consistent Spark session timezone throughout the pipeline.

## Timeliness

| Method | Pass condition |
|---|---|
| `expect_column_values_to_be_recent(column, max_age_days, reference_date=None)` | The parsed timestamp is at or after the recency cutoff. |

The cutoff is:

```text
reference_date - max_age_days
```

Behavior:

- `max_age_days` must be a non-negative integer.
- All rows count.
- Missing and unparseable dates fail.
- Future dates pass: there is no upper-bound check.
- An omitted reference uses the current UTC time captured when the
  expectation is called.
- Explicit references accept strings, `datetime.date`, or
  `datetime.datetime`.
- An empty dataset produces a zero success rate.

```python
checker.expect_column_values_to_be_recent(
    "updated_at",
    max_age_days=30,
    reference_date="2024-06-15T00:00:00Z",
)
```

Use an explicit reference date for repeatable tests or historical analysis.

## Accuracy

| Method | Pass condition |
|---|---|
| `expect_column_values_to_match_reference(column, reference_series_or_set)` | The value belongs to the supplied reference values. |

The parameter name is retained for compatibility, but supported inputs are:

- Local iterables, such as lists, tuples, or sets.
- A single-column Spark DataFrame.

Pandas Series are not an explicitly supported input.

### Local Reference

```python
checker.expect_column_values_to_match_reference(
    "id",
   ,[1][2][3][4]
)
```

Local reference values are deduplicated. A local collection can explicitly
allow a missing value using `None` or NaN.

### Spark Reference DataFrame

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

Spark reference behavior:

- Exactly one reference column is required.
- Duplicate reference values are removed.
- Missing reference values are excluded.
- Missing source values do not match.
- A semi join prevents duplicate reference rows from multiplying source
  rows.
- All source rows count in the denominator.

Use Spark DataFrames rather than large driver-side collections for large
references.

## Consistency

### Within-Dataset Similarity

| Checker method | Definition |
|---|---|
| `analyze_column_similarity_levenshtein(column1, column2, similarity_threshold=0.8)` | Compare the two columns row by row using normalized Levenshtein distance. |

The similarity ratio is:

```text
1 - distance / max(length(value1), length(value2))
```

Behavior:

- Nulls and floating-point NaN become empty strings.
- Two empty strings have similarity 1.0.
- Other values use Spark string casting.
- A pair passes when its ratio is at least the threshold.
- The threshold must be between 0 and 1.
- All rows count.
- An empty dataset produces a zero success rate.

The returned analysis contains aggregate statistics and a Spark DataFrame
of detailed comparisons.

```python
analysis = checker.analyze_column_similarity_levenshtein(
    "name",
    "reference_name",
    similarity_threshold=0.8,
)

checker.get_similarity_summary_table().show(truncate=False)

checker.get_detailed_similarity_comparisons(
    "name",
    "reference_name",
    min_similarity=0.0,
    max_similarity=0.8,
).show(truncate=False)
```

The detail filter is inclusive and uses unrounded ratios. Returned ratios
are then rounded to three decimals.

Generated `row_index` values are not stable business keys.

### Cross-Dataset Reconciliation

`reconcile_on_key()` is a module-level function, not a
`DataQualityChecker` method.

```python
from data_quality import reconcile_on_key

results = []

summary = reconcile_on_key(
    df_left,
    df_right,
    key_column="id",
    results=results,
    columns_to_compare=["status"],
    include_similarity=True,
    similarity_threshold=0.8,
)
```

It appends Consistency results for:

- Join quality.
- Exact match rates for compared fields.
- Optional similarity rates for compared fields.

Important distinctions:

- Join quality measures distinct, complete keys.
- Its success rate is the mean of the left and right key-match percentages.
- Field reconciliation measures inner-joined row pairs.
- Duplicate keys can create many-to-many pairs.
- Field comparison uses null-safe equality.
- Join-quality calculations exclude incomplete keys, while the field join
  can match missing key components.
- No matched complete keys causes an early return without field checks.
- Optional similarity converts every compared field to text.
- `overall_match_rate` averages per-column exact match rates; it is not a
  measure of rows where every field matches.

See [Usage](USAGE.md) for automatic keys, reconciliation differences, and
same-rules report comparisons.

## Running Expectations from JSON Configuration

`run_rules_from_json()` accepts a dictionary mapping checker method names
to lists of parameter dictionaries.

```python
from data_quality import DataQualityChecker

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
    "expect_columns_values_to_not_be_null": [
        {"columns": ["id", "status"]},
    ],
}

checker = DataQualityChecker(df)
checker.run_rules_from_json(rules)
```

Configuration rules:

- Top-level keys name callable checker methods.
- Each value should be a list of parameter dictionaries.
- Single-column expectations use `column`.
- Multi-column expectations use `columns`.
- Include any other required parameters for the selected method.
- Multiple configurations may use the same method.
- Module-level functions such as `reconcile_on_key()` cannot be dispatched
  through this checker method.
- Unknown methods produce warnings and are skipped.
- Malformed configurations or invalid parameters can raise exceptions.

To use serialized JSON, parse it first:

```python
import json

checker.run_rules_from_json(json.loads(json_text))
```

Live Spark objects, such as reference DataFrames, cannot be represented
directly in JSON configuration.

## Auto-Generating Rules from Suggestions

```python
from data_quality.suggestion import suggestions_to_json

suggestions = checker.generate_suggestions()
rules = suggestions_to_json(suggestions)

new_checker = DataQualityChecker(df)
new_checker.run_rules_from_json(rules)
```

`suggestions_to_json()` returns a Python dictionary.

It does not filter by confidence. To execute only high-confidence
suggestions, use:

```python
checker.apply_suggestions(
    suggestions,
    auto_apply=False,
)
```

This attempts suggestions with confidence of at least 0.8. Successful
application means the rule executed; it does not mean every record passed.

Suggestions are inferred from observed data and should be reviewed before
becoming production requirements.
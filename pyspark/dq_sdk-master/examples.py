"""
Examples: PySpark validations, suggestions, comparisons, and pipelines.

Run from the project root:
    python examples.py

In an existing Spark notebook:
    from examples import run_examples
    run_examples(spark)

Data is defined inline or written to temporary driver-local CSV files.
Temporary CSV examples are intended for local Spark execution.

Requires Spark 3.5+.

HTML documentation rendering is optional and requires markdown.
"""

import csv
import json
import tempfile
from datetime import date, timedelta
from pathlib import Path

from pyspark.sql import SparkSession

from data_quality import (
    DataQualityChecker,
    DEFAULT_THRESHOLDS,
    DIMENSIONS,
    DatasetComparator,
    compare_schema,
    compare_snapshots,
    compare_snapshots_multi,
    compare_two_reports,
    compare_volume,
    detect_identical_or_stale,
    get_architecture_html,
    get_getting_started_markdown,
    get_getting_started_html,
    get_pipeline_html,
    get_pipeline_markdown,
    get_readme_html,
    get_usage_html,
    get_usage_markdown,
    get_reconciliation_diffs,
    load_dataframe,
    print_docs_overview,
    reconcile_with_auto_key,
    reconcile_on_key,
    run_same_rules_on_two_datasets,
)

from data_quality.suggestion import suggestions_to_json
from data_quality.similarity import (
    analyze_column_similarity_levenshtein,
    get_detailed_similarity_comparisons,
    get_similarity_summary_table,
)


# -------- Shared example helpers --------

def _heading(number, title):
    print("\n" + "=" * 80)
    print(f"SECTION {number} — {title}")
    print("=" * 80)


def _show_checks(checker, include_details=False):
    columns = ["column", "rule", "success_rate", "dimension"]

    if include_details:
        columns.append("details")

    checker.get_results().select(*columns).show(
        n=100,
        truncate=False,
    )


def _write_csv(path, columns, rows):
    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(columns)
        writer.writerows(rows)


def _rules_runner(df, results_list):
    checker = DataQualityChecker(df)
    checker.results = results_list

    checker.expect_column_values_to_not_be_null("id")
    checker.expect_column_values_to_be_unique("id")
    checker.expect_column_values_to_be_in_set(
        "status",
        allowed_values=["active", "inactive"],
    )


def _rules_runner_id_only(df, results_list):
    checker = DataQualityChecker(df)
    checker.results = results_list
    checker.expect_column_values_to_not_be_null("id")


def _recon_rules(df, results_list):
    checker = DataQualityChecker(df)
    checker.results = results_list

    checker.expect_column_values_to_not_be_null("order_id")
    checker.expect_column_values_to_be_in_range(
        "amount",
        0,
        1_000_000,
    )


def run_examples(spark):
    """
    Run every example using the supplied SparkSession.

    This function does not stop the supplied session or change its
    configuration. Use a consistent session timezone, such as UTC.
    """

    # =====================================================================
    # SECTION 0: Documentation helpers
    # =====================================================================

    _heading(0, "Documentation helpers")

    print_docs_overview()

    print("\nGetting started Markdown:")
    print(get_getting_started_markdown())

    print("\nUsage introduction:")
    print(get_usage_markdown().split("\n\n", maxsplit=3)[0])

    print("\nPipeline documentation excerpt:")
    print(get_pipeline_markdown().split("\n\n", maxsplit=3)[0])

    print(
        "\nDocumentation text is loaded as written; "
        "any remaining pandas examples must be updated separately."
    )

    # =====================================================================
    # SECTION 1: Minimal validations
    # =====================================================================

    _heading(1, "Quick and easy")

    df = spark.createDataFrame(
        [
            (1, "Alice", "active", 85),
            (2, "Bob", "inactive", 92),
            (3, "Charlie", "active", 78),
            (4, "Dave", "active", 95),
            (5, "Eve", "pending", 88),
        ],
        schema="id long, name string, status string, score long",
    )

    checker = DataQualityChecker(df, dataset_name="Quick Example")
    checker.expect_column_values_to_not_be_null("id")
    checker.expect_column_values_to_be_unique("id")
    checker.expect_column_values_to_be_in_set(
        "status",
        allowed_values=["active", "inactive", "pending"],
    )
    checker.expect_column_values_to_be_in_range("score", 0, 100)

    print("Data:")
    df.show(truncate=False)

    print("Validation results:")
    _show_checks(checker)

    # =====================================================================
    # SECTION 2: Single-column validations
    # =====================================================================

    _heading(2, "Single-column validations")

    df = spark.createDataFrame(
        [
            ("ORD-001", "C101", "North", 99.99, "a@example.com"),
            ("ORD-002", "C102", "South", 150.00, "b@test.org"),
            ("ORD-003", "C101", "East", 200.50, "c@example.com"),
            ("ORD-004", "C103", "North", -10.00, "invalid"),
            ("ORD-005", "C104", "West", 75.25, "e@example.com"),
            ("ORD-006", None, "South", 88.00, "f@test.org"),
        ],
        schema=(
            "order_id string, customer_id string, region string, "
            "amount double, email string"
        ),
    )

    checker = DataQualityChecker(df, dataset_name="Orders")
    checker.expect_column_values_to_not_be_null("order_id")
    checker.expect_column_values_to_be_unique("order_id")
    checker.expect_column_values_to_not_be_null("customer_id")
    checker.expect_column_values_to_be_in_set(
        "region",
        allowed_values=["North", "South", "East", "West"],
    )
    checker.expect_column_values_to_be_in_range(
        "amount", 0, 1_000_000
    )
    checker.expect_column_values_to_match_regex(
        "email",
        pattern=(
            r"^[a-zA-Z0-9._%+-]+@"
            r"[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
        ),
    )

    df.show(truncate=False)
    _show_checks(checker, include_details=True)

    # =====================================================================
    # SECTION 3: Multi-column validations
    # =====================================================================

    _heading(3, "Multi-column validations")

    df = spark.createDataFrame(
        [
            ("Alice", "Smith", "Eng", "L1"),
            ("Bob", "Jones", "Eng", "L2"),
            ("Alice", "Smith", "Sales", "L1"),
            ("Charlie", "Brown", "Eng", "L2"),
        ],
        schema=(
            "first_name string, last_name string, "
            "dept string, level string"
        ),
    )

    checker = DataQualityChecker(df, dataset_name="Staff")
    checker.expect_columns_values_to_be_unique(
        ["first_name", "last_name"]
    )
    checker.expect_columns_values_to_be_in_sets(
        columns=["dept", "level"],
        allowed_values={
            "dept": ["Eng", "Sales", "HR"],
            "level": ["L1", "L2", "L3"],
        },
    )

    df.show(truncate=False)
    _show_checks(checker)

    # =====================================================================
    # SECTION 4: Date range and recency
    # =====================================================================

    _heading(4, "Dates and recency")

    df = spark.createDataFrame(
        [
            (1, date(2024, 3, 1)),
            (2, date(2024, 6, 15)),
            (3, date(2024, 9, 20)),
            (4, date(2023, 1, 1)),
            (5, date(2025, 12, 31)),
        ],
        schema="id long, event_date date",
    )

    checker = DataQualityChecker(df, dataset_name="Events")
    checker.expect_column_values_to_be_in_date_range(
        "event_date",
        min_date="2024-01-01",
        max_date="2024-12-31",
    )
    checker.expect_column_values_to_be_recent(
        "event_date",
        max_age_days=365,
        reference_date="2024-06-01",
    )

    df.show(truncate=False)
    _show_checks(checker)

    print(
        "Recency checks reject dates older than the cutoff; "
        "future dates currently pass."
    )

    # =====================================================================
    # SECTION 5: Comprehensive report
    # =====================================================================

    _heading(5, "Comprehensive report")

    df = spark.createDataFrame(
        [
            (1, "active", 100),
            (2, "inactive", 200),
            (3, "active", 150),
            (4, "pending", 300),
            (5, "active", 250),
        ],
        schema="id long, status string, amount long",
    )

    checker = DataQualityChecker(
        df,
        dataset_name="Report Demo",
        critical_columns=["id"],
    )
    checker.expect_column_values_to_not_be_null("id")
    checker.expect_column_values_to_be_unique("id")
    checker.expect_column_values_to_be_in_set(
        "status",
        allowed_values=["active", "inactive", "pending"],
    )
    checker.expect_column_values_to_be_in_range("amount", 0, 1000)

    report = checker.get_comprehensive_results(
        title="Demo Quality Report"
    )

    if "error" in report:
        print(report["error"])
    else:
        metrics = report["key_metrics"]
        print("Key metrics:", metrics)
        print("Per-dimension scores:", metrics["per_dimension_scores"])
        print("Overall health score:", metrics["overall_health_score"])

    # =====================================================================
    # SECTION 6: Auto-suggestions
    # =====================================================================

    _heading(6, "Auto-suggestions")

    start = date(2024, 6, 1)

    df = spark.createDataFrame(
        [
            (i + 1, code, float((i + 1) * 10), start + timedelta(days=i))
            for i, code in enumerate(["A", "B", "C", "D", "E"])
        ],
        schema="id long, code string, value double, updated date",
    )

    checker = DataQualityChecker(df, dataset_name="Suggestions Demo")
    suggestions = checker.generate_suggestions()

    for suggestion in suggestions:
        print(
            f"  {suggestion['column']}: {suggestion['method']} "
            f"— confidence {suggestion['confidence']:.2f} "
            f"— {suggestion['reason']}"
        )

    # auto_apply=False applies only confidence >= 0.8.
    applied_count = checker.apply_suggestions(
        suggestions,
        auto_apply=False,
    )

    print(f"\nApplied {applied_count} suggestion(s):")
    _show_checks(checker)

    # =====================================================================
    # SECTION 7: Lower-level pipeline helpers
    # =====================================================================

    _heading(7, "Schema, volume, and stale-data helpers")

    df_baseline = spark.createDataFrame(
        [(1, "a", 10), (2, "b", 20), (3, "c", 30)],
        schema="id long, name string, amount long",
    )
    df_current = spark.createDataFrame(
        [(1.0, "a", 10.0), (2.0, "b", 20.0), (3.0, "c", 30.0)],
        schema="id double, name string, score double",
    )

    print(
        "Schema diff without types:",
        compare_schema(df_baseline, df_current),
    )
    print(
        "Schema diff with types:",
        compare_schema(df_baseline, df_current, check_dtypes=True),
    )

    df_baseline = spark.createDataFrame(
        [(i, date(2024, 1, i)) for i in range(1, 4)],
        schema="id long, updated date",
    )
    df_current = spark.createDataFrame(
        [(i, date(2024, 1, i)) for i in range(1, 6)],
        schema="id long, updated date",
    )

    print("Volume without dates:", compare_volume(
        df_baseline, df_current
    ))
    print("Volume with dates:", compare_volume(
        df_baseline, df_current, date_column="updated"
    ))
    print("No newer date:", compare_volume(
        df_baseline,
        df_baseline.select("*"),
        date_column="updated",
    ))

    df_b = spark.createDataFrame(
        [(1, 10), (2, 20), (3, 30)],
        schema="id long, x long",
    )
    df_same_keys = spark.createDataFrame(
        [(1, 10), (2, 20), (3, 99)],
        schema="id long, x long",
    )
    df_different_keys = spark.createDataFrame(
        [(1, 10), (2, 20), (4, 40)],
        schema="id long, x long",
    )

    print("Same keys, changed field:", detect_identical_or_stale(
        df_b, df_same_keys, key_column="id"
    ))
    print("Different keys:", detect_identical_or_stale(
        df_b, df_different_keys, key_column="id"
    ))
    print("Same row count, no key:", detect_identical_or_stale(
        df_b, df_b.select("*")
    ))

    print(
        "The 'identical' flag is a key-overlap heuristic, "
        "not a full-row equality check."
    )

    # =====================================================================
    # SECTION 8: Full pipeline comparisons
    # =====================================================================

    _heading(8, "Full pipeline checks")

    df_baseline = spark.createDataFrame(
        [(1, "active"), (2, "inactive"), (3, "active")],
        schema="id long, status string",
    )
    df_current = spark.createDataFrame(
        [
            (1, "active"),
            (2, "inactive"),
            (3, "active"),
            (4, "active"),
        ],
        schema="id long, status string",
    )

    passing = compare_snapshots(
        df_baseline,
        df_current,
        _rules_runner,
        min_overall_health=80,
        fail_on_volume_drop_pct=-50,
        warn_on_stale=True,
        stale_key_column="id",
    )

    print("Passing comparison:", passing)

    old_schema = spark.createDataFrame(
        [(1, 10), (2, 20)],
        schema="id long, old_col long",
    )
    new_schema = spark.createDataFrame(
        [(1, 10), (2, 20)],
        schema="id long, new_col long",
    )

    print("Schema-change failure:", compare_snapshots(
        old_schema,
        new_schema,
        _rules_runner_id_only,
        fail_on_schema_change=True,
        warn_on_stale=False,
    ))

    larger = spark.createDataFrame(
        [(i, "active") for i in range(1, 6)],
        schema="id long, status string",
    )
    smaller = spark.createDataFrame(
        [(1, "active"), (2, "active")],
        schema="id long, status string",
    )

    print("Volume-drop failure:", compare_snapshots(
        larger,
        smaller,
        _rules_runner_id_only,
        fail_on_volume_drop_pct=-30,
        warn_on_stale=False,
    ))

    null_id = spark.createDataFrame(
        [(1, "active"), (2, "inactive"), (None, "active")],
        schema="id long, status string",
    )

    print("Health-threshold failure:", compare_snapshots(
        df_baseline,
        null_id,
        _rules_runner_id_only,
        min_overall_health=100.0,
        warn_on_stale=False,
    ))

    print("Stale warning without failure:", compare_snapshots(
        df_baseline,
        df_baseline.select("*"),
        _rules_runner,
        warn_on_stale=True,
        stale_key_column="id",
    ))

    # =====================================================================
    # SECTION 9: CSV paths and multiple snapshots
    # =====================================================================

    _heading(9, "CSV paths and multiple snapshots")

    # These files are driver-local. A local Spark session can read them.
    # For a remote cluster, use storage accessible to the cluster instead.
    with tempfile.TemporaryDirectory() as tmpdir:
        baseline_path = Path(tmpdir) / "baseline.csv"
        current_path = Path(tmpdir) / "current.csv"

        _write_csv(
            baseline_path,
            ["id", "x"],
            [(1, 10), (2, 20), (3, 30)],
        )
        _write_csv(
            current_path,
            ["id", "x"],
            [(1, 10), (2, 20), (3, 30), (4, 40)],
        )

        loaded = load_dataframe(
            baseline_path,
            spark=spark,
            schema="id long, x long",
        )
        print("CSV loaded through load_dataframe():")
        loaded.show()

        result = compare_snapshots(
            baseline_path,
            current_path,
            _rules_runner_id_only,
            spark=spark,
            read_csv_kwargs={"schema": "id long, x long"},
            warn_on_stale=False,
        )

        print("CSV snapshot comparison:", result)

    # Do not use loaded after its temporary input files have been deleted.

    df_from_memory = spark.createDataFrame(
        [(1,), (2,)],
        schema="a long",
    )
    assert load_dataframe(df_from_memory) is df_from_memory

    weeks = [
        spark.createDataFrame(
            [(i, i * 10) for i in range(1, count + 1)],
            schema="id long, x long",
        )
        for count in (3, 4, 5)
    ]

    for mode in ("consecutive", "baseline"):
        multi = compare_snapshots_multi(
            weeks,
            _rules_runner_id_only,
            mode=mode,
            warn_on_stale=False,
        )

        print(f"\nMulti-snapshot mode={mode!r}:")
        print("Passed:", multi["passed"])

        for pair in multi["results"]:
            print(
                pair["baseline_label"],
                "vs",
                pair["current_label"],
                pair["volume"],
            )

    defaults_result = compare_snapshots(
        weeks[2],
        weeks[2].filter("id <= 2"),
        _rules_runner_id_only,
        use_default_thresholds=True,
        warn_on_stale=False,
    )

    print("\nDefault thresholds with a 60% volume drop:")
    print("Passed:", defaults_result["passed"])
    print("Warnings:", defaults_result["warnings"])

    # =====================================================================
    # SECTION 10: Dimensions and thresholds
    # =====================================================================

    _heading(10, "Dimensions and thresholds")

    print("Available dimensions:", DIMENSIONS)
    print("Default pipeline thresholds:", DEFAULT_THRESHOLDS)
    print(
        "Defaults are used only when use_default_thresholds=True "
        "and the corresponding explicit argument is None."
    )

    # =====================================================================
    # SECTION 11: Suggestions to JSON rules
    # =====================================================================

    _heading(11, "JSON rules derived from suggestions")

    df = spark.createDataFrame(
        [
            (1, "active", 90),
            (2, "inactive", 85),
            (3, "active", 95),
            (4, "active", 88),
        ],
        schema="id long, status string, score long",
    )

    checker = DataQualityChecker(df, dataset_name="JSON Rules Demo")
    suggestions = checker.generate_suggestions()
    json_rules = suggestions_to_json(suggestions)

    json_text = json.dumps(json_rules, indent=2)
    print(json_text)

    checker = DataQualityChecker(
        df,
        dataset_name="JSON Rules Demo (from JSON)",
    )
    checker.run_rules_from_json(json.loads(json_text))
    _show_checks(checker)

    # =====================================================================
    # SECTION 12: Cross-dataset reconciliation and comparison
    # =====================================================================

    _heading(12, "Cross-dataset reconciliation")

    df_left = spark.createDataFrame(
        [("O1", 100), ("O2", 200), ("O3", 300), ("O4", 400)],
        schema="order_id string, amount long",
    )
    df_right = spark.createDataFrame(
        [("O2", 210), ("O3", 290), ("O4", 400), ("O5", 500)],
        schema="order_id string, amount long",
    )

    results_recon = []

    summary = reconcile_on_key(
        df_left,
        df_right,
        key_column="order_id",
        results=results_recon,
        include_similarity=True,
        similarity_threshold=0.9,
        right_name="right",
    )

    print("Direct reconciliation:", summary)

    print("\nAmount differences:")
    get_reconciliation_diffs(
        df_left,
        df_right,
        key_column="order_id",
        column="amount",
    ).show(truncate=False)

    results_auto = []
    auto_summary = reconcile_with_auto_key(
        df_left,
        df_right,
        results_auto,
        include_similarity=True,
        similarity_threshold=0.9,
        right_name="right",
    )

    print("Automatically selected key:", auto_summary["auto_key_column"])
    print("Automatic reconciliation:", auto_summary)

    comparator = DatasetComparator(
        df_left,
        df_right,
        key_column="order_id",
        name_a="Left",
        name_b="Right",
    )

    print("Comparator reconciliation:", comparator.reconcile(
        include_similarity=True,
        similarity_threshold=0.9,
    ))

    report_a, report_b = run_same_rules_on_two_datasets(
        df_left,
        df_right,
        _recon_rules,
        dataset_name_a="Left",
        dataset_name_b="Right",
    )

    comparison = compare_two_reports(report_a, report_b)

    print("Left health:", comparison["overall_health_score_a"])
    print("Right health:", comparison["overall_health_score_b"])
    print("Delta:", comparison["delta"])
    print("Dimension differences:", comparison["per_dimension_diffs"])

    # =====================================================================
    # SECTION 13: Compare health on shared columns
    # =====================================================================

    _heading(13, "Compare health on shared columns")

    df_a = spark.createDataFrame(
        [
            (1, "active", 100, "x"),
            (2, "inactive", 200, "y"),
            (3, "active", 150, "z"),
            (4, "active", 300, "w"),
        ],
        schema=(
            "id long, status string, amount long, only_in_a string"
        ),
    )
    df_b = spark.createDataFrame(
        [
            (1, "active", 0.9, True),
            (2, "inactive", 0.7, False),
            (3, None, 0.8, True),
            (4, "active", 0.95, True),
        ],
        schema=(
            "id long, status string, score double, only_in_b boolean"
        ),
    )

    shared_cols = sorted(set(df_a.columns) & set(df_b.columns))
    print("Shared columns:", shared_cols)

    checker_a = DataQualityChecker(df_a, dataset_name="A (full)")
    checker_a.expect_column_values_to_not_be_null("id")
    checker_a.expect_column_values_to_be_unique("id")
    checker_a.expect_column_values_to_not_be_null("status")
    checker_a.expect_column_values_to_be_in_range("amount", 0, 1000)

    checker_b = DataQualityChecker(df_b, dataset_name="B (full)")
    checker_b.expect_column_values_to_not_be_null("id")
    checker_b.expect_column_values_to_be_unique("id")
    checker_b.expect_column_values_to_not_be_null("status")
    checker_b.expect_column_values_to_be_in_range("score", 0, 1)

    report_a_full = checker_a.get_comprehensive_results(title="A full")
    report_b_full = checker_b.get_comprehensive_results(title="B full")

    print("Full A health:", report_a_full["key_metrics"]["overall_health_score"])
    print("Full B health:", report_b_full["key_metrics"]["overall_health_score"])
    print("Full scores use different rule sets, so interpret cautiously.")

    def shared_rules(df_rules, results_rules):
        shared_checker = DataQualityChecker(df_rules)
        shared_checker.results = results_rules

        if "id" in shared_cols:
            shared_checker.expect_column_values_to_not_be_null("id")
            shared_checker.expect_column_values_to_be_unique("id")

        if "status" in shared_cols:
            shared_checker.expect_column_values_to_not_be_null("status")

    report_a_shared, report_b_shared = run_same_rules_on_two_datasets(
        df_a.select(*shared_cols),
        df_b.select(*shared_cols),
        shared_rules,
        dataset_name_a="A (shared-only)",
        dataset_name_b="B (shared-only)",
    )

    shared_difference = compare_two_reports(
        report_a_shared,
        report_b_shared,
    )

    print("Shared-only A health:", shared_difference["overall_health_score_a"])
    print("Shared-only B health:", shared_difference["overall_health_score_b"])
    print("Shared-only delta:", shared_difference["delta"])

    for row in shared_difference["per_rule_diffs"]:
        print(row)

    # =====================================================================
    # SECTION 14: Similarity summaries and drill-down
    # =====================================================================

    _heading(14, "Similarity summaries and drill-down")

    df = spark.createDataFrame(
        [
            ("Alice Smith", "Alice Smtih"),
            ("Bob Jones", "Bob Jones"),
            ("Charlie Brown", "Charlie B."),
            ("Daisy Ray", "Daisy Rae"),
        ],
        schema="name_a string, name_b string",
    )
    results_sim = []

    analysis = analyze_column_similarity_levenshtein(
        df,
        results_sim,
        "name_a",
        "name_b",
        similarity_threshold=0.8,
    )

    print("Similarity metrics:")
    print({
        key: value
        for key, value in analysis.items()
        if key != "detailed_comparisons"
    })

    print("\nSimilarity summary:")
    get_similarity_summary_table(
        results_sim,
        spark=spark,
    ).show(truncate=False)

    print("\nAll detailed comparisons:")
    get_detailed_similarity_comparisons(
        results_sim,
        "name_a",
        "name_b",
        min_similarity=0.0,
        max_similarity=1.0,
        spark=spark,
    ).show(truncate=False)

    print(
        "Detailed comparisons are distributed and lazy. "
        "row_index is not a stable business identifier."
    )

    # =====================================================================
    # SECTION 15: HTML documentation helpers
    # =====================================================================

    _heading(15, "HTML documentation helpers")

    try:
        import markdown  # noqa: F401
    except ImportError:
        print(
            "Skipping HTML examples: install the optional dependency "
            "with 'pip install markdown'."
        )
    else:
        for name, html_helper in (
            ("README", get_readme_html),
            ("USAGE", get_usage_html),
            ("ARCHITECTURE", get_architecture_html),
            ("GETTING_STARTED", get_getting_started_html),
            ("PIPELINE", get_pipeline_html),
        ):
            html_text = html_helper()
            print(f"\n{name} HTML snippet:")
            print(html_text[:400], "...")

        print(
            "\nHTML is returned in memory. Use your notebook or UI's "
            "HTML display utilities to render it."
        )


def main():
    """Run all examples in a standalone local Spark session."""
    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("DataQualityExamples")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    try:
        run_examples(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
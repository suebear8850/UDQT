# Databricks notebook source
import sys
from pathlib import Path

import pyspark
from pyspark.sql import functions as F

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

# Put this project ahead of other installed copies.
project_path = str(PROJECT_ROOT)

if project_path in sys.path:
    sys.path.remove(project_path)

sys.path.insert(0, project_path)

import data_quality

from data_quality import (
    DataQualityChecker,
    DatasetComparator,
    DIMENSIONS,
    DEFAULT_THRESHOLDS,
    compare_schema,
    compare_snapshots,
    compare_snapshots_multi,
    compare_two_reports,
    compare_volume,
    detect_identical_or_stale,
    get_reconciliation_diffs,
    load_dataframe,
    reconcile_on_key,
    reconcile_with_auto_key,
    run_same_rules_on_two_datasets,
)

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

# DBTITLE 1,SAMPLE DATA
# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE dafi.sample_mdca
# MAGIC SELECT 
# MAGIC _event_time, _sourcetype, appName, maininfo_type, description, entityData_0_displayName, user_userName, userAgent_browser, severity, device_clientIP, eventTypeName FROM o365.azure_o365_mde_mcas_activity_logs_silver
# MAGIC WHERE _event_time > current_timestamp() - INTERVAL 5 HOURS;

# COMMAND ----------

# DBTITLE 1,CREATE DQ RESULT SCHEMA TABLE
# MAGIC %skip
# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS dafi.sample_dqresult (
# MAGIC   abc INT
# MAGIC );
# MAGIC

# COMMAND ----------

# Databricks notebook: UDQT Data Quality Workbench

import csv
import html
import json
import math
import os
import re
import uuid
import time
import traceback

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import ipywidgets as widgets

from IPython.display import display, clear_output
from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    FloatType,
    NumericType,
)

from data_quality import DataQualityChecker
from data_quality.utils import report_safe_value


# ---------- Settings ----------

DEFAULT_SAMPLE_ROWS = 100_000
MAX_SAMPLE_ROWS = 1_000_000
SAMPLE_SEED = 42

PREVIEW_ROWS = 10
DISPLAY_RESULT_ROWS = 200
MAX_DISPLAY_COLUMNS = 30
MAX_DISPLAY_CELL_CHARS = 500
MAX_REPORT_DISPLAY_CHARS = 30_000

# Eastern time with daylight-saving transitions.
DQ_TIMEZONE = ZoneInfo("America/New_York")


# ---------- State ----------

state = {
    "spark_df": None,          # Full source Spark DataFrame
    "df": None,                # Spark DataFrame used for UDQT
    "owns_sample_cache": False,
    "source_label": None,
    "load_metadata": None,
    "checker": None,
    "results": None,           # Spark DataFrame
    "report": None,            # Python dictionary
    "spark_profile": None,     # Spark DataFrame
    "run_metadata": None,
}

# ---------- Spark and display helpers ----------

def column_ref(name):
    escaped = name.replace("`", "``")
    return F.col(f"`{escaped}`")


def normalized_value(df, name):
    value = column_ref(name)

    if isinstance(df.schema[name].dataType, (FloatType, DoubleType)):
        value = F.when(
            F.isnan(value), F.lit(None)
        ).otherwise(value)

    return value


def normalize_csv_path(path):
    """Preserve Spark paths; normalize common filesystem forms."""
    path = path.strip()

    if path.startswith("/Workspace/"):
        return f"file:{path}"

    if path.startswith("/dbfs/"):
        return "dbfs:/" + path[len("/dbfs/"):]

    return path


def clear_run_state():
    """Invalidate previous results before another run/load."""
    for key in (
        "checker",
        "results",
        "report",
        "spark_profile",
        "run_metadata",
    ):
        state[key] = None


def release_loaded_dataset():
    """Release only the sample cache created by this app."""
    if state.get("owns_sample_cache") and state.get("df") is not None:
        state["df"].unpersist()

    state["spark_df"] = None
    state["df"] = None
    state["owns_sample_cache"] = False
    state["source_label"] = None
    state["load_metadata"] = None

    clear_run_state()


def load_dataset(source_type, source_value, run_mode, requested_sample_rows):
    source_value = source_value.strip()

    if not source_value:
        raise ValueError("Enter a table name or CSV path.")

    if source_type == "Hive Catalog table":
        source_df = spark.table(source_value)
    else:
        source_df = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(normalize_csv_path(source_value))
        )

    if len(source_df.columns) != len(set(source_df.columns)):
        raise ValueError(
            "The dataset contains duplicate column names. "
            "Rename them before running UDQT."
        )

    total_rows = source_df.count()
    owns_cache = False

    if run_mode == "Full dataset" or total_rows <= requested_sample_rows:
        checked_df = source_df
        checked_rows = total_rows
        is_sample = False
    else:
        fraction = min(1.0, requested_sample_rows / total_rows)

        checked_df = (
            source_df
            .sample(
                withReplacement=False,
                fraction=fraction,
                seed=SAMPLE_SEED,
            )
            .limit(requested_sample_rows)
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        try:
            checked_rows = checked_df.count()

            if checked_rows == 0:
                checked_df.unpersist()

                checked_df = (
                    source_df
                    .limit(requested_sample_rows)
                    .persist(StorageLevel.MEMORY_AND_DISK)
                )
                checked_rows = checked_df.count()

            owns_cache = True
        except Exception:
            checked_df.unpersist()
            raise

        is_sample = checked_rows < total_rows

    metadata = {
        "total_rows": total_rows,
        "rows_sent_to_udqt": checked_rows,
        "is_sample": is_sample,
        "run_mode": run_mode,
        "requested_sample_rows": requested_sample_rows,
    }

    return source_df, checked_df, metadata, owns_cache


def render_spark_table(df, limit=DISPLAY_RESULT_ROWS):
    """Collect only a bounded, truncated display projection."""
    if df is None:
        return widgets.HTML("<p>No data available.</p>")

    columns = df.columns[:MAX_DISPLAY_COLUMNS]

    if not columns:
        return widgets.HTML("<p>No columns available.</p>")

    # Truncate values in Spark before transferring display rows.
    projected = df.select(
        *[
            F.substring(
                column_ref(name).cast("string"),
                1,
                MAX_DISPLAY_CELL_CHARS,
            ).alias(f"__display_{i}")
            for i, name in enumerate(columns)
        ]
    )

    rows = projected.limit(limit + 1).collect()
    has_more = len(rows) > limit
    rows = rows[:limit]

    header = "".join(
        f"<th>{html.escape(name)}</th>"
        for name in columns
    )

    body = []

    for row in rows:
        cells = []

        for value in row:
            text = "NULL" if value is None else str(value)
            cells.append(f"<td>{html.escape(text)}</td>")

        body.append("<tr>" + "".join(cells) + "</tr>")

    notes = []

    if has_more:
        notes.append(f"Showing the first {limit:,} rows.")

    if len(df.columns) > len(columns):
        notes.append(
            f"Showing {len(columns)} of {len(df.columns)} columns."
        )

    notes.append(
        f"Displayed cell text is limited to {MAX_DISPLAY_CELL_CHARS} characters."
    )

    return widgets.HTML(
        """
        <style>
          .udqt-table {border-collapse:collapse; font-size:12px; width:100%;}
          .udqt-table th, .udqt-table td {
            border:1px solid #ddd; padding:6px; text-align:left;
            vertical-align:top; overflow-wrap:anywhere;
          }
          .udqt-table th {background:#eef6ff;}
        </style>
        """
        + "<div style='overflow:auto; max-height:420px;'>"
        + f"<table class='udqt-table'><thead><tr>{header}</tr></thead>"
        + "<tbody>" + "".join(body) + "</tbody></table></div>"
        + f"<p>{html.escape(' '.join(notes))}</p>"
    )


def parse_allowed_values(text):
    """
    JSON arrays preserve numeric/boolean/null types.
    Otherwise use comma-separated strings.
    """
    text = text.strip()

    if text.startswith("["):
        try:
            values = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid allowed-values JSON: {exc}") from exc

        if not isinstance(values, list):
            raise ValueError("Allowed values must be a JSON array.")

        if any(isinstance(value, (dict, list)) for value in values):
            raise ValueError("Allowed values must contain scalar values.")

        if any(
            isinstance(value, float) and not math.isfinite(value)
            for value in values
        ):
            raise ValueError("Allowed values cannot contain NaN or infinity.")

        return values

    return [
        item.strip()
        for item in text.split(",")
        if item.strip()
    ]


def make_manual_rules():
    rules = {}
    selected_columns = list(column_select.value)

    if missing_check.value and selected_columns:
        rules["expect_column_values_to_not_be_null"] = [
            {"column": name} for name in selected_columns
        ]

    if unique_check.value and selected_columns:
        rules["expect_column_values_to_be_unique"] = [
            {"column": name} for name in selected_columns
        ]

    if allowed_column.value:
        if not allowed_values.value.strip():
            raise ValueError(
                "Enter allowed values, or choose None for the allowed-values check."
            )

        rules["expect_column_values_to_be_in_set"] = [
            {
                "column": allowed_column.value,
                "allowed_values": parse_allowed_values(allowed_values.value),
            }
        ]

    if range_column.value:
        try:
            minimum = float(min_value.value)
            maximum = float(max_value.value)
        except ValueError as exc:
            raise ValueError(
                "Minimum and maximum values must be numeric."
            ) from exc

        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise ValueError("Range bounds must be finite.")

        if minimum > maximum:
            raise ValueError("Minimum cannot exceed maximum.")

        rules["expect_column_values_to_be_in_range"] = [
            {
                "column": range_column.value,
                "min_val": minimum,
                "max_val": maximum,
            }
        ]

    if regex_column.value:
        pattern = regex_pattern.value.strip()

        if not pattern:
            raise ValueError("Enter a regex pattern or choose None.")

        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern: {exc}") from exc

        rules["expect_column_values_to_match_regex"] = [
            {"column": regex_column.value, "pattern": pattern}
        ]

    if recent_column.value:
        rules["expect_column_values_to_be_recent"] = [
            {
                "column": recent_column.value,
                "max_age_days": int(max_age_days.value),
            }
        ]

    return rules


def build_spark_profile(source_df, columns):
    """Full-source counts, with NaN treated as missing."""
    selected = list(columns) if columns else source_df.columns[:10]

    schema = (
        "column string, full_table_rows long, null_count long, "
        "null_rate_pct double, distinct_count long"
    )

    if not selected:
        return spark.createDataFrame([], schema=schema)

    aggregations = [F.count(F.lit(1)).alias("__rows")]

    for i, name in enumerate(selected):
        value = normalized_value(source_df, name)

        aggregations.extend([
            F.count(value).alias(f"__non_null_{i}"),
            F.countDistinct(value).alias(f"__distinct_{i}"),
        ])

    metrics = source_df.agg(*aggregations).first()
    total = int(metrics["__rows"])

    records = []

    for i, name in enumerate(selected):
        non_null = int(metrics[f"__non_null_{i}"])
        distinct = int(metrics[f"__distinct_{i}"])
        nulls = total - non_null

        records.append((
            name,
            total,
            nulls,
            round(nulls / total * 100, 4) if total else 0.0,
            distinct,
        ))

    return spark.createDataFrame(records, schema=schema)


def safe_json(value):
    return html.escape(
        json.dumps(report_safe_value(value), indent=2, default=str)
    )


def show_dashboard(results_df, report, profile_df, metadata):
    metrics = report.get("key_metrics", {}) or {}
    quality = report.get("overall_data_quality", {}) or {}
    rule_summary = report.get("rule_execution_summary", {}) or {}
    rule_scope = (
        report.get("metadata", {})
        .get("workbench_rule_scope", {})
    )

    total_columns = int(metrics.get("total_columns", 0))
    checked_rows = int(metrics.get("total_records", 0))
    source_rows = int(metadata.get("total_rows", 0))
    is_sample = bool(metadata.get("is_sample"))

    selected_columns = rule_scope.get("selected_columns", [])
    executed_rule_count = int(
        metrics.get("total_rules_executed", 0)
    )
    not_applicable = int(
        rule_summary.get("not_applicable_rules", 0)
    )

    dimension_scores = metrics.get("per_dimension_scores", {}) or {}

    def percentage(value):
        if value is None:
            return "Not available"

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return "Not available"

        if not math.isfinite(number):
            return "Not available"

        return f"{number:.1f}%"

    def card(title, value, description, color="#eef6ff"):
        return (
            "<div style='"
            "flex:1 1 180px;"
            "min-width:180px;"
            f"background:{color};"
            "padding:16px;"
            "border-radius:10px;"
            "border:1px solid #e2e8f0;"
            "'>"
            "<div style='font-size:13px;color:#475569;'>"
            f"{html.escape(title)}</div>"
            "<div style='font-size:28px;font-weight:700;"
            "color:#0f172a;margin:6px 0;'>"
            f"{html.escape(value)}</div>"
            "<div style='font-size:12px;color:#475569;'>"
            f"{html.escape(description)}</div>"
            "</div>"
        )

    if is_sample:
        scope_heading = "Sample-based quality assessment"
        scope_description = (
            f"All {total_columns:,} columns are profiled across "
            f"{checked_rows:,} sampled rows from a source containing "
            f"{source_rows:,} rows at load time."
        )
        scope_color = "#fff8e1"
        scope_border = "#f9a825"
        scope_warning = (
            "These scores do not establish quality for every row in the "
            "source. Choose Full dataset and reload to assess all source rows."
        )
    else:
        scope_heading = "Full-dataset quality assessment"
        scope_description = (
            f"All {total_columns:,} columns are profiled across "
            f"{checked_rows:,} rows in the validation dataset."
        )
        scope_color = "#ecfdf5"
        scope_border = "#10b981"
        scope_warning = (
            "Column selection does not restrict the all-column profile. "
            "or automatic suggestions. It controls manual completeness "
            "and uniqueness checks, plus the separate full-source "
            "profile table."
        )

    profile_cards = "".join([
        card(
            "Overall profile score",
            percentage(quality.get("combined_score")),
            "Equal-weight mean of the three all-column profile scores.",
            color="#e0f2fe",
        ),
        card(
            "Completeness",
            percentage(quality.get("completeness")),
            "Average populated-value percentage across all columns.",
        ),
        card(
            "Uniqueness",
            percentage(quality.get("uniqueness")),
            "Average distinct non-null values ÷ all rows, per column.",
        ),
        card(
            "Consistency",
            percentage(quality.get("consistency")),
            "Average heuristic consistency score across all columns.",
        ),
    ])

    rule_health_value = (
        percentage(metrics.get("overall_health_score"))
        if dimension_scores
        else "Not applicable"
    )

    rule_health_card = card(
        "UDQT rule health",
        rule_health_value,
        (
            f"Based on {executed_rule_count:,} executed rules; "
            "not an automatic validation of every column."
        ),
        color="#f3e8ff",
    )

    completed_display = metadata.get(
        "dq_run_completed_at_display",
        "Not available",
    )

    source_label = metadata.get(
        "source_label",
        "Dataset",
    )

    selected_text = (
        ", ".join(selected_columns)
        if selected_columns
        else "No columns explicitly selected"
    )

    dimension_text = (
        ", ".join(
            f"{name}: {percentage(score)}"
            for name, score in sorted(dimension_scores.items())
        )
        if dimension_scores
        else "No applicable scored dimensions"
    )

    # Bound the displayed report without truncating the stored/exported report.
    # Keep the full report internally, but show a simpler user-facing view.
    visible_sections = (
        "metadata",
        "key_metrics",
        "overall_data_quality",
        "rule_execution_summary",
    )

    display_report = {
        section: report[section]
        for section in visible_sections
        if section in report
    }

    report_text = json.dumps(
        report_safe_value(display_report),
        indent=2,
        default=str,
    )

    report_truncated = len(report_text) > MAX_REPORT_DISPLAY_CHARS
    report_preview = report_text[:MAX_REPORT_DISPLAY_CHARS]

    header_html = (
        "<div style='font-family:Arial,sans-serif;"
        "padding:18px;border:1px solid #d9e2ec;"
        "border-radius:12px;background:#fff;'>"

        "<h2 style='margin:0 0 6px;'>UDQT Data Quality Results</h2>"
        f"<p style='margin:0;color:#475569;'>"
        f"Source: {html.escape(str(source_label))}</p>"
        f"<p style='margin:4px 0 16px;color:#475569;'>"
        f"Completed: {html.escape(str(completed_display))}</p>"

        f"<div style='padding:12px;background:{scope_color};"
        f"border-left:4px solid {scope_border};border-radius:6px;'>"
        f"<div style='font-weight:700;'>{html.escape(scope_heading)}</div>"
        f"<div>{html.escape(scope_description)}</div>"
        f"<div style='margin-top:6px;font-size:13px;'>"
        f"{html.escape(scope_warning)}</div>"
        "</div>"

        "<h3 style='margin:20px 0 6px;'>"
        "1. All-column data profile</h3>"
        "<p style='color:#475569;margin:0 0 12px;'>"
        "These metrics use every column in the validation dataset, "
        "regardless of which columns or manual rules you selected."
        "</p>"

        "<div style='display:flex;gap:12px;flex-wrap:wrap;'>"
        f"{profile_cards}"
        "</div>"

        "<div style='margin-top:12px;padding:10px;"
        "background:#f8fafc;font-size:13px;color:#475569;'>"
        "Interpret these as profiling indicators, not proof that the data "
        "meets every business requirement. Uniqueness is not expected to "
        "be high for every column—for example, status or region. "
        "Consistency is heuristic, not a universal cross-system agreement check."
        "</div>"

        "<h3 style='margin:24px 0 6px;'>"
        "2. Executed-rule validation</h3>"
        "<p style='color:#475569;margin:0 0 12px;'>"
        "This score reflects only the manual rules, applied suggestions, "
        "and similarity checks executed in this run."
        "</p>"

        "<div style='display:flex;gap:12px;flex-wrap:wrap;'>"
        f"{rule_health_card}"
        "</div>"

        "<div style='margin-top:12px;font-size:13px;color:#475569;'>"
        f"<p>Selected columns: {html.escape(selected_text)}</p>"
        f"<p>Scored dimensions: {html.escape(dimension_text)}</p>"
        f"<p>Executed rules: {executed_rule_count:,}; "
        f"not applicable: {not_applicable:,}.</p>"
        "<p>Column-specific dropdowns may add checks outside the selected "
        "column list. Repeated manual and suggested checks can both "
        "contribute to rule scores.</p>"
        "</div>"

        "</div>"
    )

    with dashboard_out:
        clear_output(wait=True)

        display(widgets.HTML(header_html))

        display(widgets.HTML(
            "<h3>Executed rule results</h3>"
            "<p>Review each rule's success rate and details below. "
            "A successfully executed rule can still report data failures.</p>"
        ))
        display(render_spark_table(results_df))

        display(widgets.HTML(
            "<h3>Report summary</h3>"
            "<p>Run metadata, overall metrics, profile scores, "
            "and rule execution counts. Individual checks are shown above.</p>"
            "<pre style='max-height:360px;overflow:auto;"
            "background:#f7f7f7;padding:12px;"
            "border:1px solid #e2e8f0;border-radius:8px;'>"
            f"{html.escape(report_preview)}"
            "</pre>"
            + (
                "<p>Summary preview truncated. "
                "The exported JSON contains the full internal report.</p>"
                if report_truncated
                else ""
            )
        ))


# ---------- Widgets ----------
title = widgets.HTML("""
<h2 style="margin-bottom:4px;">UDQT Data Quality Workbench</h2>
<div style="color:#555;">
Run PySpark-based UDQT checks on the full dataset or an optional sample.
Selected-column full-source profile metrics are displayed separately.
Full runs are not subject to the former pandas row limit, but can be expensive.
</div>
""")

source_type = widgets.ToggleButtons(
    options=["Hive Catalog table", "CSV path"],
    value="Hive Catalog table",
    description="Source:"
)

source_value = widgets.Text(
    placeholder=(
        "catalog.schema.table  |  /Volumes/catalog/schema/volume/file.csv  |  "
        "dbfs:/...  |  /Workspace/... where allowed"
    ),
    description="Location:",
    layout=widgets.Layout(width="90%")
)

load_mode = widgets.ToggleButtons(
    options=[
        ("Sample rows for UDQT", "Sample for UDQT"),
        ("Full dataset", "Full dataset"),
    ],
    value="Sample for UDQT",
    description="Mode:",
)

sample_rows = widgets.BoundedIntText(
    value=DEFAULT_SAMPLE_ROWS,
    min=1,
    max=MAX_SAMPLE_ROWS,
    step=1_000,
    description="Sample rows:",
)

load_button = widgets.Button(
    description="Load dataset",
    button_style="primary",
    icon="folder-open"
)

dataset_status = widgets.HTML()

column_select = widgets.SelectMultiple(
    options=[],
    description="Rule columns:",
    layout=widgets.Layout(width="60%", height="180px")
)

auto_suggest = widgets.Checkbox(
    value=True,
    description="Auto-suggestions"
)

missing_check = widgets.Checkbox(
    value=True,
    description="Completeness Check"
)

unique_check = widgets.Checkbox(
    value=False,
    description="Uniqueness Check"
)

allowed_column = widgets.Dropdown(
    options=[("No allowed-values check", "")],
    description="Allowed:"
)

allowed_values = widgets.Text(
    value="",
    placeholder='active, inactive  OR  ["active", "inactive"]  OR  [1, 2, 3]',
    description="Values:",
    layout=widgets.Layout(width="55%")
)

range_column = widgets.Dropdown(
    options=[("No numeric-range check", "")],
    description="Range:"
)

min_value = widgets.Text(value="0", description="Min:")
max_value = widgets.Text(value="100", description="Max:")

regex_column = widgets.Dropdown(
    options=[("No pattern check", "")],
    description="Pattern:"
)

regex_pattern = widgets.Text(
    value="",
    placeholder=r"^[^@]+@[^@]+\.[^@]+$",
    description="Regex:",
    layout=widgets.Layout(width="55%")
)

recent_column = widgets.Dropdown(
    options=[("No freshness check", "")],
    description="Freshness:"
)

max_age_days = widgets.BoundedIntText(
    value=30,
    min=0,
    max=36500,
    description="Max days:"
)

similarity_column_1 = widgets.Dropdown(
    options=[("No Levenshtein check", "")],
    description="Compare col 1:"
)

similarity_column_2 = widgets.Dropdown(
    options=[("No Levenshtein check", "")],
    description="Compare col 2:"
)

similarity_threshold = widgets.BoundedFloatText(
    value=0.80,
    min=0.0,
    max=1.0,
    step=0.05,
    description="Threshold:"
)

run_button = widgets.Button(
    description="Run quality checks",
    button_style="success",
    icon="play"
)

export_button = widgets.Button(
    description="Export report files",
    button_style="info",
    icon="save",
)

export_directory = widgets.Text(
    value="",
    placeholder="/Volumes/catalog/schema/volume/udqt_exports",
    description="Export dir:",
    layout=widgets.Layout(width="90%"),
)

catalog_table_name = widgets.Text(
    value="",
    placeholder="schema.table  OR  catalog.schema.table",
    description="Table name:",
    layout=widgets.Layout(width="90%"),
)

export_catalog_button = widgets.Button(
    description="Export to catalog",
    button_style="warning",
    icon="database",
    layout=widgets.Layout(width="180px"),
)

append_catalog_button = widgets.Button(
    description="Append to catalog",
    button_style="success",
    icon="plus",
    layout=widgets.Layout(width="180px"),
)

message_out = widgets.Output()
preview_out = widgets.Output()
dashboard_out = widgets.Output()

run_status = widgets.HTML(
    value=(
        "<div style='padding:8px;color:#475569;'>"
        "Ready. Load a dataset, then run quality checks."
        "</div>"
    )
)


def update_run_status(message, level="info"):
    colors = {
        "info": ("#eff6ff", "#1d4ed8"),
        "success": ("#ecfdf5", "#047857"),
        "error": ("#fef2f2", "#b91c1c"),
    }
    background, foreground = colors.get(level, colors["info"])

    run_status.value = (
        f"<div style='padding:10px;margin:8px 0;"
        f"background:{background};color:{foreground};"
        "border-radius:6px;'>"
        f"{html.escape(str(message))}"
        "</div>"
    )


def log_run(message):
    timestamp = datetime.now(DQ_TIMEZONE).strftime("%H:%M:%S")
    message_out.append_stdout(f"[{timestamp}] {message}\n")



# ---------- Button actions ----------

def set_busy(busy):
    load_button.disabled = busy
    run_button.disabled = busy
    export_button.disabled = busy
    export_catalog_button.disabled = busy
    append_catalog_button.disabled = busy


def on_load(_):
    with message_out:
        clear_output(wait=True)
        set_busy(True)

        release_loaded_dataset()

        with preview_out:
            clear_output(wait=True)
        with dashboard_out:
            clear_output(wait=True)

        try:
            source_df, checked_df, metadata, owns_cache = load_dataset(
                source_type.value,
                source_value.value,
                load_mode.value,
                sample_rows.value,
            )

            state.update({
                "spark_df": source_df,
                "df": checked_df,
                "owns_sample_cache": owns_cache,
                "source_label": source_value.value.strip(),
                "load_metadata": metadata,
            })

            columns = list(checked_df.columns)

            column_select.options = columns
            column_select.value = tuple(columns[:10])

            all_options = [("None", "")] + [
                (name, name) for name in columns
            ]

            for dropdown in (
                allowed_column,
                regex_column,
                recent_column,
                similarity_column_1,
                similarity_column_2,
            ):
                dropdown.options = all_options
                dropdown.value = ""

            numeric_columns = [
                field.name
                for field in checked_df.schema.fields
                if isinstance(field.dataType, NumericType)
            ]
            range_column.options = [("None", "")] + [
                (name, name) for name in numeric_columns
            ]
            range_column.value = ""

            dataset_status.value = (
                "<div style='color:#1b5e20;margin:8px 0;'>"
                f"Loaded {html.escape(state['source_label'])}: "
                f"{metadata['total_rows']:,} source rows, "
                f"{metadata['rows_sent_to_udqt']:,} rows in validation scope, "
                f"{len(columns)} columns."
                "</div>"
            )

            with preview_out:
                display(widgets.HTML(
                    "<h3>Preview of the Spark DataFrame used by UDQT</h3>"
                ))
                display(render_spark_table(checked_df, PREVIEW_ROWS))

        except Exception as exc:
            release_loaded_dataset()
            dataset_status.value = (
                "<div style='color:#b00020;margin:8px 0;'>"
                f"Load failed: {html.escape(str(exc))}</div>"
            )
        finally:
            set_busy(False)


def on_run(_):
    started = time.perf_counter()
    stage = "Starting"

    message_out.clear_output(wait=False)

    update_run_status("Run button clicked. Checking the loaded dataset...")
    log_run("Run callback started.")

    if state.get("df") is None:
        update_run_status(
            "No dataset is loaded. Click Load dataset first.",
            level="error",
        )
        log_run("Stopped: no loaded Spark DataFrame.")
        return

    set_busy(True)
    clear_run_state()
    dashboard_out.clear_output(wait=False)

    try:
        checked_df = state["df"]
        selected_columns = list(column_select.value)

        stage = "Validating configuration"
        update_run_status("1/7 — Validating check configuration...")
        log_run(stage)

        manual_rules = make_manual_rules()

        first = similarity_column_1.value
        second = similarity_column_2.value

        if bool(first) != bool(second):
            raise ValueError(
                "Select both similarity columns, or neither."
            )

        if first and first == second:
            raise ValueError(
                "Choose two different columns for similarity."
            )

        checker = DataQualityChecker(
            checked_df,
            dataset_name=state["source_label"] or "Dataset",
        )

        applied_suggestions = 0

        stage = "Generating and applying suggestions"
        update_run_status(
            "2/7 — Generating and applying suggestions..."
            if auto_suggest.value
            else "2/7 — Automatic suggestions disabled."
        )

        if auto_suggest.value:
            suggestion_columns = list(checked_df.columns)

            log_run(
                f"Generating suggestions for all "
                f"{len(suggestion_columns)} columns "
                "(independent of the column selection)."
            )

            suggestions = checker.generate_suggestions(
                columns=suggestion_columns
            )

            eligible = [
                suggestion
                for suggestion in suggestions
                if float(suggestion.get("confidence", 0)) >= 0.75
            ]

            log_run(
                f"Generated {len(suggestions)} suggestions across all "
                f"{len(suggestion_columns)} columns; "
                f"{len(eligible)} meet confidence >= 0.75."
            )

            applied_suggestions = checker.apply_suggestions(
                eligible,
                auto_apply=True,
            )

            log_run(
                f"Successfully executed {applied_suggestions} "
                "suggested checks."
            )

        stage = "Executing manual rules"
        update_run_status("3/7 — Executing manual rules...")

        # Execute one configuration at a time to identify slow/failing rules.
        for method_name, configurations in manual_rules.items():
            for configuration in configurations:
                log_run(f"Running {method_name}: {configuration}")

                checker.run_rules_from_json({
                    method_name: [configuration]
                })

        stage = "Analyzing similarity"
        update_run_status(
            "4/7 — Analyzing column similarity..."
            if first and second
            else "4/7 — No similarity check configured."
        )

        if first and second:
            log_run(f"Comparing {first!r} with {second!r}.")

            checker.analyze_column_similarity_levenshtein(
                first,
                second,
                similarity_threshold=float(similarity_threshold.value),
            )

        if not checker.results:
            raise ValueError(
                "No checks were executed. Select a manual check, "
                "configure similarity, or adjust suggestion options."
            )

        stage = "Building the all-column comprehensive report"
        update_run_status(
            "5/7 — Profiling all columns and building the report. "
            "This can take time on wide or large datasets."
        )
        log_run(
            f"Building the comprehensive report across "
            f"{len(checked_df.columns)} columns."
        )

        report = checker.get_comprehensive_results()

        if "error" in report:
            raise RuntimeError(report["error"])

        report["metadata"]["workbench_rule_scope"] = {
            "selected_columns": selected_columns,
            "manual_rule_config": manual_rules,
            "auto_suggestions_enabled": bool(auto_suggest.value),
            "auto_suggestion_columns": (
                list(checked_df.columns) if auto_suggest.value else []
            ),
            "auto_suggestions_applied": applied_suggestions,
            "similarity_columns": (
                [first, second] if first and second else []
            ),
            "executed_rule_count": len(checker.results),
            "executed_rule_dimensions": sorted({
                result["dimension"]
                for result in checker.results
                if result.get("dimension") is not None
            }),
        }

        stage = "Building the separate full-source profile"
        update_run_status(
            "6/7 — Profiling selected columns across the full source. "
            "This scans the source even in sample mode."
        )
        log_run(stage)

        profile_df = build_spark_profile(
            state["spark_df"],
            selected_columns,
        )

        completed = datetime.now(timezone.utc)
        completed_iso = completed.isoformat(timespec="seconds")
        completed_display = completed.astimezone(
            DQ_TIMEZONE
        ).strftime("%Y-%m-%d %I:%M:%S %p %Z")

        results_df = checker.get_results().withColumn(
            "dq_run_completed_at",
            F.lit(completed_iso),
        )

        profile_df = profile_df.withColumn(
            "dq_run_completed_at",
            F.lit(completed_iso),
        )

        run_metadata = {
            **state["load_metadata"],
            "source_label": state["source_label"],
            "dq_run_completed_at": completed_iso,
            "dq_run_completed_at_display": completed_display,
            "auto_suggestions_applied": applied_suggestions,
        }

        report["metadata"]["workbench_run"] = run_metadata

        stage = "Rendering the dashboard"
        update_run_status("7/7 — Rendering the dashboard...")
        log_run(stage)

        show_dashboard(
            results_df,
            report,
            profile_df,
            run_metadata,
        )

        state.update({
            "checker": checker,
            "results": results_df,
            "report": report,
            "spark_profile": profile_df,
            "run_metadata": run_metadata,
        })

        elapsed = time.perf_counter() - started

        update_run_status(
            f"Completed {len(checker.results)} checks in "
            f"{elapsed:,.1f} seconds. Results are shown below.",
            level="success",
        )
        log_run("Run completed successfully.")

    except Exception as exc:
        clear_run_state()

        update_run_status(
            f"Failed during: {stage}. "
            f"{type(exc).__name__}: {exc}",
            level="error",
        )

        message_out.append_stderr(traceback.format_exc() + "\n")

    finally:
        set_busy(False)


def write_small_spark_csv(df, path):
    """
    Write rule/profile metadata as one file on the driver.

    Do not use this helper for source rows or large similarity details.
    """
    with open(path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(df.columns)

        for row in df.toLocalIterator():
            writer.writerow([
                "" if value is None else value
                for value in row
            ])


def on_export(_):
    with message_out:
        clear_output(wait=True)

        results_df = state.get("results")

        if results_df is None:
            print("Complete a successful quality run before exporting.")
            return

        set_busy(True)

        try:
            
            # Collect executed-rule results, not source dataset rows.
            result_rows = results_df.collect()

            if not result_rows:
                raise ValueError(
                    "The executed rule results table is empty. "
                    "Run quality checks and confirm that results appear "
                    "in the dashboard before exporting."
                )

            directory = export_directory.value.strip().rstrip("/")

            if not directory:
                raise ValueError(
                    "Enter an export directory, preferably a writable "
                    "/Volumes/catalog/schema/volume/... path."
                )

            if not (
                directory.startswith("/Volumes/")
                or directory.startswith("/Workspace/")
            ):
                raise ValueError(
                    "Use a /Volumes/... or /Workspace/... filesystem path. "
                    "This exporter does not accept dbfs:/ or cloud URIs."
                )

            if directory.startswith("/Volumes/"):
                if len(directory.strip("/").split("/")) < 4:
                    raise ValueError(
                        "Specify at least /Volumes/catalog/schema/volume."
                    )

            os.makedirs(directory, exist_ok=True)

            metadata = state.get("run_metadata") or {}
            source_label = (
                metadata.get("source_label")
                or state.get("source_label")
                or "dataset"
            )

            safe_name = re.sub(
                r"[^A-Za-z0-9_-]+",
                "_",
                source_label,
            ).strip("_")[:100] or "dataset"

            run_id = (
                datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                + "_"
                + uuid.uuid4().hex[:8]
            )

            prefix = os.path.join(directory, f"{safe_name}_{run_id}")

            csv_path = prefix + "_executed_rule_results.csv"
            json_path = prefix + "_executed_rule_results.json"

            columns = results_df.columns
            exported_rows = 0

            def csv_value(value):
                if value is None:
                    return ""

                if isinstance(value, (dict, list, tuple)):
                    return json.dumps(
                        report_safe_value(value),
                        ensure_ascii=False,
                        default=str,
                    )

                return value

            # Write the collected executed-rule results to CSV and JSON.
            with (
                open(
                    csv_path,
                    "w",
                    newline="",
                    encoding="utf-8-sig",
                ) as csv_file,
                open(
                    json_path,
                    "w",
                    encoding="utf-8",
                ) as json_file,
            ):
                writer = csv.writer(csv_file)
                writer.writerow(columns)

                json_file.write("[\n")

                for row in result_rows:
                    record = row.asDict(recursive=True)

                    writer.writerow([
                        csv_value(record.get(name))
                        for name in columns
                    ])

                    if exported_rows:
                        json_file.write(",\n")

                    json.dump(
                        report_safe_value(record),
                        json_file,
                        ensure_ascii=False,
                        default=str,
                    )

                    exported_rows += 1

                json_file.write("\n]\n")

            if exported_rows == 0:
                raise ValueError(
                    "No executed result rows were written. "
                    "Rerun quality checks before exporting again."
                )

            print(
                f"Export completed: "
                f"{exported_rows:,} executed rule result rows."
            )
            print("Executed rule results CSV:", csv_path)
            print("Executed rule results JSON:", json_path)
            print(
                "These files contain the executed rule results only. "
            )

        except Exception as exc:
            print(f"Export failed: {type(exc).__name__}: {exc}")
            print(
                "If export failed after writing started, partial files "
                "may remain in the export directory."
            )

        finally:
            set_busy(False)


def on_export_catalog(_, mode="overwrite"):
    with message_out:
        clear_output(wait=True)

        results_df = state.get("results")

        if results_df is None:
            print("Complete a successful quality run before exporting.")
            return

        set_busy(True)

        try:
            entered_name = catalog_table_name.value.strip()

            if not entered_name:
                raise ValueError(
                    "Enter a destination table name: "
                    "schema.table or catalog.schema.table."
                )

            parts = [part.strip() for part in entered_name.split(".")]

            if len(parts) not in (2, 3):
                raise ValueError(
                    "Use schema.table or catalog.schema.table."
                )

            # Deliberately allow only simple identifiers.
            # Names containing spaces, hyphens, or backticks are rejected.
            if any(
                not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part)
                for part in parts
            ):
                raise ValueError(
                    "Each name component must start with a letter or "
                    "underscore and contain only letters, digits, "
                    "or underscores."
                )

            # Resolve two-part names against the current catalog.
            if len(parts) == 2:
                current_catalog = spark.sql(
                    "SELECT current_catalog() AS catalog_name"
                ).first()["catalog_name"]

                parts = [current_catalog] + parts

            # Quote each identifier component separately.
            quoted_name = ".".join(
                "`" + part.replace("`", "``") + "`"
                for part in parts
            )

            display_name = ".".join(parts)

            if not results_df.take(1):
                raise ValueError(
                    "The executed rule results table is empty. "
                    "Run quality checks before exporting."
                )

            if mode not in ("overwrite", "append"):
                raise ValueError(
                    "Catalog write mode must be 'overwrite' or 'append'."
                )

            print(
                f"Writing executed rule results to {display_name} "
                f"(mode: {mode})..."
            )

            writer = (
                results_df.write
                .format("delta")
                .mode(mode)
            )

            if mode == "overwrite":
                print(
                    "Existing destination data and schema will be replaced."
                )
                writer = writer.option("overwriteSchema", "true")
            else:
                print(
                    "Results will be appended without replacing existing rows."
                )

            writer.saveAsTable(quoted_name)

            print("Catalog export completed.")
            print("Destination table:", display_name)

            if mode == "append":
                print(
                    "Executed-rule results from this run were appended. "
                    "Existing rows were preserved."
                )
            else:
                print(
                    "The table contains the executed-rule results "
                    "from the latest successful run."
                )

        except Exception as exc:
            print(
                f"Catalog export failed: "
                f"{type(exc).__name__}: {exc}"
            )

        finally:
            set_busy(False)

# ---------- Layout ----------
manual_checks = widgets.VBox([
    widgets.HTML("<h3>2. Configure quality checks</h3>"),
    widgets.HTML(
        "<div style='color:#555;margin-bottom:6px;'>"
        "All-column profiling is always included in the dashboard. "
        "The controls below determine which additional validation rules run. "
        "Column-specific dropdowns can check columns outside the selected list."
        "</div>"
    ),
    auto_suggest,
        widgets.HTML(
        "<div style='color:#555;'>"
        "Auto-suggestions consider every column in the validation dataset, "
        "regardless of the column selection. Suggestions with confidence "
        "&gt;= 0.75 are attempted. Manual and suggested rules can overlap "
        "and produce repeated checks."
        "</div>"
    ),
    missing_check,
    unique_check,
    widgets.HTML("<hr><b>Optional column-specific checks</b>"),
    widgets.HBox([allowed_column, allowed_values]),
    widgets.HBox([range_column, min_value, max_value]),
    widgets.HBox([regex_column, regex_pattern]),
    widgets.HBox([recent_column, max_age_days]),
    widgets.HTML("<hr><b>Consistency: Levenshtein similarity</b>"),
    widgets.HBox([
        similarity_column_1,
        similarity_column_2,
        similarity_threshold,
    ]),
])

app = widgets.VBox([
    title,
    widgets.HTML("<h3>1. Load data</h3>"),
    source_type,
    source_value,
    widgets.HBox([load_mode, sample_rows]),
    load_button,
    dataset_status,
    preview_out,
    widgets.HTML(
        "<h3>Columns for manual checks and full-source profiling</h3>"
        "<div style='color:#555;margin-bottom:8px;'>"
        "These selections control manual completeness checks, "
        "manual uniqueness checks, and the separate full-source "
        "profile table. Automatic suggestions and overall profile "
        "cards always consider all columns in the validation dataset."
        "</div>"
    ),
    column_select,
    manual_checks,
    widgets.HTML("<h3>3. Run and export</h3>"),
        widgets.HTML(
        "<h4>Export executed results to files</h4>"
    ),
    export_directory,
    widgets.HBox([run_button, export_button]),

    widgets.HTML(
        "<h4>Export executed results to a catalog table</h4>"
        "<div style='color:#555;margin-bottom:8px;'>"
        "Enter schema.table or catalog.schema.table. "
        "The parent catalog and schema must already exist. "
        "Both buttons create the destination table if it is missing. "
        "Export to catalog replaces existing data and schema. "
        "Append to catalog adds results while preserving existing rows."
        "</div>"
        "<div style='color:#b45309;margin-bottom:8px;'>"
        "Warning: use a dedicated quality-results table. "
        "Do not enter your source dataset table name."
        "</div>"
    ),
    catalog_table_name,
    widgets.HBox(
        [export_catalog_button, append_catalog_button],
        layout=widgets.Layout(gap="8px"),
    ),
    run_status,
    message_out,
    dashboard_out,
])

load_button.on_click(on_load)
run_button.on_click(on_run)

for callback in list(export_button._click_handlers.callbacks):
    export_button.on_click(callback, remove=True)

export_button.on_click(on_export)

export_catalog_button.on_click(on_export_catalog)

def on_append_catalog(_):
    on_export_catalog(_, mode="append")
append_catalog_button.on_click(on_append_catalog)

display(app)

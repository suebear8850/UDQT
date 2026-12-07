"""
DataQualityChecker: main facade that holds state
(df, results, dataset_name, critical_columns) and delegates
to expectations, similarity, reporting, and suggestion modules.
"""

import json
from typing import Optional, List, Dict, Any

from pyspark.sql import DataFrame
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
)

from data_quality import expectations as exp
from data_quality import similarity as sim
from data_quality import reporting as rep
from data_quality import suggestion as sug
from data_quality.utils import report_safe_value


class DataQualityChecker:
    """
    Orchestrate data quality checks for a PySpark DataFrame.

    This class stores the dataset, accumulates rule results, and
    provides helpers to:
    - run expectations (single- and multi-column)
    - run similarity analysis
    - generate and apply suggestions
    - build or export comprehensive reports

    Dataset operations are delegated to the supporting modules.
    Rule-result metadata remains a Python list on the driver.
    """

    # The result schema will be reconciled with expectations.py
    # when that module is migrated.
    #
    # "details" is JSON text because rule-specific metadata may
    # contain heterogeneous dictionaries and nested values.
    RESULTS_SCHEMA = StructType(
        [
            StructField("column", StringType(), True),
            StructField("rule", StringType(), True),
            StructField("success_rate", DoubleType(), True),
            StructField("dimension", StringType(), True),
            StructField("details", StringType(), True),
        ]
    )

    def __init__(
        self,
        df: DataFrame,
        dataset_name: str = "Unknown Dataset",
        critical_columns: Optional[List[str]] = None,
    ) -> None:
        self.df = df
        self.spark = df.sparkSession
        self.results: List[Dict[str, Any]] = []
        self.dataset_name = dataset_name
        self.user_specified_critical_columns = (
            list(critical_columns) if critical_columns else []
        )

    # -------- Dataset Management --------

    def set_dataset_name(self, dataset_name: str) -> None:
        """Set or update the dataset name for this checker instance."""
        self.dataset_name = dataset_name

    def get_dataset_name(self) -> str:
        """Get the current dataset name."""
        return self.dataset_name

    def set_critical_columns(
        self,
        critical_columns: List[str],
    ) -> None:
        """Set or update the list of user-specified critical columns."""
        self.user_specified_critical_columns = (
            list(critical_columns) if critical_columns else []
        )

    def get_critical_columns(self) -> List[str]:
        """Get a copy of the user-specified critical columns."""
        return self.user_specified_critical_columns.copy()

    def add_critical_column(self, column_name: str) -> None:
        """Add a single column to the critical columns list."""
        if column_name not in self.user_specified_critical_columns:
            self.user_specified_critical_columns.append(column_name)

    def remove_critical_column(self, column_name: str) -> None:
        """Remove a column from the critical columns list."""
        if column_name in self.user_specified_critical_columns:
            self.user_specified_critical_columns.remove(column_name)

    # -------- Single-column expectations --------

    def expect_column_values_to_not_be_null(
        self,
        column: str,
    ) -> None:
        """Expect column values to be non-null (Completeness)."""
        exp.expect_column_values_to_not_be_null(
            self.df,
            self.results,
            column,
        )

    def expect_column_values_to_be_unique(
        self,
        column: str,
    ) -> None:
        """Expect column values to be unique (Uniqueness)."""
        exp.expect_column_values_to_be_unique(
            self.df,
            self.results,
            column,
        )

    def expect_column_values_to_be_in_set(
        self,
        column: str,
        allowed_values,
    ) -> None:
        """Expect column values to be in an allowed set (Validity)."""
        exp.expect_column_values_to_be_in_set(
            self.df,
            self.results,
            column,
            allowed_values,
        )

    def expect_column_values_to_match_regex(
        self,
        column: str,
        pattern: str,
    ) -> None:
        """Expect column values to match a regular expression (Validity)."""
        exp.expect_column_values_to_match_regex(
            self.df,
            self.results,
            column,
            pattern,
        )

    def expect_column_values_to_be_in_range(
        self,
        column: str,
        min_val,
        max_val,
    ) -> None:
        """Expect column values to fall within a numeric range (Validity)."""
        exp.expect_column_values_to_be_in_range(
            self.df,
            self.results,
            column,
            min_val,
            max_val,
        )

    def expect_column_values_to_be_in_date_range(
        self,
        column: str,
        min_date,
        max_date,
    ) -> None:
        """Expect dates to be between min_date and max_date (Validity)."""
        exp.expect_column_values_to_be_in_date_range(
            self.df,
            self.results,
            column,
            min_date,
            max_date,
        )

    def expect_column_values_to_be_recent(
        self,
        column: str,
        max_age_days: int,
        reference_date=None,
    ) -> None:
        """Expect dates to be within the last max_age_days (Timeliness)."""
        exp.expect_column_values_to_be_recent(
            self.df,
            self.results,
            column,
            max_age_days,
            reference_date=reference_date,
        )

    def expect_column_values_to_match_reference(
        self,
        column: str,
        reference_series_or_set,
    ) -> None:
        """
        Expect values to match reference values (Accuracy).

        Retain the existing parameter name for keyword-call compatibility.
        Supported reference input types will be defined in expectations.py.
        """
        exp.expect_column_values_to_match_reference(
            self.df,
            self.results,
            column,
            reference_series_or_set,
        )

    # -------- Multi-column expectations --------

    def expect_columns_values_to_not_be_null(self, columns) -> None:
        exp.expect_columns_values_to_not_be_null(
            self.df,
            self.results,
            columns,
        )

    def expect_columns_values_to_be_unique(self, columns) -> None:
        exp.expect_columns_values_to_be_unique(
            self.df,
            self.results,
            columns,
        )

    def expect_columns_values_to_be_in_sets(
        self,
        columns,
        allowed_values,
    ) -> None:
        exp.expect_columns_values_to_be_in_sets(
            self.df,
            self.results,
            columns,
            allowed_values,
        )

    def expect_columns_values_to_match_patterns(
        self,
        columns,
        patterns_dict,
    ) -> None:
        exp.expect_columns_values_to_match_patterns(
            self.df,
            self.results,
            columns,
            patterns_dict,
        )

    def expect_columns_values_to_be_in_ranges(
        self,
        columns,
        ranges_dict,
    ) -> None:
        exp.expect_columns_values_to_be_in_ranges(
            self.df,
            self.results,
            columns,
            ranges_dict,
        )

    # -------- Similarity --------

    def analyze_column_similarity_levenshtein(
        self,
        column1: str,
        column2: str,
        similarity_threshold: float = 0.8,
    ) -> Dict[str, Any]:
        """Analyze Levenshtein similarity between two columns."""
        return sim.analyze_column_similarity_levenshtein(
            self.df,
            self.results,
            column1,
            column2,
            similarity_threshold=similarity_threshold,
        )

    def get_similarity_summary_table(
        self,
        similarity_threshold: float = 0.8,
    ) -> DataFrame:
        """Return a PySpark summary DataFrame of similarity analyses."""
        return sim.get_similarity_summary_table(
            self.results,
            similarity_threshold=similarity_threshold,
            spark=self.spark,
        )

    def get_detailed_similarity_comparisons(
        self,
        column1: str,
        column2: str,
        min_similarity: float = 0.0,
        max_similarity: float = 1.0,
    ) -> DataFrame:
        """Return a PySpark DataFrame of row-level similarity comparisons."""
        return sim.get_detailed_similarity_comparisons(
            self.results,
            column1,
            column2,
            min_similarity=min_similarity,
            max_similarity=max_similarity,
            spark=self.spark,
        )

    # -------- JSON rules --------

    def run_rules_from_json(
        self,
        rules: Dict[str, List[Dict[str, Any]]],
    ) -> None:
        """
        Run expectations from a dictionary such as:
        {"expect_...": [{"column": "x", ...}, ...], ...}.
        """
        for expectation, configs in rules.items():
            method = getattr(self, expectation, None)

            if not callable(method):
                print(f"Warning: {expectation} not implemented.")
                continue

            for config in configs:
                method(**config)

    # -------- Auto-suggestion --------

    def generate_suggestions(
        self,
        columns: Optional[List[str]] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate validation suggestions based on the PySpark DataFrame.

        Args:
            columns: Columns to analyze. None analyzes all columns.
            options: Configuration options from suggestion.DEFAULT_OPTIONS.

        Returns:
            Suggestion dictionaries containing column, method, params,
            confidence, reason, and dimension.
        """
        return sug.generate_suggestions(
            self.df,
            columns=columns,
            options=options,
        )

    def _apply_suggestions(
        self,
        suggestions: List[Dict[str, Any]],
        auto_apply: bool = False,
    ) -> List[Dict[str, Any]]:
        """Apply eligible suggestions and return those that succeeded."""
        applied_suggestions: List[Dict[str, Any]] = []

        for suggestion in suggestions:
            if (
                not auto_apply
                and suggestion.get("confidence", 0) < 0.8
            ):
                continue

            method_name = suggestion["method"]
            params = suggestion["params"].copy()
            params["column"] = suggestion["column"]

            method = getattr(self, method_name, None)

            if not callable(method):
                print(
                    f"Warning: Method {method_name} "
                    "not found on DataQualityChecker"
                )
                continue

            try:
                method(**params)
                applied_suggestions.append(suggestion)
            except Exception as exc:
                print(
                    f"Warning: Failed to apply suggestion "
                    f"{method_name} for column "
                    f"{suggestion['column']}: {exc}"
                )

        return applied_suggestions

    def apply_suggestions(
        self,
        suggestions: List[Dict[str, Any]],
        auto_apply: bool = False,
    ) -> int:
        """
        Apply suggested validations.

        If auto_apply is False, apply only suggestions with
        confidence >= 0.8. Otherwise, attempt all suggestions.

        Returns:
            Number of suggestions successfully applied.
        """
        return len(
            self._apply_suggestions(
                suggestions,
                auto_apply=auto_apply,
            )
        )

    def suggest_and_apply(
        self,
        columns: Optional[List[str]] = None,
        options: Optional[Dict[str, Any]] = None,
        auto_apply: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate suggestions and apply eligible validations.

        Returns:
            All generated suggestions, the successful application count,
            and the suggestions successfully applied.
        """
        suggestions = self.generate_suggestions(
            columns=columns,
            options=options,
        )

        applied_suggestions = self._apply_suggestions(
            suggestions,
            auto_apply=auto_apply,
        )

        return {
            "suggestions": suggestions,
            "applied_count": len(applied_suggestions),
            "applied_suggestions": applied_suggestions,
        }

    # -------- Results and reporting --------

    def get_results(self) -> DataFrame:
        """
        Return validation results as a PySpark DataFrame.

        Columns:
            column: Column name or comma-separated column names.
            rule: Short rule label.
            success_rate: Percentage of records that passed, from 0–100.
            dimension: Data quality dimension.
            details: JSON-encoded rule-specific metadata.

        The original dictionaries remain available in self.results.
        Additional top-level result keys are not included in this
        tabular projection.
        """
        rows = []

        for result in self.results:
            column = result.get("column")

            if isinstance(column, (list, tuple)):
                column = ", ".join(str(item) for item in column)
            elif column is not None:
                column = str(column)

            rule = result.get("rule")
            dimension = result.get("dimension")
            success_rate = result.get("success_rate")
            details = result.get("details")

            rows.append(
                (
                    column,
                    str(rule) if rule is not None else None,
                    (
                        float(success_rate)
                        if success_rate is not None
                        else None
                    ),
                    str(dimension) if dimension is not None else None,
                    (
                        json.dumps(
                            report_safe_value(details),
                            default=str,
                            ensure_ascii=False,
                        )
                        if details is not None
                        else None
                    ),
                )
            )

        return self.spark.createDataFrame(
            rows,
            schema=self.RESULTS_SCHEMA,
        )

    def get_comprehensive_results(
        self,
        title: str = "Data Quality Report",
        dimensions_filter: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Build a report dictionary for the current dataset and results.

        When dimensions_filter is provided, only those dimensions
        contribute to the reported scores.
        """
        return rep.get_comprehensive_results(
            self.df,
            self.results,
            self.dataset_name,
            self.user_specified_critical_columns,
            title=title,
            dimensions_filter=dimensions_filter,
        )

    def save_comprehensive_results_to_csv(
        self,
        title: str = "Data Quality Report",
        csv_filename: str = "data_quality_history.csv",
        include_field_summary: bool = True,
        dimensions_filter: Optional[List[str]] = None,
    ):
        """
        Delegate report-history export to reporting.py.

        CSV append and output-path behavior are implemented there.
        """
        return rep.save_comprehensive_results_to_csv(
            self.df,
            self.results,
            self.dataset_name,
            self.user_specified_critical_columns,
            title=title,
            csv_filename=csv_filename,
            include_field_summary=include_field_summary,
            dimensions_filter=dimensions_filter,
        )

    def save_field_summary_to_csv(
        self,
        title: str = "Data Quality Report",
        csv_filename: str = "field_summary_history.csv",
    ):
        """Delegate field-summary export to reporting.py."""
        return rep.save_field_summary_to_csv(
            self.df,
            self.dataset_name,
            self.user_specified_critical_columns,
            title=title,
            csv_filename=csv_filename,
        )
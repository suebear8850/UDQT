"""Unit and integration tests for data_quality.pipeline using PySpark."""

import csv

import pytest
from pyspark.sql import DataFrame

from data_quality import (
    DEFAULT_THRESHOLDS,
    compare_schema,
    compare_snapshots,
    compare_snapshots_multi,
    compare_volume,
    detect_identical_or_stale,
    load_dataframe,
    DataQualityChecker,
)


# -------- Test helpers --------

def _frame(spark, rows, schema="id long, x long"):
    """Create a small Spark DataFrame with an explicit schema."""
    return spark.createDataFrame(rows, schema=schema)


def _snapshot(spark, ids):
    """Build a snapshot with nullable IDs and populated numeric values."""
    return _frame(
        spark,
        [
            (identifier, (index + 1) * 10)
            for index, identifier in enumerate(ids)
        ],
    )


def _write_csv(path, columns, rows, delimiter=","):
    """Write a single driver-local CSV fixture."""
    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile, delimiter=delimiter)
        writer.writerow(columns)
        writer.writerows(rows)


def _assert_loaded_csv(df):
    """Check the shared two-row CSV fixture without inference assumptions."""
    assert isinstance(df, DataFrame)
    assert df.columns == ["id", "x"]
    assert sorted(
        (row["id"], row["x"]) for row in df.collect()
    ) == [(1, 10), (2, 20)]


def _simple_rules_runner(df, results):
    checker = DataQualityChecker(df, dataset_name="")
    checker.results = results
    checker.expect_column_values_to_not_be_null("id")
    checker.expect_column_values_to_be_unique("id")


# -------- compare_schema --------

def test_compare_schema_no_changes(spark):
    df = _frame(spark, [(1, 3), (2, 4)], "a long, b long")

    out = compare_schema(df, df.select("*"), check_dtypes=False)

    assert out == {
        "added": [],
        "removed": [],
        "type_changes": [],
    }


def test_compare_schema_added_removed(spark):
    df_baseline = _frame(spark, [(1, 2)], "a long, b long")
    df_current = _frame(spark, [(1, 3)], "a long, c long")

    out = compare_schema(
        df_baseline,
        df_current,
        check_dtypes=False,
    )

    assert out["added"] == ["c"]
    assert out["removed"] == ["b"]
    assert out["type_changes"] == []


def test_compare_schema_type_changes(spark):
    df_baseline = _frame(
        spark,
        [(1, "x"), (2, "y")],
        "a long, b string",
    )
    df_current = _frame(
        spark,
        [(1.0, "x"), (2.0, "y")],
        "a double, b string",
    )

    out = compare_schema(
        df_baseline,
        df_current,
        check_dtypes=True,
    )

    assert out["added"] == []
    assert out["removed"] == []
    assert out["type_changes"] == [
        {
            "column": "a",
            "baseline_dtype": "bigint",
            "current_dtype": "double",
        }
    ]


# -------- compare_volume --------

def test_compare_volume_basic(spark):
    df_b = _frame(spark, [(1,), (2,), (3,)], "x long")
    df_c = _frame(
        spark,
        [(1,), (2,), (3,), (4,), (5,)],
        "x long",
    )

    out = compare_volume(df_b, df_c)

    assert out["row_count_baseline"] == 3
    assert out["row_count_current"] == 5
    assert out["pct_change"] == pytest.approx(66.67)
    assert out["no_new_data"] is None


def test_compare_volume_no_new_data_by_date(spark):
    df_b = _frame(
        spark,
        [(1, "2024-01-01"), (2, "2024-01-02")],
        "id long, dt string",
    )
    df_c = df_b.select("*")

    out = compare_volume(df_b, df_c, date_column="dt")

    assert out["no_new_data"] is True


def test_compare_volume_new_data_by_date(spark):
    df_b = _frame(
        spark,
        [(1, "2024-01-01")],
        "id long, dt string",
    )
    df_c = _frame(
        spark,
        [(1, "2024-01-01"), (2, "2024-01-03")],
        "id long, dt string",
    )

    out = compare_volume(df_b, df_c, date_column="dt")

    assert out["no_new_data"] is False


def test_compare_volume_drop_pct(spark):
    df_b = spark.range(100).selectExpr("id AS x")
    df_c = spark.range(80).selectExpr("id AS x")

    out = compare_volume(df_b, df_c)

    assert out["row_count_baseline"] == 100
    assert out["row_count_current"] == 80
    assert out["pct_change"] == -20.0


@pytest.mark.parametrize(
    "baseline_dates, current_dates, expected",
    [
        ([None], [None], True),
        (["2024-01-01"], ["invalid"], True),
        ([None], ["2024-01-01"], False),
    ],
)
def test_compare_volume_missing_or_invalid_dates(
    spark, baseline_dates, current_dates, expected
):
    df_b = _frame(
        spark,
        [(value,) for value in baseline_dates],
        "dt string",
    )
    df_c = _frame(
        spark,
        [(value,) for value in current_dates],
        "dt string",
    )

    out = compare_volume(df_b, df_c, date_column="dt")

    assert out["no_new_data"] is expected


def test_compare_volume_empty_baseline(spark):
    df_b = _frame(spark, [], "x long")
    df_c = _frame(spark, [(1,)], "x long")

    out = compare_volume(df_b, df_c)

    # Preserve the implementation's zero-baseline convention.
    assert out["row_count_baseline"] == 0
    assert out["row_count_current"] == 1
    assert out["pct_change"] == 0.0


# -------- detect_identical_or_stale --------

def test_detect_identical_or_stale_different_row_count(spark):
    df_b = _snapshot(spark, [1, 2, 3])
    df_c = _snapshot(spark, [1, 2])

    out = detect_identical_or_stale(df_b, df_c, key_column="id")

    assert out == {
        "identical": False,
        "stale_warning": False,
        "reason": None,
    }


def test_detect_identical_or_stale_same_row_count_no_key(spark):
    df_b = _frame(spark, [(1,), (2,), (3,)], "x long")
    df_c = df_b.select("*")

    out = detect_identical_or_stale(df_b, df_c)

    assert out["stale_warning"] is True
    assert out["identical"] is False
    assert "Same row count" in (out["reason"] or "")
    assert "no key column" in (out["reason"] or "").lower()


def test_detect_identical_or_stale_same_key_set(spark):
    df_b = _frame(
        spark,
        [(1, 10), (2, 20), (3, 30)],
        "id long, v long",
    )
    df_c = _frame(
        spark,
        [(1, 10), (2, 20), (3, 99)],
        "id long, v long",
    )

    out = detect_identical_or_stale(df_b, df_c, key_column="id")

    assert out["identical"] is True
    assert out["stale_warning"] is True
    assert "identical or nearly identical" in (
        out["reason"] or ""
    ).lower()


def test_detect_identical_or_stale_different_key_set(spark):
    df_b = _snapshot(spark, [1, 2, 3])
    df_c = _snapshot(spark, [1, 2, 4])

    out = detect_identical_or_stale(df_b, df_c, key_column="id")

    assert out["stale_warning"] is False
    assert out["identical"] is False


def test_detect_identical_or_stale_multi_column_key_identical(spark):
    df_b = _frame(
        spark,
        [(1, 10, 100), (1, 20, 200)],
        "a long, b long, v long",
    )
    df_c = _frame(
        spark,
        [(1, 10, 100), (1, 20, 999)],
        "a long, b long, v long",
    )

    out = detect_identical_or_stale(
        df_b,
        df_c,
        key_column=["a", "b"],
    )

    assert out["identical"] is True
    assert out["stale_warning"] is True


def test_detect_identical_or_stale_all_null_keys(spark):
    df_b = _snapshot(spark, [None, None])
    df_c = _snapshot(spark, [None, None])

    out = detect_identical_or_stale(df_b, df_c, key_column="id")

    assert out["identical"] is False
    assert out["stale_warning"] is True
    assert "all null" in out["reason"]


def test_detect_identical_or_stale_tolerance(spark):
    df_b = _snapshot(spark, [1, 2, 3])
    df_c = _snapshot(spark, [1, 2, 4])

    # Intersection/union = 2/4 = 50%.
    out = detect_identical_or_stale(
        df_b,
        df_c,
        key_column="id",
        tolerance_pct=50.0,
    )

    assert out["identical"] is True
    assert out["stale_warning"] is True


# -------- compare_snapshots --------

def test_compare_snapshots_passed_no_thresholds(spark):
    df_b = _snapshot(spark, [1, 2, 3])
    df_c = _snapshot(spark, [1, 2, 3, 4])

    out = compare_snapshots(
        df_b,
        df_c,
        _simple_rules_runner,
        warn_on_stale=False,
    )

    assert out["passed"] is True
    assert "comparison" in out
    assert "schema_changes" in out
    assert "volume" in out
    assert out["volume"]["row_count_baseline"] == 3
    assert out["volume"]["row_count_current"] == 4
    assert out["schema_changes"]["added"] == []
    assert out["schema_changes"]["removed"] == []


def test_compare_snapshots_fail_on_schema_change(spark):
    df_b = _frame(spark, [(1, 10), (2, 20)], "id long, a long")
    df_c = _frame(spark, [(1, 10), (2, 20)], "id long, b long")

    out = compare_snapshots(
        df_b,
        df_c,
        _simple_rules_runner,
        fail_on_schema_change=True,
        warn_on_stale=False,
    )

    assert out["passed"] is False
    assert any("Schema change" in warning for warning in out["warnings"])
    assert "a" in out["schema_changes"]["removed"]
    assert "b" in out["schema_changes"]["added"]


def test_compare_snapshots_fail_on_volume_drop(spark):
    df_b = _snapshot(spark, [1, 2, 3, 4, 5])
    df_c = _snapshot(spark, [1, 2])

    out = compare_snapshots(
        df_b,
        df_c,
        _simple_rules_runner,
        fail_on_volume_drop_pct=-30,
        warn_on_stale=False,
    )

    assert out["passed"] is False
    assert any("Volume drop" in warning for warning in out["warnings"])
    assert out["volume"]["pct_change"] == -60.0


def test_compare_snapshots_fail_on_min_overall_health(spark):
    df_b = _snapshot(spark, [1, 2, 3])
    df_c = _snapshot(spark, [1, 2, None])

    out = compare_snapshots(
        df_b,
        df_c,
        _simple_rules_runner,
        min_overall_health=100.0,
        warn_on_stale=False,
    )

    assert out["passed"] is False
    assert out["below_threshold"]["overall"] is True
    assert any(
        "below threshold" in warning.lower()
        for warning in out["warnings"]
    )


def test_compare_snapshots_warn_on_stale(spark):
    df_b = _snapshot(spark, [1, 2, 3])
    df_c = df_b.select("*")

    out = compare_snapshots(
        df_b,
        df_c,
        _simple_rules_runner,
        warn_on_stale=True,
        stale_key_column="id",
    )

    assert out["stale"]["stale_warning"] is True
    assert out["stale"]["identical"] is True
    assert any(
        "identical" in warning.lower()
        or "stale" in warning.lower()
        for warning in out["warnings"]
    )
    assert out["passed"] is True


def test_compare_snapshots_min_per_dimension(spark):
    df_b = _frame(
        spark,
        [(1, "a"), (2, "a"), (3, "a")],
        "id long, status string",
    )
    df_c = _frame(
        spark,
        [(1, "a"), (2, "b"), (None, "c")],
        "id long, status string",
    )

    out = compare_snapshots(
        df_b,
        df_c,
        _simple_rules_runner,
        min_per_dimension={"Completeness": 100.0},
        warn_on_stale=False,
    )

    assert out["passed"] is False
    assert "Completeness" in out["below_threshold"]["dimensions"]


def test_compare_snapshots_no_new_data_fails(spark):
    df_b = _frame(
        spark,
        [(1, "2024-01-01"), (2, "2024-01-02")],
        "id long, dt string",
    )

    out = compare_snapshots(
        df_b,
        df_b.select("*"),
        _simple_rules_runner,
        date_column="dt",
        warn_on_stale=False,
    )

    assert out["passed"] is False
    assert out["volume"]["no_new_data"] is True
    assert any(
        "No new data by date" in warning
        for warning in out["warnings"]
    )


# -------- load_dataframe --------

def test_load_dataframe_passthrough(spark):
    df = _frame(spark, [(1, 3), (2, 4)], "a long, b long")

    out = load_dataframe(df)

    assert out is df


def test_load_dataframe_str_path(spark, tmp_path):
    csv_path = tmp_path / "data.csv"
    _write_csv(csv_path, ["id", "x"], [(1, 10), (2, 20)])

    out = load_dataframe(str(csv_path), spark=spark)

    _assert_loaded_csv(out)


def test_load_dataframe_path_object(spark, tmp_path):
    csv_path = tmp_path / "data.csv"
    _write_csv(csv_path, ["id", "x"], [(1, 10), (2, 20)])

    out = load_dataframe(csv_path, spark=spark)

    _assert_loaded_csv(out)


def test_load_dataframe_read_csv_kwargs(spark, tmp_path):
    csv_path = tmp_path / "data.csv"
    _write_csv(
        csv_path,
        ["id", "x"],
        [(1, 10), (2, 20)],
        delimiter="\t",
    )

    out = load_dataframe(csv_path, spark=spark, sep="\t")

    _assert_loaded_csv(out)


def test_load_dataframe_explicit_schema(spark, tmp_path):
    csv_path = tmp_path / "data.csv"
    _write_csv(csv_path, ["id", "x"], [(1, 10), (2, 20)])

    out = load_dataframe(
        csv_path,
        spark=spark,
        schema="id long, x long",
    )

    _assert_loaded_csv(out)
    assert out.schema["id"].dataType.simpleString() == "bigint"
    assert out.schema["x"].dataType.simpleString() == "bigint"


# -------- compare_snapshots with paths --------

def test_compare_snapshots_with_paths(spark, tmp_path):
    path_b = tmp_path / "baseline.csv"
    path_c = tmp_path / "current.csv"

    _write_csv(
        path_b,
        ["id", "x"],
        [(1, 10), (2, 20), (3, 30)],
    )
    _write_csv(
        path_c,
        ["id", "x"],
        [(1, 10), (2, 20), (3, 30), (4, 40)],
    )

    out = compare_snapshots(
        path_b,
        path_c,
        _simple_rules_runner,
        spark=spark,
        warn_on_stale=False,
    )

    assert out["passed"] is True
    assert out["volume"]["row_count_baseline"] == 3
    assert out["volume"]["row_count_current"] == 4


# -------- use_default_thresholds --------

def test_use_default_thresholds_applies_defaults_when_none(spark):
    assert DEFAULT_THRESHOLDS["min_overall_health"] == 80
    assert DEFAULT_THRESHOLDS["fail_on_volume_drop_pct"] == -25

    df_b = _snapshot(spark, [1, 2, 3])
    df_c = _snapshot(spark, [1, 2])

    out = compare_snapshots(
        df_b,
        df_c,
        _simple_rules_runner,
        use_default_thresholds=True,
        warn_on_stale=False,
    )

    assert out["passed"] is False
    assert any("Volume drop" in warning for warning in out["warnings"])
    assert out["volume"]["pct_change"] == pytest.approx(-33.33)


def test_use_default_thresholds_does_not_override_explicit(spark):
    df_b = _snapshot(spark, [1, 2, 3, 4, 5])
    df_c = _snapshot(spark, [1, 2])

    out = compare_snapshots(
        df_b,
        df_c,
        _simple_rules_runner,
        use_default_thresholds=True,
        fail_on_volume_drop_pct=-80,
        warn_on_stale=False,
    )

    assert out["passed"] is True
    assert out["volume"]["pct_change"] == -60.0


# -------- compare_snapshots_multi --------

def test_compare_snapshots_multi_fewer_than_two(spark):
    df = _snapshot(spark, [1])

    out = compare_snapshots_multi(
        [df],
        _simple_rules_runner,
        warn_on_stale=False,
    )

    assert out == {
        "passed": True,
        "warnings": [],
        "results": [],
    }


def test_compare_snapshots_multi_consecutive_three(spark):
    snapshots = [
        _snapshot(spark, [1, 2, 3]),
        _snapshot(spark, [1, 2, 3, 4]),
        _snapshot(spark, [1, 2, 3, 4, 5]),
    ]

    out = compare_snapshots_multi(
        snapshots,
        _simple_rules_runner,
        mode="consecutive",
        warn_on_stale=False,
    )

    assert out["passed"] is True
    assert len(out["results"]) == 2

    first, second = out["results"]

    assert (first["baseline_index"], first["current_index"]) == (0, 1)
    assert first["volume"]["row_count_baseline"] == 3
    assert first["volume"]["row_count_current"] == 4

    assert (second["baseline_index"], second["current_index"]) == (1, 2)
    assert second["volume"]["row_count_baseline"] == 4
    assert second["volume"]["row_count_current"] == 5


def test_compare_snapshots_multi_baseline_three(spark):
    snapshots = [
        _snapshot(spark, [1, 2, 3]),
        _snapshot(spark, [1, 2, 3, 4]),
        _snapshot(spark, [1, 2, 3, 4, 5]),
    ]

    out = compare_snapshots_multi(
        snapshots,
        _simple_rules_runner,
        mode="baseline",
        warn_on_stale=False,
    )

    assert out["passed"] is True
    assert len(out["results"]) == 2

    first, second = out["results"]

    assert (first["baseline_index"], first["current_index"]) == (0, 1)
    assert (second["baseline_index"], second["current_index"]) == (0, 2)
    assert second["volume"]["row_count_baseline"] == 3
    assert second["volume"]["row_count_current"] == 5


def test_compare_snapshots_multi_aggregate_fail(spark):
    snapshots = [
        _snapshot(spark, [1, 2, 3]),
        _snapshot(spark, [1, 2, 3, 4]),
        _snapshot(spark, [1, 2, None]),
    ]

    out = compare_snapshots_multi(
        snapshots,
        _simple_rules_runner,
        mode="consecutive",
        min_overall_health=100.0,
        warn_on_stale=False,
    )

    assert out["passed"] is False
    assert len(out["results"]) == 2
    assert out["results"][0]["passed"] is True
    assert out["results"][1]["passed"] is False
    assert any(
        "[snapshot_1 vs snapshot_2]" in warning
        for warning in out["warnings"]
    )


def test_compare_snapshots_multi_invalid_mode(spark):
    snapshots = [
        _snapshot(spark, [1]),
        _snapshot(spark, [1, 2]),
    ]

    with pytest.raises(
        ValueError,
        match="mode must be",
    ):
        compare_snapshots_multi(
            snapshots,
            _simple_rules_runner,
            mode="invalid",
        )
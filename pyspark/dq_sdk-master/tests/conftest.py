"""Shared pytest fixtures for data_quality tests."""

from datetime import datetime, timezone

import pytest

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)


@pytest.fixture(scope="session")
def spark():
    """
    Provide one local Spark session for the test session.

    This fixture owns the session and stops it during teardown.
    Intended for standalone local/CI pytest runs.
    """
    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("DataQualityTests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    try:
        yield session
    finally:
        session.stop()


@pytest.fixture
def sample_df(spark):
    """
    Five-row Spark DataFrame with id, name, score, and date.

    The date column uses TimestampType to preserve the timestamp
    nature of the original pandas datetime column.
    """
    schema = StructType(
        [
            StructField("id", LongType(), nullable=False),
            StructField("name", StringType(), nullable=False),
            StructField("score", LongType(), nullable=False),
            StructField("date", TimestampType(), nullable=False),
        ]
    )

    rows = [
        (
            1,
            "Alice",
            10,
            datetime(2024, 1, 1, tzinfo=timezone.utc),
        ),
        (
            2,
            "Bob",
            20,
            datetime(2024, 1, 2, tzinfo=timezone.utc),
        ),
        (
            3,
            "Charlie",
            30,
            datetime(2024, 1, 3, tzinfo=timezone.utc),
        ),
        (
            4,
            "Dave",
            40,
            datetime(2024, 1, 4, tzinfo=timezone.utc),
        ),
        (
            5,
            "Eve",
            50,
            datetime(2024, 1, 5, tzinfo=timezone.utc),
        ),
    ]

    return spark.createDataFrame(rows, schema=schema)


@pytest.fixture
def empty_results():
    """Provide a fresh mutable results list for each test."""
    return []


@pytest.fixture
def sample_results():
    """Provide example result dictionaries for reporting tests."""
    return [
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
        },
        {
            "column": "name",
            "rule": "unique",
            "success_rate": 100.0,
            "details": {
                "total": 5,
                "passed": 5,
                "failed": 0,
            },
            "dimension": "Uniqueness",
        },
    ]
"""
Generate sample business/network CSV: 6 columns, 1000 rows.

- id: fully populated
- customer_id, region, status, amount: approximately 90% populated
- notes: fully null

Run from project root:
    python scripts/generate_sample_data.py

Uses PySpark for the DataFrame and completeness calculations.
Writes one driver-local CSV file for compatibility with existing
sample-data consumers.
"""

import csv
import random
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)


ROWS = 1000
COMPLETENESS = 0.90
SEED = 42

OUTPUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "sample_data.csv"
)


SAMPLE_SCHEMA = StructType(
    [
        StructField("id", LongType(), nullable=False),
        StructField("customer_id", StringType(), nullable=True),
        StructField("region", StringType(), nullable=True),
        StructField("status", StringType(), nullable=True),
        StructField("amount", DoubleType(), nullable=True),
        StructField("notes", StringType(), nullable=True),
    ]
)


def main():
    # A local RNG preserves seeded generation without changing
    # Python's process-wide random state.
    rng = random.Random(SEED)

    ids = list(range(1, ROWS + 1))

    # Preserve the original generation order and random draws.
    customer_ids = [
        f"CUST-{i:05d}" if rng.random() < COMPLETENESS else None
        for i in range(1, ROWS + 1)
    ]

    regions = ["North", "South", "East", "West"]
    region_vals = [
        rng.choice(regions) if rng.random() < COMPLETENESS else None
        for _ in range(ROWS)
    ]

    statuses = ["active", "inactive", "pending"]
    status_vals = [
        rng.choice(statuses) if rng.random() < COMPLETENESS else None
        for _ in range(ROWS)
    ]

    amount_vals = [
        round(rng.uniform(10, 10000), 2)
        if rng.random() < COMPLETENESS
        else None
        for _ in range(ROWS)
    ]

    notes = [None] * ROWS

    rows = list(
        zip(
            ids,
            customer_ids,
            region_vals,
            status_vals,
            amount_vals,
            notes,
        )
    )

    # This standalone script owns its local Spark session.
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("GenerateSampleData")
        .getOrCreate()
    )

    try:
        df = spark.createDataFrame(
            rows,
            schema=SAMPLE_SCHEMA,
        )

        metrics = df.agg(
            F.count(F.lit(1)).alias("__total"),
            *[
                F.count(F.col(column)).alias(f"__non_null_{i}")
                for i, column in enumerate(df.columns)
            ],
        ).first()

        total_rows = int(metrics["__total"])

        completeness = {
            column: (
                round(
                    int(metrics[f"__non_null_{i}"])
                    / total_rows
                    * 100.0,
                    1,
                )
                if total_rows
                else 0.0
            )
            for i, column in enumerate(df.columns)
        }

        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

        # The output is intentionally one local CSV file, not a
        # directory of Spark part files. Suitable for this small fixture.
        with OUTPUT_PATH.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(df.columns)

            for row in df.orderBy("id").toLocalIterator():
                writer.writerow(
                    [
                        "" if value is None else value
                        for value in row
                    ]
                )

        print(
            f"Wrote {OUTPUT_PATH} "
            f"({total_rows} rows, {len(df.columns)} columns)"
        )
        print("Completeness (non-null %):", completeness)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
"""SparkSession factory for ETL and tests."""

from __future__ import annotations

import os

from pyspark.sql import SparkSession


def create_spark_session(
    app_name: str = "student-learning-analytics",
    shuffle_partitions: int = 16,
    driver_memory: str | None = None,
) -> SparkSession:
    """Create or retrieve a configured SparkSession."""
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
    )

    memory = driver_memory or os.environ.get("SPARK_DRIVER_MEMORY")
    if memory:
        builder = builder.config("spark.driver.memory", memory)

    jars = os.environ.get("SPARK_JARS")
    if jars and os.path.exists(jars):
        builder = builder.config("spark.jars", jars)

    return builder.getOrCreate()

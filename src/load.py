"""Idempotent PostgreSQL schema initializer and star-schema loader."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from pyspark.sql import DataFrame

DEFAULT_SCHEMA_PATH = Path("sql/schema.sql")

LOAD_ORDER: tuple[str, ...] = (
    "dim_course",
    "dim_student",
    "dim_activity_type",
    "fact_student_course",
    "fact_daily_activity",
    "data_quality_report",
)

# Indexes dropped during bulk reload of fact_daily_activity and recreated afterward for speed.
DAILY_ACTIVITY_INDEXES: tuple[tuple[str, str], ...] = (
    (
        "idx_fda_activity_type",
        (
            "CREATE INDEX IF NOT EXISTS idx_fda_activity_type "
            "ON fact_daily_activity (activity_type_id)"
        ),
    ),
    (
        "idx_fda_date",
        "CREATE INDEX IF NOT EXISTS idx_fda_date ON fact_daily_activity (date)",
    ),
)


@dataclass(frozen=True)
class PostgresConfig:
    host: str
    port: int
    database: str
    user: str
    password: str

    @classmethod
    def from_env(cls) -> PostgresConfig:
        load_dotenv()
        password = os.environ.get("POSTGRES_PASSWORD")
        if not password:
            raise ValueError("POSTGRES_PASSWORD environment variable must be set.")
        return cls(
            host=os.environ.get("POSTGRES_HOST", "postgres"),
            port=int(os.environ.get("POSTGRES_PORT", "5432")),
            database=os.environ.get("POSTGRES_DB", "student_analytics"),
            user=os.environ.get("POSTGRES_USER", "analytics"),
            password=password,
        )

    @property
    def jdbc_url(self) -> str:
        return (
            f"jdbc:postgresql://{self.host}:{self.port}/{self.database}?reWriteBatchedInserts=true"
        )

    @property
    def jdbc_properties(self) -> dict[str, str]:
        return {
            "user": self.user,
            "password": self.password,
            "driver": "org.postgresql.Driver",
            "batchsize": "25000",
        }


def apply_schema(config: PostgresConfig, schema_path: Path = DEFAULT_SCHEMA_PATH) -> None:
    """Apply idempotent DDL from sql/schema.sql."""
    ddl_sql = schema_path.read_text(encoding="utf-8")
    with (
        psycopg2.connect(
            host=config.host,
            port=config.port,
            dbname=config.database,
            user=config.user,
            password=config.password,
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(ddl_sql)


def truncate_star_schema(config: PostgresConfig) -> None:
    """Truncate all star-schema and quality tables cleanly before an idempotent reload."""
    with (
        psycopg2.connect(
            host=config.host,
            port=config.port,
            dbname=config.database,
            user=config.user,
            password=config.password,
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            """
            TRUNCATE TABLE
                fact_daily_activity,
                fact_student_course,
                data_quality_report,
                dim_activity_type,
                dim_course,
                dim_student
            CASCADE;
            """
        )
        for index_name, _ in DAILY_ACTIVITY_INDEXES:
            cur.execute(f"DROP INDEX IF EXISTS {index_name};")


def recreate_secondary_indexes(config: PostgresConfig) -> None:
    """Recreate analytical indexes on fact_daily_activity after bulk insert."""
    with (
        psycopg2.connect(
            host=config.host,
            port=config.port,
            dbname=config.database,
            user=config.user,
            password=config.password,
        ) as conn,
        conn.cursor() as cur,
    ):
        for _, create_sql in DAILY_ACTIVITY_INDEXES:
            cur.execute(create_sql)
        cur.execute("ANALYZE;")


def fetch_table_row_counts(config: PostgresConfig) -> dict[str, int]:
    """Query exact row counts for all loaded PostgreSQL tables."""
    counts: dict[str, int] = {}
    with (
        psycopg2.connect(
            host=config.host,
            port=config.port,
            dbname=config.database,
            user=config.user,
            password=config.password,
        ) as conn,
        conn.cursor() as cur,
    ):
        for table_name in LOAD_ORDER:
            cur.execute(f"SELECT COUNT(*) FROM {table_name};")
            counts[table_name] = int(cur.fetchone()[0])
    return counts


def load_star_schema(
    tables: dict[str, DataFrame],
    config: PostgresConfig,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, int]:
    """Idempotently initialize schema, truncate, bulk-load all tables, and verify counts."""
    apply_schema(config, schema_path=schema_path)
    truncate_star_schema(config)

    for table_name in LOAD_ORDER:
        df = tables[table_name]
        num_partitions = 8 if table_name == "fact_daily_activity" else 2
        (
            df.repartition(num_partitions)
            .write.mode("append")
            .option("numPartitions", str(num_partitions))
            .jdbc(
                url=config.jdbc_url,
                table=table_name,
                properties=config.jdbc_properties,
            )
        )

    recreate_secondary_indexes(config)
    return fetch_table_row_counts(config)

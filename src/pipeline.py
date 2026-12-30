"""End-to-end Stage 1 ETL pipeline: raw OULAD CSV -> Parquet -> PostgreSQL star schema."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.download import DEFAULT_RAW_DIR
from src.load import PostgresConfig, load_star_schema
from src.quality import run_data_quality_checks
from src.schemas import read_all_raw_tables
from src.spark_session import create_spark_session
from src.transform import build_star_schema, write_parquet_datasets

DEFAULT_PROCESSED_DIR = Path("data/processed")


def run_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    skip_db_load: bool = False,
    shuffle_partitions: int = 16,
) -> dict[str, int]:
    """Run the full Stage 1 pipeline and return PostgreSQL (or Spark) row counts."""
    started = time.perf_counter()
    spark = create_spark_session(shuffle_partitions=shuffle_partitions)
    spark.sparkContext.setLogLevel("WARN")

    try:
        print(f"[1/4] Reading 7 raw OULAD CSV files from {raw_dir} with explicit schemas...")
        raw_tables = read_all_raw_tables(spark, raw_dir)

        print("[2/4] Running data quality checks...")
        quality_report = run_data_quality_checks(spark, raw_tables).cache()

        print("[3/4] Building star-schema tables and writing Parquet outputs...")
        star_tables = build_star_schema(raw_tables)
        star_tables["data_quality_report"] = quality_report

        # Write clean raw-level Parquet tables and star-schema Parquet tables.
        write_parquet_datasets(raw_tables, processed_dir / "clean")
        write_parquet_datasets(star_tables, processed_dir / "star")

        # Re-read star tables from Parquet for deterministic, single-pass JDBC load.
        parquet_star_tables = {
            name: spark.read.parquet(str(processed_dir / "star" / name)) for name in star_tables
        }

        if skip_db_load:
            counts = {name: df.count() for name, df in parquet_star_tables.items()}
        else:
            print("[4/4] Loading star schema into PostgreSQL (idempotent reload)...")
            config = PostgresConfig.from_env()
            counts = load_star_schema(parquet_star_tables, config)

        elapsed = time.perf_counter() - started
        print(f"\nPipeline completed in {elapsed:.1f}s. Row counts:")
        for name, cnt in counts.items():
            print(f"  {name:<24} {cnt:>12,}")
        return counts
    finally:
        spark.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 OULAD PySpark ETL pipeline.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument(
        "--skip-db-load",
        action="store_true",
        help="Write Parquet outputs only without loading PostgreSQL.",
    )
    parser.add_argument("--shuffle-partitions", type=int, default=16)
    args = parser.parse_args(argv)

    run_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        skip_db_load=args.skip_db_load,
        shuffle_partitions=args.shuffle_partitions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

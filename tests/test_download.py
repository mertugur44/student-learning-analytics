"""Tests for OULAD download verification helpers (no network required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.download import (
    EXPECTED_CSV_FILES,
    count_csv_data_rows,
    download_and_extract_oulad,
    verify_raw_files,
)


def test_count_csv_data_rows_excludes_header_and_blank_lines(tmp_path: Path) -> None:
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("col1,col2\n1,a\n2,b\n\n", encoding="utf-8")
    assert count_csv_data_rows(csv_file) == 2


def test_verify_raw_files_raises_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing expected OULAD CSV files"):
        verify_raw_files(tmp_path)


def test_download_skips_network_when_files_already_exist(sample_oulad_dir: Path) -> None:
    counts = download_and_extract_oulad(
        raw_dir=sample_oulad_dir,
        url="https://invalid.example.test/should-not-be-called.zip",
        force=False,
    )
    assert set(counts.keys()) == set(EXPECTED_CSV_FILES)
    assert counts["studentInfo.csv"] == 4
    assert counts["studentVle.csv"] == 8

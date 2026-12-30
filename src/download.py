"""Download and extract the Open University Learning Analytics Dataset (OULAD)."""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

OULAD_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
)

EXPECTED_CSV_FILES: tuple[str, ...] = (
    "assessments.csv",
    "courses.csv",
    "studentAssessment.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentVle.csv",
    "vle.csv",
)

DEFAULT_RAW_DIR = Path("data/raw")


def count_csv_data_rows(csv_path: Path) -> int:
    """Count non-empty data rows (excluding header) in a CSV file."""
    with csv_path.open("rb") as fh:
        # Subtract 1 for the header row; guard against empty files.
        line_count = sum(1 for line in fh if line.strip())
    return max(line_count - 1, 0)


def verify_raw_files(raw_dir: Path) -> dict[str, int]:
    """Verify all 7 expected OULAD CSV files exist and return their row counts."""
    missing = [name for name in EXPECTED_CSV_FILES if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing expected OULAD CSV files in {raw_dir}: {', '.join(missing)}"
        )
    return {name: count_csv_data_rows(raw_dir / name) for name in EXPECTED_CSV_FILES}


def download_and_extract_oulad(
    raw_dir: Path = DEFAULT_RAW_DIR,
    url: str = OULAD_ZIP_URL,
    force: bool = False,
) -> dict[str, int]:
    """Download the official OULAD archive and extract the 7 CSV files into raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)

    already_present = all((raw_dir / name).is_file() for name in EXPECTED_CSV_FILES)
    if already_present and not force:
        print(f"All 7 OULAD CSV files already exist in {raw_dir}; skipping download.")
        return verify_raw_files(raw_dir)

    zip_path = raw_dir / "oulad.zip"
    tmp_zip_path = raw_dir / "oulad.zip.part"

    print(f"Downloading OULAD archive from {url} ...")
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "student-learning-analytics-etl/1.0"},
        )
        with (
            urllib.request.urlopen(request, timeout=180) as response,
            tmp_zip_path.open("wb") as out,
        ):
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_zip_path.replace(zip_path)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if tmp_zip_path.exists():
            tmp_zip_path.unlink()
        raise RuntimeError(
            f"Failed to download OULAD from official UCI URL ({url}): {exc}"
        ) from exc

    print(f"Extracting archive into {raw_dir} ...")
    expected_set = set(EXPECTED_CSV_FILES)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                filename = Path(member.filename).name
                if filename not in expected_set:
                    continue
                target_path = raw_dir / filename
                with zf.open(member, "r") as src, target_path.open("wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    return verify_raw_files(raw_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify OULAD raw CSV files.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Target directory for raw CSV files (default: data/raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing raw CSV files.",
    )
    args = parser.parse_args(argv)

    try:
        row_counts = download_and_extract_oulad(raw_dir=args.raw_dir, force=args.force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\nOULAD CSV row counts (excluding header):")
    total_rows = 0
    for filename, count in row_counts.items():
        total_rows += count
        print(f"  {filename:<26} {count:>12,}")
    print(f"  {'TOTAL':<26} {total_rows:>12,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

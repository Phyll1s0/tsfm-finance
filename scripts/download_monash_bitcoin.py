from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

URLS = {
    "without_missing": "https://zenodo.org/records/5122101/files/bitcoin_dataset_without_missing_values.zip?download=1",
    "with_missing": "https://zenodo.org/records/5121965/files/bitcoin_dataset_with_missing_values.zip?download=1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and parse Monash Bitcoin .tsf data.")
    parser.add_argument(
        "--variant",
        choices=sorted(URLS),
        default="without_missing",
        help="Monash Bitcoin variant to download.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if the zip exists.")
    return parser.parse_args()


def download_file(url: str, destination: Path, force: bool = False) -> None:
    if destination.exists() and not force:
        print(f"Using existing file: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with destination.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
    print(f"Downloaded: {destination}")


def main() -> None:
    from tsfm_finance.data.monash_tsf import read_tsf

    args = parse_args()
    raw_dir = PROJECT_ROOT / "data" / "raw" / "monash"
    processed_dir = PROJECT_ROOT / "data" / "processed" / "monash"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    zip_name = f"bitcoin_dataset_{args.variant}.zip"
    zip_path = raw_dir / zip_name
    download_file(URLS[args.variant], zip_path, force=args.force)

    extract_dir = raw_dir / f"bitcoin_dataset_{args.variant}"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)

    tsf_files = sorted(extract_dir.glob("*.tsf"))
    if not tsf_files:
        raise FileNotFoundError(f"No .tsf files found under {extract_dir}")
    tsf_path = tsf_files[0]
    dataset = read_tsf(tsf_path)

    output_path = processed_dir / f"bitcoin_{args.variant}_long.csv"
    dataset.data.to_csv(output_path, index=False)

    summary = (
        dataset.data.groupby("series_id", as_index=False)
        .agg(
            start=("timestamp", "min"),
            end=("timestamp", "max"),
            length=("value", "count"),
            missing=("value", lambda values: int(pd.isna(values).sum())),
        )
        .sort_values("series_id")
    )
    summary_path = processed_dir / f"bitcoin_{args.variant}_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"Parsed TSF: {tsf_path}")
    print(f"Metadata: {dataset.metadata}")
    print(f"Saved long data: {output_path}")
    print(f"Saved summary: {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

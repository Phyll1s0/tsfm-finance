from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import finlite_feature_columns
from tsfm_finance.data.sequences import FinLiteSequenceDataset
from tsfm_finance.models.finlite import FinLiteTSMixer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether P15 GPU TSMixer training is ready to run.")
    parser.add_argument(
        "--raw-data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv"),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[20, 60])
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p15_gpu_training_readiness_report.md"),
    )
    return parser.parse_args()


def run_command(command: list[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(command, check=False, text=True, capture_output=True, timeout=20)
    except Exception as exc:  # pragma: no cover - environment dependent.
        return 1, str(exc)
    output = "\n".join(part for part in [completed.stdout.strip(), completed.stderr.strip()] if part)
    return int(completed.returncode), output


def find_nvidia_smi() -> str | None:
    candidates = [
        shutil.which("nvidia-smi"),
        "/usr/lib/wsl/lib/nvidia-smi",
        "/usr/bin/nvidia-smi",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def table(rows: list[dict]) -> str:
    if not rows:
        return "(empty)"
    frame = pd.DataFrame(rows)
    columns = list(frame.columns)
    out = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        out.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
    return "\n".join(out)


def inspect_raw(path: Path) -> tuple[list[str], list[dict]]:
    if not path.exists():
        return [f"missing raw data: `{path}`"], []
    data = pd.read_csv(path)
    issues: list[str] = []
    required = {"symbol", "date", "open", "high", "low", "close", "volume"}
    missing = required - set(data.columns)
    if missing:
        issues.append(f"raw data missing columns: {sorted(missing)}")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    rows = [
        {
            "file": str(path),
            "rows": len(data),
            "symbols": data["symbol"].nunique() if "symbol" in data.columns else None,
            "start": data["date"].min().date() if "date" in data.columns and data["date"].notna().any() else "",
            "end": data["date"].max().date() if "date" in data.columns and data["date"].notna().any() else "",
        }
    ]
    return issues, rows


def inspect_features(path: Path, horizons: list[int], context_lengths: list[int]) -> tuple[list[str], list[dict], list[dict]]:
    if not path.exists():
        return [f"missing feature file: `{path}`"], [], []
    data = pd.read_csv(path)
    issues: list[str] = []
    feature_cols = [col for col in finlite_feature_columns() if col in data.columns]
    if not feature_cols:
        issues.append("no FinLite feature columns found")
    required = ["symbol", "date", "split", *feature_cols]
    for horizon in horizons:
        required.extend(
            [
                f"target_return_{horizon}",
                f"target_direction_{horizon}",
                f"target_realized_vol_{horizon}",
            ]
        )
    missing = sorted(set(required) - set(data.columns))
    if missing:
        issues.append(f"feature file missing columns: {missing[:20]}")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    split_rows = (
        data.groupby("split", as_index=False)
        .agg(rows=("date", "count"), symbols=("symbol", "nunique"), start=("date", "min"), end=("date", "max"))
        .to_dict("records")
    )
    for row in split_rows:
        row["start"] = row["start"].date() if pd.notna(row["start"]) else ""
        row["end"] = row["end"].date() if pd.notna(row["end"]) else ""
    sample_rows: list[dict] = []
    clean = data.dropna(subset=required).copy() if not missing else data.copy()
    for horizon in horizons:
        for context_length in context_lengths:
            for split in ["train", "val", "test"]:
                try:
                    dataset = FinLiteSequenceDataset(
                        clean,
                        feature_cols,
                        f"target_return_{horizon}",
                        f"target_direction_{horizon}",
                        f"target_realized_vol_{horizon}",
                        split=split,
                        context_length=context_length,
                    )
                    sample_count = len(dataset)
                except Exception as exc:
                    sample_count = 0
                    issues.append(f"h{horizon} ctx{context_length} split={split}: {exc}")
                sample_rows.append(
                    {
                        "horizon": horizon,
                        "context_length": context_length,
                        "split": split,
                        "sequence_samples": sample_count,
                    }
                )
    return issues, split_rows, sample_rows


def inspect_torch(d_model: int, num_blocks: int) -> tuple[list[str], list[dict]]:
    issues: list[str] = []
    rows: list[dict] = []
    try:
        import torch
    except Exception as exc:
        return [f"torch import failed: {exc}"], []

    cuda_available = bool(torch.cuda.is_available())
    device = torch.device("cuda" if cuda_available else "cpu")
    cuda_name = torch.cuda.get_device_name(0) if cuda_available else ""
    rows.append(
        {
            "torch_version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_version": getattr(torch.version, "cuda", ""),
            "device_count": torch.cuda.device_count() if cuda_available else 0,
            "device": str(device),
            "cuda_name": cuda_name,
        }
    )
    try:
        model = FinLiteTSMixer(input_dim=len(finlite_feature_columns()), context_length=20, d_model=d_model, num_blocks=num_blocks)
        model = model.to(device)
        dummy = torch.zeros(4, 20, len(finlite_feature_columns()), dtype=torch.float32, device=device)
        output = model(dummy)
        if not {"return", "direction_logit", "volatility"} <= set(output):
            issues.append("model forward output keys are incomplete")
    except Exception as exc:
        issues.append(f"dummy model forward failed: {exc}")
    return issues, rows


def main() -> None:
    args = parse_args()
    raw_path = Path(args.raw_data)
    feature_path = Path(args.features)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    issues: list[str] = []
    raw_issues, raw_rows = inspect_raw(raw_path)
    feature_issues, split_rows, sample_rows = inspect_features(feature_path, args.horizons, args.context_lengths)
    torch_issues, torch_rows = inspect_torch(args.d_model, args.num_blocks)
    issues.extend(raw_issues)
    issues.extend(feature_issues)
    issues.extend(torch_issues)

    nvidia_smi = find_nvidia_smi()
    nvidia_status = "not found"
    nvidia_output = ""
    if nvidia_smi:
        code, nvidia_output = run_command([nvidia_smi])
        nvidia_status = f"{nvidia_smi} exit={code}"
        if code != 0:
            issues.append(f"nvidia-smi failed: {nvidia_status}")
    else:
        issues.append("nvidia-smi not found")

    report = [
        "# P15 GPU Training Readiness",
        "",
        "## Torch / CUDA",
        "",
        table(torch_rows),
        "",
        "## NVIDIA SMI",
        "",
        f"status: `{nvidia_status}`",
        "",
        "```text",
        nvidia_output[:4000],
        "```",
        "",
        "## Raw Data",
        "",
        table(raw_rows),
        "",
        "## Feature Splits",
        "",
        table(split_rows),
        "",
        "## Sequence Samples",
        "",
        table(sample_rows),
        "",
        "## Issues",
        "",
        "\n".join(f"- {issue}" for issue in issues) if issues else "No blocking issue detected.",
        "",
    ]
    output_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Saved readiness report: {output_path}")
    if issues:
        print("Issues:")
        for issue in issues:
            print(f"- {issue}")
    else:
        print("No blocking issue detected.")


if __name__ == "__main__":
    main()

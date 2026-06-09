from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tsfm_finance.models.finlite import FinancialPatchTSTMoE


def mean_date_rankic(frame: pd.DataFrame) -> float:
    values: list[float] = []
    for _, group in frame.groupby("date", sort=True):
        if group["score"].nunique() < 2 or group["future_return"].nunique() < 2:
            continue
        values.append(float(group["score"].rank().corr(group["future_return"].rank(), method="pearson")))
    return float(np.mean(values))


def make_panel(asset_count: int, date_count: int, context: int, feature_count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    total = asset_count * date_count
    industry = rng.integers(0, 6, size=total)
    date_idx = np.repeat(np.arange(date_count), asset_count)
    asset_idx = np.tile(np.arange(asset_count), date_count)

    base = rng.normal(size=(total, context, feature_count)).astype("float32")
    trend_signal = base[:, -8:, 0].mean(axis=1) - base[:, -24:-8, 0].mean(axis=1)
    volatility_signal = base[:, :, 1].std(axis=1)
    industry_effect = np.take(np.array([0.030, -0.010, 0.020, -0.025, 0.012, -0.005], dtype="float32"), industry)
    date_effect = 0.015 * np.sin(date_idx / 9.0)
    noise = rng.normal(0.0, 0.035, size=total)
    future_return = 0.045 * trend_signal - 0.020 * volatility_signal + industry_effect + date_effect + noise

    # Put a weak, learnable signal into the final bar to make the smoke output interpretable.
    base[:, -1, 2] = trend_signal + industry_effect
    condition_ids = torch.tensor(industry.reshape(-1, 1), dtype=torch.long)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=date_count).repeat(asset_count),
            "asset": asset_idx,
            "industry_l1": industry,
            "future_return": future_return,
        }
    )
    return torch.tensor(base), condition_ids, frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a lightweight TSFM-Finance submission smoke test.")
    parser.add_argument("--asset-count", type=int, default=60)
    parser.add_argument("--date-count", type=int, default=24)
    parser.add_argument("--context", type=int, default=60)
    parser.add_argument("--feature-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("results/metrics/submission_smoke_rankic.csv"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    x, condition_ids, frame = make_panel(
        asset_count=args.asset_count,
        date_count=args.date_count,
        context=args.context,
        feature_count=args.feature_count,
        seed=args.seed,
    )
    model = FinancialPatchTSTMoE(
        input_dim=args.feature_count,
        context_length=args.context,
        horizon_count=3,
        patch_length=12,
        patch_stride=6,
        d_model=16,
        num_layers=1,
        num_heads=4,
        head_hidden=32,
        expert_count=6,
        gate_temperature=0.7,
        condition_cardinalities=[6],
        condition_embedding_dim=4,
        condition_adapter_hidden=16,
        condition_adapter_scale=0.10,
        dropout=0.0,
    )
    model.eval()
    with torch.no_grad():
        out = model(x, condition_ids=condition_ids)
        score = out["return_path"][:, 1].detach().cpu().numpy()
        gate = out["gate_weights"].detach().cpu().numpy()

    frame = frame.assign(score=score)
    rankic = mean_date_rankic(frame)
    entropy = -np.sum(gate * np.log(np.clip(gate, 1e-9, 1.0)), axis=1).mean()
    max_entropy = np.log(gate.shape[1])
    dominant = gate.argmax(axis=1)
    expert_counts = pd.Series(dominant).value_counts().sort_index()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(
        [
            {
                "asset_count": args.asset_count,
                "date_count": args.date_count,
                "sample_count": len(frame),
                "mean_rankic": rankic,
                "mean_gate_entropy": float(entropy),
                "normalized_gate_entropy": float(entropy / max_entropy),
                "expert_count": gate.shape[1],
            }
        ]
    )
    summary.to_csv(args.output, index=False)
    print(summary.to_string(index=False))
    print("dominant_expert_counts=" + expert_counts.to_dict().__repr__())
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

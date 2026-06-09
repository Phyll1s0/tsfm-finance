from __future__ import annotations

import argparse
import copy
import contextlib
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

SRC_ROOT = PROJECT_ROOT / "src"
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
for path in [SRC_ROOT, SCRIPT_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from train_finlite_tsmixer import cuda_name, mae, make_loader, pairwise_rank_loss, resolve_device, rmse  # noqa: E402
from train_p16_theme_conditioned_tsmixer import (  # noqa: E402
    attach_theme_buckets,
    load_manifest,
    normalize_features,
    set_seed,
)
from tsfm_finance.data.features import finlite_feature_columns  # noqa: E402
from tsfm_finance.models.finlite import TSMixerBlock  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "P19 TimesFM-style path TSMixer: predict a future return path in one forward pass "
            "and evaluate h5/h20/h30 RankIC against the P18b benchmark selector."
        )
    )
    parser.add_argument(
        "--features",
        default=str(
            PROJECT_ROOT
            / "data"
            / "processed"
            / "p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv"
        ),
    )
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--path-horizons", type=int, nargs="+", default=[1, 5, 10, 20, 30])
    parser.add_argument("--eval-horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="cross_sectional_demean",
    )
    parser.add_argument("--context-length", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--head-hidden", type=int, default=96)
    parser.add_argument("--direction-weight", type=float, default=0.01)
    parser.add_argument("--rank-weight", type=float, default=0.03)
    parser.add_argument("--rank-margin", type=float, default=0.0)
    parser.add_argument("--rank-temperature", type=float, default=1.0)
    parser.add_argument("--path-smoothness-weight", type=float, default=0.005)
    parser.add_argument("--residual-shrinkage", type=float, default=0.30)
    parser.add_argument("--residual-penalty", type=float, default=0.01)
    parser.add_argument(
        "--path-loss-weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional per --path-horizons weights. Defaults emphasize h20/h30 without dropping short horizons.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=16)
    parser.add_argument("--clip-features", type=float, default=8.0)
    parser.add_argument("--batch-mode", choices=["random", "date"], default="date")
    parser.add_argument("--date-batch-count", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-name", default="p19_timesfm_path_tsmixer")
    parser.add_argument(
        "--selection-metric",
        choices=["val_macro_rank_ic", "val_h30_rank_ic", "val_mae"],
        default="val_macro_rank_ic",
    )
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--max-train-date-groups", type=int, default=0)
    parser.add_argument("--max-val-date-groups", type=int, default=0)
    parser.add_argument("--max-test-date-groups", type=int, default=0)
    return parser.parse_args()


def add_path_targets(data: pd.DataFrame, path_horizons: list[int], transform: str) -> pd.DataFrame:
    out = data.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)
    if "log_close" not in out.columns:
        missing = [h for h in path_horizons if f"target_return_{h}" not in out.columns]
        if missing:
            raise ValueError(f"Missing log_close and target_return columns for horizons: {missing}")

    for horizon in path_horizons:
        raw_col = f"raw_path_return_{horizon}"
        existing_target = f"target_return_{horizon}"
        if existing_target in out.columns:
            out[raw_col] = out[existing_target]
        else:
            out[raw_col] = out.groupby("symbol", sort=False)["log_close"].shift(-horizon) - out["log_close"]

    for horizon in path_horizons:
        raw_col = f"raw_path_return_{horizon}"
        train_col = f"train_path_return_{horizon}"
        if transform == "raw":
            out[train_col] = out[raw_col]
        else:
            grouped = out.groupby("date")[raw_col]
            center = grouped.transform("mean")
            if transform == "cross_sectional_demean":
                out[train_col] = out[raw_col] - center
            else:
                scale = grouped.transform(lambda values: values.std(ddof=0)).replace(0, np.nan)
                out[train_col] = ((out[raw_col] - center) / scale).fillna(0.0)
        out[f"train_path_direction_{horizon}"] = (out[train_col] > 0).astype(float)
    return out


def default_path_weights(path_horizons: list[int]) -> np.ndarray:
    weights = []
    for horizon in path_horizons:
        if horizon >= 30:
            weights.append(1.50)
        elif horizon >= 20:
            weights.append(1.25)
        elif horizon >= 10:
            weights.append(0.90)
        elif horizon >= 5:
            weights.append(1.00)
        else:
            weights.append(0.50)
    arr = np.asarray(weights, dtype=np.float32)
    return arr / float(arr.mean())


@dataclass(frozen=True)
class PathMetadata:
    symbol: str
    origin_date: str
    split: str
    group_id: int
    theme_bucket: str


class PathSequenceDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        feature_cols: list[str],
        path_horizons: list[int],
        theme_to_id: dict[str, int],
        split: str,
        context_length: int,
        max_date_groups: int = 0,
    ) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        self.feature_cols = feature_cols
        self.path_horizons = [int(item) for item in path_horizons]
        self.theme_to_id = theme_to_id
        self.context_length = context_length

        data = frame.copy()
        data["date"] = pd.to_datetime(data["date"])
        data = data.sort_values(["symbol", "date"]).reset_index(drop=True)
        self._data = data
        self._features = data[feature_cols].to_numpy(dtype=np.float32)
        self._samples: list[tuple[np.ndarray, int, PathMetadata]] = []
        group_to_id: dict[str, int] = {}

        required = {"symbol", "date", "split", "theme_bucket", *feature_cols}
        for horizon in self.path_horizons:
            required.update(
                {
                    f"raw_path_return_{horizon}",
                    f"train_path_return_{horizon}",
                    f"train_path_direction_{horizon}",
                }
            )
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"path sequence frame is missing columns: {sorted(missing)}")

        allowed_dates: set[str] | None = None
        if max_date_groups > 0:
            split_dates = (
                data.loc[data["split"] == split, "date"]
                .drop_duplicates()
                .sort_values()
                .dt.date.astype(str)
                .head(max_date_groups)
                .tolist()
            )
            allowed_dates = set(split_dates)

        for _, symbol_frame in data.groupby("symbol", sort=False):
            indices = symbol_frame.index.to_numpy()
            for position in range(context_length - 1, len(indices)):
                target_idx = int(indices[position])
                if data.at[target_idx, "split"] != split:
                    continue
                context_indices = indices[position - context_length + 1 : position + 1].astype(int)
                if not np.isfinite(self._features[context_indices]).all():
                    continue
                origin_date = str(pd.Timestamp(data.at[target_idx, "date"]).date())
                if allowed_dates is not None and origin_date not in allowed_dates:
                    continue
                target_values: list[float] = []
                for horizon in self.path_horizons:
                    target_values.extend(
                        [
                            float(data.at[target_idx, f"raw_path_return_{horizon}"]),
                            float(data.at[target_idx, f"train_path_return_{horizon}"]),
                            float(data.at[target_idx, f"train_path_direction_{horizon}"]),
                        ]
                    )
                if not np.isfinite(np.asarray(target_values, dtype=float)).all():
                    continue
                group_key = origin_date
                if group_key not in group_to_id:
                    group_to_id[group_key] = len(group_to_id)
                metadata = PathMetadata(
                    symbol=str(data.at[target_idx, "symbol"]),
                    origin_date=origin_date,
                    split=str(data.at[target_idx, "split"]),
                    group_id=group_to_id[group_key],
                    theme_bucket=str(data.at[target_idx, "theme_bucket"]),
                )
                self._samples.append((context_indices, target_idx, metadata))

        if not self._samples:
            raise ValueError(f"no valid path samples for split={split!r}")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        context_indices, target_idx, metadata = self._samples[idx]
        theme_id = self.theme_to_id[metadata.theme_bucket]
        train_path = [
            float(self._data.at[target_idx, f"train_path_return_{horizon}"]) for horizon in self.path_horizons
        ]
        raw_path = [float(self._data.at[target_idx, f"raw_path_return_{horizon}"]) for horizon in self.path_horizons]
        direction_path = [
            float(self._data.at[target_idx, f"train_path_direction_{horizon}"]) for horizon in self.path_horizons
        ]
        return {
            "x": torch.from_numpy(self._features[context_indices]),
            "theme_id": torch.tensor(theme_id, dtype=torch.long),
            "target_path": torch.tensor(train_path, dtype=torch.float32),
            "raw_target_path": torch.tensor(raw_path, dtype=torch.float32),
            "target_direction_path": torch.tensor(direction_path, dtype=torch.float32),
            "group_id": torch.tensor(metadata.group_id, dtype=torch.long),
        }

    def metadata(self) -> list[PathMetadata]:
        return [metadata for _, _, metadata in self._samples]

    def target_paths(self, raw: bool = False) -> np.ndarray:
        prefix = "raw_path_return" if raw else "train_path_return"
        rows = []
        for _, target_idx, _ in self._samples:
            rows.append([float(self._data.at[target_idx, f"{prefix}_{horizon}"]) for horizon in self.path_horizons])
        return np.asarray(rows, dtype=np.float32)

    def grouped_sample_indices(self) -> list[list[int]]:
        groups: dict[int, list[int]] = {}
        for sample_idx, (_, _, metadata) in enumerate(self._samples):
            groups.setdefault(metadata.group_id, []).append(sample_idx)
        return [groups[group_id] for group_id in sorted(groups)]


class TimesFMPathTSMixer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        context_length: int,
        num_themes: int,
        path_size: int,
        d_model: int,
        num_blocks: int,
        dropout: float,
        head_hidden: int,
        residual_shrinkage: float,
    ) -> None:
        super().__init__()
        self.residual_shrinkage = float(residual_shrinkage)
        self.input_projection = nn.Linear(input_dim, d_model)
        self.theme_embedding = nn.Embedding(num_themes, d_model)
        self.blocks = nn.ModuleList(
            [
                TSMixerBlock(
                    context_length=context_length,
                    d_model=d_model,
                    time_hidden=context_length * 2,
                    feature_hidden=d_model * 2,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )
        self.output_norm = nn.LayerNorm(d_model)
        pooled_dim = d_model * 2
        self.shared_head = nn.Sequential(
            nn.Linear(pooled_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.base_path_head = nn.Linear(head_hidden, path_size)
        self.direction_path_head = nn.Linear(head_hidden, path_size)
        residual_dim = head_hidden + d_model
        self.residual_path_head = nn.Sequential(
            nn.LayerNorm(residual_dim),
            nn.Linear(residual_dim, max(16, head_hidden // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, head_hidden // 2), path_size),
        )
        self.gate_path_head = nn.Sequential(nn.LayerNorm(residual_dim), nn.Linear(residual_dim, path_size))

    def forward(self, x: torch.Tensor, theme_id: torch.Tensor) -> dict[str, torch.Tensor]:
        theme_condition = self.theme_embedding(theme_id)
        x = self.input_projection(x) + theme_condition.unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x)
        pooled = torch.cat([x[:, -1, :], x.mean(dim=1)], dim=-1)
        hidden = self.shared_head(pooled)
        condition = torch.cat([hidden, theme_condition], dim=-1)
        base_path = self.base_path_head(hidden)
        residual_raw = self.residual_path_head(condition)
        residual_gate = torch.sigmoid(self.gate_path_head(condition))
        residual_path = self.residual_shrinkage * residual_gate * residual_raw
        return {
            "return_path": base_path + residual_path,
            "base_path": base_path,
            "residual_path": residual_path,
            "residual_gate": residual_gate,
            "direction_logit_path": self.direction_path_head(hidden),
        }


def make_date_loader(
    dataset: PathSequenceDataset,
    date_batch_count: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    if date_batch_count <= 0:
        raise ValueError("date_batch_count must be positive")
    groups = dataset.grouped_sample_indices()
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(groups)
    batches: list[list[int]] = []
    for start in range(0, len(groups), date_batch_count):
        batch = [sample_idx for group in groups[start : start + date_batch_count] for sample_idx in group]
        batches.append(batch)
    return DataLoader(dataset, batch_sampler=batches, num_workers=num_workers, pin_memory=pin_memory)


def weighted_huber_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weights = weights.to(device=pred.device, dtype=pred.dtype).view(1, -1)
    weights = weights / torch.clamp(weights.mean(), min=1e-6)
    return (torch.nn.functional.huber_loss(pred, target, reduction="none") * weights).mean()


def path_smoothness_loss(path: torch.Tensor) -> torch.Tensor:
    if path.shape[1] < 3:
        return path.new_tensor(0.0)
    second_diff = path[:, 2:] - 2.0 * path[:, 1:-1] + path[:, :-2]
    return second_diff.pow(2).mean()


def metric_is_better(name: str, current: float, best: float) -> bool:
    if pd.isna(current):
        return False
    if name == "val_mae":
        return current < best
    return current > best


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    path_weights: torch.Tensor,
    eval_indices: list[int],
    direction_weight: float,
    rank_weight: float,
    rank_margin: float,
    rank_temperature: float,
    path_smoothness_weight: float,
    residual_penalty: float,
    grad_clip: float,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None,
) -> float:
    model.train()
    direction_loss = nn.BCEWithLogitsLoss()
    losses: list[float] = []
    for batch in loader:
        x = batch["x"].to(device)
        theme_id = batch["theme_id"].to(device)
        y_path = batch["target_path"].to(device)
        y_direction_path = batch["target_direction_path"].to(device)
        group_id = batch["group_id"].to(device)

        optimizer.zero_grad(set_to_none=True)
        autocast_context = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if amp_enabled
            else contextlib.nullcontext()
        )
        with autocast_context:
            output = model(x, theme_id)
            loss = weighted_huber_loss(output["return_path"], y_path, path_weights)
            if direction_weight:
                loss = loss + direction_weight * direction_loss(output["direction_logit_path"], y_direction_path)
            if rank_weight:
                rank_losses = [
                    pairwise_rank_loss(
                        output["return_path"][:, idx],
                        y_path[:, idx],
                        group_id,
                        margin=rank_margin,
                        temperature=rank_temperature,
                    )
                    for idx in eval_indices
                ]
                loss = loss + rank_weight * torch.stack(rank_losses).mean()
            if path_smoothness_weight:
                loss = loss + path_smoothness_weight * path_smoothness_loss(output["return_path"])
            if residual_penalty:
                loss = loss + residual_penalty * output["residual_path"].pow(2).mean()
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    keys = [
        "pred_path",
        "pred_base_path",
        "pred_residual_path",
        "pred_residual_gate",
        "pred_direction_prob_path",
        "true_path",
        "raw_true_path",
        "true_direction_path",
    ]
    out: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    for batch in loader:
        x = batch["x"].to(device)
        theme_id = batch["theme_id"].to(device)
        output = model(x, theme_id)
        out["pred_path"].append(output["return_path"].detach().cpu().numpy())
        out["pred_base_path"].append(output["base_path"].detach().cpu().numpy())
        out["pred_residual_path"].append(output["residual_path"].detach().cpu().numpy())
        out["pred_residual_gate"].append(output["residual_gate"].detach().cpu().numpy())
        out["pred_direction_prob_path"].append(torch.sigmoid(output["direction_logit_path"]).detach().cpu().numpy())
        out["true_path"].append(batch["target_path"].numpy())
        out["raw_true_path"].append(batch["raw_target_path"].numpy())
        out["true_direction_path"].append(batch["target_direction_path"].numpy())
    return {key: np.concatenate(values, axis=0) for key, values in out.items()}


def rank_ic_for_frame(frame: pd.DataFrame) -> float:
    if len(frame) < 2:
        return float("nan")
    if frame["true_return"].nunique(dropna=True) < 2 or frame["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    return float(frame["true_return"].rank().corr(frame["pred_return"].rank(), method="pearson"))


def rank_ic_by_horizon(
    dataset: PathSequenceDataset,
    true_path: np.ndarray,
    pred_path: np.ndarray,
    path_horizons: list[int],
    eval_horizons: list[int],
) -> dict[int, float]:
    rows: list[dict] = []
    horizon_to_idx = {horizon: idx for idx, horizon in enumerate(path_horizons)}
    for sample_idx, metadata in enumerate(dataset.metadata()):
        for horizon in eval_horizons:
            idx = horizon_to_idx[horizon]
            rows.append(
                {
                    "origin_date": metadata.origin_date,
                    "horizon": horizon,
                    "true_return": float(true_path[sample_idx, idx]),
                    "pred_return": float(pred_path[sample_idx, idx]),
                }
            )
    frame = pd.DataFrame(rows)
    scores: dict[int, list[float]] = {horizon: [] for horizon in eval_horizons}
    for (horizon, _), group in frame.groupby(["horizon", "origin_date"], sort=False):
        score = rank_ic_for_frame(group)
        if pd.notna(score):
            scores[int(horizon)].append(float(score))
    return {
        horizon: float(np.mean(values)) if values else float("nan")
        for horizon, values in scores.items()
    }


def summarize_path_by_horizon(
    split: str,
    model_name: str,
    true_path: np.ndarray,
    pred_path: np.ndarray,
    path_horizons: list[int],
    eval_horizons: list[int],
    rank_ic_scores: dict[int, float],
) -> list[dict]:
    rows: list[dict] = []
    horizon_to_idx = {horizon: idx for idx, horizon in enumerate(path_horizons)}
    for horizon in eval_horizons:
        idx = horizon_to_idx[horizon]
        true_h = true_path[:, idx]
        pred_h = pred_path[:, idx]
        nonzero = pred_h != 0
        directional_accuracy = (
            float((np.sign(true_h[nonzero]) == np.sign(pred_h[nonzero])).mean()) if nonzero.any() else float("nan")
        )
        rows.append(
            {
                "split": split,
                "model": f"{model_name}_h{horizon}",
                "horizon": horizon,
                "mae": mae(true_h, pred_h),
                "rmse": rmse(true_h, pred_h),
                "directional_accuracy": directional_accuracy,
                "mean_rank_ic": rank_ic_scores.get(horizon, float("nan")),
                "sample_count": int(len(true_h)),
                "avg_true_return": float(np.mean(true_h)),
                "avg_pred_return": float(np.mean(pred_h)),
            }
        )
    return rows


def direction_rows(
    dataset: PathSequenceDataset,
    model_name: str,
    true_path: np.ndarray,
    pred_path: np.ndarray,
    path_horizons: list[int],
    eval_horizons: list[int],
    extra_paths: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    extra_paths = extra_paths or {}
    horizon_to_idx = {horizon: idx for idx, horizon in enumerate(path_horizons)}
    for sample_idx, metadata in enumerate(dataset.metadata()):
        for horizon in eval_horizons:
            idx = horizon_to_idx[horizon]
            true_value = float(true_path[sample_idx, idx])
            pred_value = float(pred_path[sample_idx, idx])
            row = {
                "split": metadata.split,
                "symbol": metadata.symbol,
                "origin_date": metadata.origin_date,
                "horizon": horizon,
                "theme_bucket": metadata.theme_bucket,
                "model": f"{model_name}_h{horizon}",
                "true_return": true_value,
                "pred_return": pred_value,
                "direction_correct": np.sign(true_value) == np.sign(pred_value) if pred_value != 0 else np.nan,
            }
            for key, values in extra_paths.items():
                row[key] = float(values[sample_idx, idx])
            rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    path_horizons = [int(item) for item in args.path_horizons]
    eval_horizons = [int(item) for item in args.eval_horizons]
    missing_eval = sorted(set(eval_horizons) - set(path_horizons))
    if missing_eval:
        raise ValueError(f"eval horizons must be included in path horizons: {missing_eval}")
    eval_indices = [path_horizons.index(horizon) for horizon in eval_horizons]
    if args.path_loss_weights is None:
        path_weights_np = default_path_weights(path_horizons)
    else:
        if len(args.path_loss_weights) != len(path_horizons):
            raise ValueError("--path-loss-weights length must match --path-horizons")
        path_weights_np = np.asarray(args.path_loss_weights, dtype=np.float32)
        path_weights_np = path_weights_np / float(path_weights_np.mean())
    path_weights = torch.tensor(path_weights_np, dtype=torch.float32)

    data = pd.read_csv(args.features)
    manifest = load_manifest(Path(args.manifest))
    data = attach_theme_buckets(data, manifest)
    data = add_path_targets(data, path_horizons, args.target_transform)
    feature_cols = [col for col in finlite_feature_columns() if col in data.columns]
    if not feature_cols:
        raise SystemExit("No FinLite feature columns available.")
    required = ["symbol", "date", "split", "theme_bucket", *feature_cols]
    for horizon in path_horizons:
        required.extend(
            [
                f"raw_path_return_{horizon}",
                f"train_path_return_{horizon}",
                f"train_path_direction_{horizon}",
            ]
        )
    data = data.dropna(subset=required).reset_index(drop=True)
    data = normalize_features(data, feature_cols, args.clip_features)

    themes = sorted(data["theme_bucket"].astype(str).unique().tolist())
    theme_to_id = {theme: idx for idx, theme in enumerate(themes)}

    train_dataset = PathSequenceDataset(
        data,
        feature_cols,
        path_horizons,
        theme_to_id,
        "train",
        args.context_length,
        max_date_groups=args.max_train_date_groups,
    )
    val_dataset = PathSequenceDataset(
        data,
        feature_cols,
        path_horizons,
        theme_to_id,
        "val",
        args.context_length,
        max_date_groups=args.max_val_date_groups,
    )
    test_dataset = PathSequenceDataset(
        data,
        feature_cols,
        path_horizons,
        theme_to_id,
        "test",
        args.context_length,
        max_date_groups=args.max_test_date_groups,
    )

    if args.batch_mode == "date":
        train_loader = make_date_loader(
            train_dataset,
            args.date_batch_count,
            shuffle=True,
            seed=args.seed,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    else:
        train_loader = make_loader(
            train_dataset,
            args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    val_loader = make_loader(
        val_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = make_loader(
        test_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = TimesFMPathTSMixer(
        input_dim=len(feature_cols),
        context_length=args.context_length,
        num_themes=len(themes),
        path_size=len(path_horizons),
        d_model=args.d_model,
        num_blocks=args.num_blocks,
        dropout=args.dropout,
        head_hidden=args.head_hidden,
        residual_shrinkage=args.residual_shrinkage,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"device={device} cuda_available={torch.cuda.is_available()} cuda_name={cuda_name(device)!r} "
        f"amp={amp_enabled} train_samples={len(train_dataset)} val_samples={len(val_dataset)} "
        f"test_samples={len(test_dataset)} input_dim={len(feature_cols)} themes={len(themes)} "
        f"path_horizons={path_horizons} eval_horizons={eval_horizons} "
        f"path_weights={path_weights_np.round(4).tolist()} parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_mae = float("inf")
    best_val_macro_rank_ic = float("-inf")
    best_val_h30_rank_ic = float("-inf")
    best_selection_score = float("inf") if args.selection_metric == "val_mae" else float("-inf")
    best_epoch = 0
    patience_left = args.patience
    log_rows: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            path_weights,
            eval_indices,
            args.direction_weight,
            args.rank_weight,
            args.rank_margin,
            args.rank_temperature,
            args.path_smoothness_weight,
            args.residual_penalty,
            args.grad_clip,
            amp_enabled,
            scaler,
        )
        val_pred = predict(model, val_loader, device)
        val_eval_true = val_pred["raw_true_path"]
        val_mae = float(
            np.mean(
                [
                    mae(val_eval_true[:, idx], val_pred["pred_path"][:, idx])
                    for idx in eval_indices
                ]
            )
        )
        val_rank_ic_scores = rank_ic_by_horizon(
            val_dataset,
            val_eval_true,
            val_pred["pred_path"],
            path_horizons,
            eval_horizons,
        )
        val_macro_rank_ic = float(np.nanmean(list(val_rank_ic_scores.values())))
        val_h30_rank_ic = float(val_rank_ic_scores.get(30, float("nan")))
        log_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae": val_mae,
            "val_macro_rank_ic": val_macro_rank_ic,
            "val_h30_rank_ic": val_h30_rank_ic,
            "mean_abs_residual": float(np.mean(np.abs(val_pred["pred_residual_path"]))),
            "mean_residual_gate": float(np.mean(val_pred["pred_residual_gate"])),
        }
        for horizon, score in val_rank_ic_scores.items():
            log_row[f"val_h{horizon}_rank_ic"] = score
        log_rows.append(log_row)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} val_mae={val_mae:.6f} "
            f"val_macro_rank_ic={val_macro_rank_ic:.6f} val_h30_rank_ic={val_h30_rank_ic:.6f} "
            f"residual_abs={np.mean(np.abs(val_pred['pred_residual_path'])):.6f} "
            f"gate={np.mean(val_pred['pred_residual_gate']):.6f}"
        )
        current_selection_score = {
            "val_mae": val_mae,
            "val_macro_rank_ic": val_macro_rank_ic,
            "val_h30_rank_ic": val_h30_rank_ic,
        }[args.selection_metric]
        if metric_is_better(args.selection_metric, current_selection_score, best_selection_score):
            best_selection_score = current_selection_score
            best_val_mae = val_mae
            best_val_macro_rank_ic = val_macro_rank_ic
            best_val_h30_rank_ic = val_h30_rank_ic
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    test_pred = predict(model, test_loader, device)
    test_true = test_pred["raw_true_path"]
    zero_pred = np.zeros_like(test_pred["pred_path"])
    train_val_raw_paths = np.concatenate([train_dataset.target_paths(raw=True), val_dataset.target_paths(raw=True)], axis=0)
    mean_pred = np.repeat(train_val_raw_paths.mean(axis=0, keepdims=True), repeats=len(test_dataset), axis=0)

    model_name = args.model_name
    model_rank_ic = rank_ic_by_horizon(test_dataset, test_true, test_pred["pred_path"], path_horizons, eval_horizons)
    zero_rank_ic = rank_ic_by_horizon(test_dataset, test_true, zero_pred, path_horizons, eval_horizons)
    mean_rank_ic = rank_ic_by_horizon(test_dataset, test_true, mean_pred, path_horizons, eval_horizons)
    summary_rows = []
    for row in summarize_path_by_horizon("test", model_name, test_true, test_pred["pred_path"], path_horizons, eval_horizons, model_rank_ic):
        row.update(
            {
                "best_epoch": best_epoch,
                "best_val_mae": best_val_mae,
                "best_val_macro_rank_ic": best_val_macro_rank_ic,
                "best_val_h30_rank_ic": best_val_h30_rank_ic,
                "selection_metric": args.selection_metric,
                "context_length": args.context_length,
                "target_transform": args.target_transform,
                "device": str(device),
                "cuda_name": cuda_name(device),
                "amp": amp_enabled,
                "d_model": args.d_model,
                "num_blocks": args.num_blocks,
                "rank_weight": args.rank_weight,
                "path_smoothness_weight": args.path_smoothness_weight,
                "residual_shrinkage": args.residual_shrinkage,
                "residual_penalty": args.residual_penalty,
                "batch_mode": args.batch_mode,
                "path_horizons": " ".join(str(item) for item in path_horizons),
                "path_loss_weights": " ".join(f"{item:.4f}" for item in path_weights_np),
            }
        )
        summary_rows.append(row)
    for baseline_name, baseline_pred, baseline_rank_ic in [
        ("zero_return", zero_pred, zero_rank_ic),
        ("train_val_mean_return", mean_pred, mean_rank_ic),
    ]:
        for row in summarize_path_by_horizon(
            "test", baseline_name, test_true, baseline_pred, path_horizons, eval_horizons, baseline_rank_ic
        ):
            row.update(
                {
                    "best_epoch": np.nan,
                    "best_val_mae": np.nan,
                    "best_val_macro_rank_ic": np.nan,
                    "best_val_h30_rank_ic": np.nan,
                    "selection_metric": args.selection_metric,
                    "context_length": args.context_length,
                    "target_transform": args.target_transform,
                    "device": str(device),
                    "cuda_name": cuda_name(device),
                    "amp": amp_enabled,
                    "d_model": args.d_model,
                    "num_blocks": args.num_blocks,
                    "rank_weight": args.rank_weight,
                    "path_smoothness_weight": args.path_smoothness_weight,
                    "residual_shrinkage": args.residual_shrinkage,
                    "residual_penalty": args.residual_penalty,
                    "batch_mode": args.batch_mode,
                    "path_horizons": " ".join(str(item) for item in path_horizons),
                    "path_loss_weights": " ".join(f"{item:.4f}" for item in path_weights_np),
                }
            )
            summary_rows.append(row)

    direction_data = direction_rows(
        test_dataset,
        model_name,
        test_true,
        test_pred["pred_path"],
        path_horizons,
        eval_horizons,
        extra_paths={
            "pred_base_return": test_pred["pred_base_path"],
            "pred_residual_return": test_pred["pred_residual_path"],
            "pred_residual_gate": test_pred["pred_residual_gate"],
            "pred_direction_prob": test_pred["pred_direction_prob_path"],
        },
    )
    direction_data.extend(direction_rows(test_dataset, "zero_return", test_true, zero_pred, path_horizons, eval_horizons))
    direction_data.extend(
        direction_rows(test_dataset, "train_val_mean_return", test_true, mean_pred, path_horizons, eval_horizons)
    )

    prefix = args.output_prefix or f"p19_timesfm_path_tsmixer_ctx{args.context_length}_seed{args.seed}"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    models_dir = PROJECT_ROOT / "results" / "models"
    forecasts_dir = PROJECT_ROOT / "results" / "forecasts"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    forecasts_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(summary_rows).sort_values(["horizon", "mae"])
    directions = pd.DataFrame(direction_data)
    train_log = pd.DataFrame(log_rows)
    forecasts = directions.rename(columns={"origin_date": "timestamp", "true_return": "actual", "pred_return": "forecast"})
    forecasts = forecasts[["split", "symbol", "timestamp", "horizon", "model", "actual", "forecast"]]

    summary_path = metrics_dir / f"{prefix}_summary.csv"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    forecasts_path = forecasts_dir / f"{prefix}_forecasts.csv"
    log_path = metrics_dir / f"{prefix}_train_log.csv"
    model_path = models_dir / f"{prefix}.pt"
    theme_path = metrics_dir / f"{prefix}_theme_map.csv"
    summary.to_csv(summary_path, index=False)
    directions.to_csv(directions_path, index=False)
    forecasts.to_csv(forecasts_path, index=False)
    train_log.to_csv(log_path, index=False)
    pd.DataFrame({"theme_bucket": themes, "theme_id": [theme_to_id[item] for item in themes]}).to_csv(theme_path, index=False)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "args": vars(args),
            "feature_columns": feature_cols,
            "theme_to_id": theme_to_id,
            "path_horizons": path_horizons,
            "eval_horizons": eval_horizons,
            "path_loss_weights": path_weights_np.tolist(),
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "best_val_macro_rank_ic": best_val_macro_rank_ic,
            "best_val_h30_rank_ic": best_val_h30_rank_ic,
            "parameter_count": parameter_count,
            "device": str(device),
            "cuda_name": cuda_name(device),
            "amp": amp_enabled,
        },
        model_path,
    )

    print(summary.to_string(index=False))
    print(f"Saved summary: {summary_path}")
    print(f"Saved directions: {directions_path}")
    print(f"Saved model: {model_path}")
    print(f"Saved theme map: {theme_path}")


if __name__ == "__main__":
    main()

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

from train_finlite_tsmixer import (  # noqa: E402
    cuda_name,
    is_better_metric,
    mae,
    make_loader,
    pairwise_rank_loss,
    resolve_device,
    rmse,
)
from tsfm_finance.data.features import finlite_feature_columns  # noqa: E402
from tsfm_finance.models.finlite import TSMixerBlock  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P16 theme-conditioned multi-horizon residual TSMixer."
    )
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv"),
    )
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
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
    parser.add_argument("--direction-weight", type=float, default=0.02)
    parser.add_argument("--volatility-weight", type=float, default=0.0)
    parser.add_argument("--rank-weight", type=float, default=0.02)
    parser.add_argument("--rank-margin", type=float, default=0.0)
    parser.add_argument("--rank-temperature", type=float, default=1.0)
    parser.add_argument(
        "--residual-shrinkage",
        type=float,
        default=0.35,
        help="Maximum scale applied to the theme-conditioned residual head.",
    )
    parser.add_argument(
        "--residual-penalty",
        type=float,
        default=0.01,
        help="L2 penalty on residual output; keeps adapters from overriding the global backbone.",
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
    parser.add_argument("--model-name", default="p16_theme_conditioned_tsmixer")
    parser.add_argument("--selection-metric", choices=["val_mae", "val_rank_ic"], default="val_rank_ic")
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "name", "region", "theme", "baskets"])
    manifest = pd.read_csv(path)
    keep = [col for col in ["symbol", "name", "region", "theme", "baskets"] if col in manifest.columns]
    return manifest[keep].drop_duplicates("symbol")


def coarse_theme_bucket(theme: str, baskets: str = "") -> str:
    theme = str(theme or "").lower()
    baskets = str(baskets or "").lower()
    if any(item in theme for item in ["medical", "healthcare"]):
        return "healthcare"
    if any(
        item in theme
        for item in [
            "star_ai",
            "cloud",
            "intelligent_manufacturing",
            "robotics",
            "semiconductor",
            "communication_equipment",
            "star50",
            "chinext",
            "technology_sector",
            "robotics_ai",
            "ai_technology",
            "display_panel",
            "electronics_distribution",
            "telecom_cloud",
        ]
    ) or "personal_ai_etf" in baskets:
        return "ai_tech"
    if any(item in theme for item in ["nasdaq", "hk_internet", "hk_tech", "game", "innovation_growth"]):
        return "global_growth"
    if any(item in theme for item in ["csi300", "csi_a500", "shanghai_composite", "szse50", "small_cap"]):
        return "broad_beta"
    if any(item in theme for item in ["gold", "treasury_bond"]):
        return "defensive_assets"
    if "securities" in theme or "banking" in theme or "insurance" in theme:
        return "financials"
    if any(item in theme for item in ["green_energy", "ev_battery", "new_energy"]):
        return "green_energy_ev"
    if any(item in theme for item in ["aerospace", "military"]):
        return "defense_aerospace"
    if any(item in theme for item in ["nonferrous", "rare_earth", "gold", "oil_gas", "chemical"]):
        return "cyclical_resources"
    if any(item in theme for item in ["real_estate", "airline", "consumer", "textile", "retail"]):
        return "domestic_cycle"
    return "other_theme"


def attach_theme_buckets(data: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    if manifest.empty:
        out["theme_bucket"] = out.get("theme_group", "unknown_theme")
        return out
    meta = manifest[["symbol", "theme", "baskets"]].drop_duplicates("symbol").copy()
    meta["theme_bucket"] = [
        coarse_theme_bucket(theme, baskets)
        for theme, baskets in zip(meta["theme"].fillna(""), meta["baskets"].fillna(""))
    ]
    out = out.merge(meta[["symbol", "theme_bucket"]], on="symbol", how="left")
    if "theme_group" in out.columns:
        out["theme_bucket"] = out["theme_bucket"].fillna(out["theme_group"])
    out["theme_bucket"] = out["theme_bucket"].fillna("unknown_theme")
    return out


def normalize_features(data: pd.DataFrame, feature_cols: list[str], clip: float) -> pd.DataFrame:
    train = data[data["split"] == "train"]
    mean = train[feature_cols].mean()
    std = train[feature_cols].std(ddof=0).replace(0, np.nan).fillna(1.0)
    out = data.copy()
    out[feature_cols] = ((out[feature_cols] - mean) / std).clip(lower=-clip, upper=clip)
    return out


def add_training_targets(data: pd.DataFrame, horizons: list[int], transform: str) -> pd.DataFrame:
    out = data.copy()
    for horizon in horizons:
        target_col = f"target_return_{horizon}"
        if target_col not in out.columns:
            raise ValueError(f"Missing target column: {target_col}")
        train_col = f"train_target_return_{horizon}"
        if transform == "raw":
            out[train_col] = out[target_col]
        else:
            grouped = out.groupby("date")[target_col]
            center = grouped.transform("mean")
            if transform == "cross_sectional_demean":
                out[train_col] = out[target_col] - center
            else:
                scale = grouped.transform(lambda values: values.std(ddof=0)).replace(0, np.nan)
                out[train_col] = ((out[target_col] - center) / scale).fillna(0.0)
        out[f"train_target_direction_{horizon}"] = (out[train_col] > 0).astype(float)
    return out


@dataclass(frozen=True)
class MultiHorizonMetadata:
    symbol: str
    origin_date: str
    split: str
    group_id: int
    horizon: int
    theme_bucket: str


class MultiHorizonThemeSequenceDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        feature_cols: list[str],
        horizons: list[int],
        horizon_to_id: dict[int, int],
        theme_to_id: dict[str, int],
        split: str,
        context_length: int,
    ) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        self.feature_cols = feature_cols
        self.horizons = horizons
        self.horizon_to_id = horizon_to_id
        self.theme_to_id = theme_to_id
        self.context_length = context_length

        data = frame.copy()
        data["date"] = pd.to_datetime(data["date"])
        data = data.sort_values(["symbol", "date"]).reset_index(drop=True)
        self._data = data
        self._features = data[feature_cols].to_numpy(dtype=np.float32)
        self._samples: list[tuple[np.ndarray, int, int, MultiHorizonMetadata]] = []
        group_to_id: dict[str, int] = {}

        required = {"symbol", "date", "split", "theme_bucket", *feature_cols}
        for horizon in horizons:
            required.update(
                {
                    f"train_target_return_{horizon}",
                    f"train_target_direction_{horizon}",
                    f"target_realized_vol_{horizon}",
                    f"target_return_{horizon}",
                }
            )
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"sequence frame is missing columns: {sorted(missing)}")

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
                theme_bucket = str(data.at[target_idx, "theme_bucket"])
                for horizon in horizons:
                    values = [
                        data.at[target_idx, f"train_target_return_{horizon}"],
                        data.at[target_idx, f"train_target_direction_{horizon}"],
                        data.at[target_idx, f"target_realized_vol_{horizon}"],
                        data.at[target_idx, f"target_return_{horizon}"],
                    ]
                    if not np.isfinite(np.array(values, dtype=float)).all():
                        continue
                    group_key = f"h{horizon}:{origin_date}"
                    if group_key not in group_to_id:
                        group_to_id[group_key] = len(group_to_id)
                    metadata = MultiHorizonMetadata(
                        symbol=str(data.at[target_idx, "symbol"]),
                        origin_date=origin_date,
                        split=str(data.at[target_idx, "split"]),
                        group_id=group_to_id[group_key],
                        horizon=int(horizon),
                        theme_bucket=theme_bucket,
                    )
                    self._samples.append((context_indices, target_idx, int(horizon), metadata))

        if not self._samples:
            raise ValueError(f"no valid multi-horizon samples for split={split!r}")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        context_indices, target_idx, horizon, metadata = self._samples[idx]
        theme_id = self.theme_to_id[metadata.theme_bucket]
        horizon_id = self.horizon_to_id[horizon]
        return {
            "x": torch.from_numpy(self._features[context_indices]),
            "theme_id": torch.tensor(theme_id, dtype=torch.long),
            "horizon_id": torch.tensor(horizon_id, dtype=torch.long),
            "target_return": torch.tensor(
                float(self._data.at[target_idx, f"train_target_return_{horizon}"]),
                dtype=torch.float32,
            ),
            "raw_target_return": torch.tensor(
                float(self._data.at[target_idx, f"target_return_{horizon}"]),
                dtype=torch.float32,
            ),
            "target_direction": torch.tensor(
                float(self._data.at[target_idx, f"train_target_direction_{horizon}"]),
                dtype=torch.float32,
            ),
            "target_volatility": torch.tensor(
                float(self._data.at[target_idx, f"target_realized_vol_{horizon}"]),
                dtype=torch.float32,
            ),
            "group_id": torch.tensor(metadata.group_id, dtype=torch.long),
            "horizon": torch.tensor(horizon, dtype=torch.long),
        }

    def metadata(self) -> list[MultiHorizonMetadata]:
        return [metadata for _, _, _, metadata in self._samples]

    def target_returns(self) -> np.ndarray:
        values = []
        for _, target_idx, horizon, _ in self._samples:
            values.append(float(self._data.at[target_idx, f"train_target_return_{horizon}"]))
        return np.array(values, dtype=np.float32)

    def grouped_sample_indices(self) -> list[list[int]]:
        groups: dict[int, list[int]] = {}
        for sample_idx, (_, _, _, metadata) in enumerate(self._samples):
            groups.setdefault(metadata.group_id, []).append(sample_idx)
        return [groups[group_id] for group_id in sorted(groups)]


class ThemeConditionedResidualTSMixer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        context_length: int,
        num_themes: int,
        num_horizons: int,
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
        self.horizon_embedding = nn.Embedding(num_horizons, d_model)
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
        self.base_return_head = nn.Linear(head_hidden, 1)
        self.direction_head = nn.Linear(head_hidden, 1)
        self.volatility_head = nn.Sequential(nn.Linear(head_hidden, 1), nn.Softplus())
        residual_dim = head_hidden + d_model * 2
        self.residual_head = nn.Sequential(
            nn.LayerNorm(residual_dim),
            nn.Linear(residual_dim, max(16, head_hidden // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, head_hidden // 2), 1),
        )
        self.gate_head = nn.Sequential(
            nn.LayerNorm(residual_dim),
            nn.Linear(residual_dim, 1),
        )

    def forward(self, x: torch.Tensor, theme_id: torch.Tensor, horizon_id: torch.Tensor) -> dict[str, torch.Tensor]:
        theme_condition = self.theme_embedding(theme_id)
        horizon_condition = self.horizon_embedding(horizon_id)
        x = self.input_projection(x)
        x = x + theme_condition.unsqueeze(1) + horizon_condition.unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x)
        pooled = torch.cat([x[:, -1, :], x.mean(dim=1)], dim=-1)
        hidden = self.shared_head(pooled)
        condition = torch.cat([hidden, theme_condition, horizon_condition], dim=-1)
        base_return = self.base_return_head(hidden).squeeze(-1)
        residual_raw = self.residual_head(condition).squeeze(-1)
        residual_gate = torch.sigmoid(self.gate_head(condition).squeeze(-1))
        residual = self.residual_shrinkage * residual_gate * residual_raw
        return {
            "return": base_return + residual,
            "base_return": base_return,
            "residual_return": residual,
            "residual_gate": residual_gate,
            "direction_logit": self.direction_head(hidden).squeeze(-1),
            "volatility": self.volatility_head(hidden).squeeze(-1),
        }


def make_date_loader(
    dataset: MultiHorizonThemeSequenceDataset,
    date_batch_count: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    groups = dataset.grouped_sample_indices()
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(groups)
    batches: list[list[int]] = []
    for start in range(0, len(groups), date_batch_count):
        batch = [sample_idx for group in groups[start : start + date_batch_count] for sample_idx in group]
        batches.append(batch)
    return DataLoader(dataset, batch_sampler=batches, num_workers=num_workers, pin_memory=pin_memory)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    direction_weight: float,
    volatility_weight: float,
    rank_weight: float,
    rank_margin: float,
    rank_temperature: float,
    residual_penalty: float,
    grad_clip: float,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None,
) -> float:
    model.train()
    return_loss = nn.HuberLoss()
    direction_loss = nn.BCEWithLogitsLoss()
    volatility_loss = nn.L1Loss()
    losses: list[float] = []
    for batch in loader:
        x = batch["x"].to(device)
        theme_id = batch["theme_id"].to(device)
        horizon_id = batch["horizon_id"].to(device)
        y_return = batch["target_return"].to(device)
        y_direction = batch["target_direction"].to(device)
        y_volatility = batch["target_volatility"].to(device)
        group_id = batch["group_id"].to(device)

        optimizer.zero_grad(set_to_none=True)
        autocast_context = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if amp_enabled
            else contextlib.nullcontext()
        )
        with autocast_context:
            output = model(x, theme_id, horizon_id)
            loss = return_loss(output["return"], y_return)
            if direction_weight:
                loss = loss + direction_weight * direction_loss(output["direction_logit"], y_direction)
            if volatility_weight:
                loss = loss + volatility_weight * volatility_loss(output["volatility"], y_volatility)
            if rank_weight:
                loss = loss + rank_weight * pairwise_rank_loss(
                    output["return"],
                    y_return,
                    group_id,
                    margin=rank_margin,
                    temperature=rank_temperature,
                )
            if residual_penalty:
                loss = loss + residual_penalty * output["residual_return"].pow(2).mean()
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
        "pred_return",
        "pred_base_return",
        "pred_residual_return",
        "pred_residual_gate",
        "pred_direction_prob",
        "pred_volatility",
        "true_return",
        "raw_true_return",
        "true_direction",
        "true_volatility",
        "horizon",
    ]
    out: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    for batch in loader:
        x = batch["x"].to(device)
        theme_id = batch["theme_id"].to(device)
        horizon_id = batch["horizon_id"].to(device)
        output = model(x, theme_id, horizon_id)
        out["pred_return"].append(output["return"].detach().cpu().numpy())
        out["pred_base_return"].append(output["base_return"].detach().cpu().numpy())
        out["pred_residual_return"].append(output["residual_return"].detach().cpu().numpy())
        out["pred_residual_gate"].append(output["residual_gate"].detach().cpu().numpy())
        out["pred_direction_prob"].append(torch.sigmoid(output["direction_logit"]).detach().cpu().numpy())
        out["pred_volatility"].append(output["volatility"].detach().cpu().numpy())
        out["true_return"].append(batch["target_return"].numpy())
        out["raw_true_return"].append(batch["raw_target_return"].numpy())
        out["true_direction"].append(batch["target_direction"].numpy())
        out["true_volatility"].append(batch["target_volatility"].numpy())
        out["horizon"].append(batch["horizon"].numpy())
    return {key: np.concatenate(values) for key, values in out.items()}


def rank_ic_for_frame(frame: pd.DataFrame) -> float:
    if len(frame) < 2:
        return float("nan")
    if frame["true_return"].nunique(dropna=True) < 2 or frame["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    return float(frame["true_return"].rank().corr(frame["pred_return"].rank(), method="pearson"))


def mean_rank_ic(dataset: MultiHorizonThemeSequenceDataset, true: np.ndarray, pred: np.ndarray, horizons: np.ndarray) -> float:
    frame = pd.DataFrame(
        {
            "origin_date": [metadata.origin_date for metadata in dataset.metadata()],
            "horizon": horizons,
            "true_return": true,
            "pred_return": pred,
        }
    )
    scores = []
    for _, group in frame.groupby(["horizon", "origin_date"], sort=False):
        score = rank_ic_for_frame(group)
        if pd.notna(score):
            scores.append(float(score))
    return float(np.mean(scores)) if scores else float("nan")


def summarize_by_horizon(
    split: str,
    model_name: str,
    true: np.ndarray,
    pred: np.ndarray,
    horizons: np.ndarray,
) -> list[dict]:
    rows: list[dict] = []
    for horizon in sorted(set(int(item) for item in horizons)):
        mask = horizons == horizon
        pred_h = pred[mask]
        true_h = true[mask]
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
                "sample_count": int(nonzero.sum()),
                "avg_true_return": float(np.mean(true_h)),
                "avg_pred_return": float(np.mean(pred_h)),
            }
        )
    return rows


def direction_rows(
    dataset: MultiHorizonThemeSequenceDataset,
    model_name: str,
    true: np.ndarray,
    pred: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    extra = extra or {}
    for idx, (metadata, true_value, pred_value) in enumerate(zip(dataset.metadata(), true, pred, strict=True)):
        row = {
            "split": metadata.split,
            "symbol": metadata.symbol,
            "origin_date": metadata.origin_date,
            "horizon": metadata.horizon,
            "theme_bucket": metadata.theme_bucket,
            "model": f"{model_name}_h{metadata.horizon}",
            "true_return": float(true_value),
            "pred_return": float(pred_value),
            "direction_correct": np.sign(true_value) == np.sign(pred_value) if pred_value != 0 else np.nan,
        }
        for key, values in extra.items():
            row[key] = float(values[idx])
        rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    data = pd.read_csv(args.features)
    manifest = load_manifest(Path(args.manifest))
    data = attach_theme_buckets(data, manifest)
    feature_cols = [col for col in finlite_feature_columns() if col in data.columns]
    if not feature_cols:
        raise SystemExit("No FinLite feature columns available.")
    required = ["symbol", "date", "split", "theme_bucket", *feature_cols]
    for horizon in args.horizons:
        required.extend(
            [
                f"target_return_{horizon}",
                f"target_direction_{horizon}",
                f"target_realized_vol_{horizon}",
            ]
        )
    data = data.dropna(subset=required).reset_index(drop=True)
    data = add_training_targets(data, args.horizons, args.target_transform)
    data = normalize_features(data, feature_cols, args.clip_features)

    horizons = [int(item) for item in args.horizons]
    horizon_to_id = {horizon: idx for idx, horizon in enumerate(horizons)}
    themes = sorted(data["theme_bucket"].astype(str).unique().tolist())
    theme_to_id = {theme: idx for idx, theme in enumerate(themes)}

    train_dataset = MultiHorizonThemeSequenceDataset(
        data, feature_cols, horizons, horizon_to_id, theme_to_id, "train", args.context_length
    )
    val_dataset = MultiHorizonThemeSequenceDataset(
        data, feature_cols, horizons, horizon_to_id, theme_to_id, "val", args.context_length
    )
    test_dataset = MultiHorizonThemeSequenceDataset(
        data, feature_cols, horizons, horizon_to_id, theme_to_id, "test", args.context_length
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
    val_loader = make_loader(val_dataset, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    test_loader = make_loader(test_dataset, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = ThemeConditionedResidualTSMixer(
        input_dim=len(feature_cols),
        context_length=args.context_length,
        num_themes=len(themes),
        num_horizons=len(horizons),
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
        f"horizons={horizons} parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_mae = float("inf")
    best_val_rank_ic = float("-inf")
    best_selection_score = float("-inf") if args.selection_metric == "val_rank_ic" else float("inf")
    best_epoch = 0
    patience_left = args.patience
    log_rows: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.direction_weight,
            args.volatility_weight,
            args.rank_weight,
            args.rank_margin,
            args.rank_temperature,
            args.residual_penalty,
            args.grad_clip,
            amp_enabled,
            scaler,
        )
        val_pred = predict(model, val_loader, device)
        val_mae = mae(val_pred["true_return"], val_pred["pred_return"])
        val_rmse = rmse(val_pred["true_return"], val_pred["pred_return"])
        val_rank_ic = mean_rank_ic(
            val_dataset,
            val_pred["true_return"],
            val_pred["pred_return"],
            val_pred["horizon"],
        )
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_rank_ic": val_rank_ic,
                "mean_abs_residual": float(np.mean(np.abs(val_pred["pred_residual_return"]))),
                "mean_residual_gate": float(np.mean(val_pred["pred_residual_gate"])),
            }
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} val_mae={val_mae:.6f} "
            f"val_rmse={val_rmse:.6f} val_rank_ic={val_rank_ic:.6f} "
            f"residual_abs={np.mean(np.abs(val_pred['pred_residual_return'])):.6f} "
            f"gate={np.mean(val_pred['pred_residual_gate']):.6f}"
        )
        current_selection_score = val_rank_ic if args.selection_metric == "val_rank_ic" else val_mae
        if is_better_metric(args.selection_metric, current_selection_score, best_selection_score):
            best_selection_score = current_selection_score
            best_val_mae = val_mae
            best_val_rank_ic = val_rank_ic
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    test_pred = predict(model, test_loader, device)
    zero_pred = np.zeros_like(test_pred["true_return"])
    train_val_true = np.concatenate([train_dataset.target_returns(), val_dataset.target_returns()])
    mean_pred = np.full_like(test_pred["true_return"], float(np.mean(train_val_true)))

    model_name = args.model_name
    summary_rows = []
    for row in summarize_by_horizon("test", model_name, test_pred["true_return"], test_pred["pred_return"], test_pred["horizon"]):
        row.update(
            {
                "best_epoch": best_epoch,
                "best_val_mae": best_val_mae,
                "best_val_rank_ic": best_val_rank_ic,
                "selection_metric": args.selection_metric,
                "context_length": args.context_length,
                "target_transform": args.target_transform,
                "device": str(device),
                "cuda_name": cuda_name(device),
                "amp": amp_enabled,
                "d_model": args.d_model,
                "num_blocks": args.num_blocks,
                "rank_weight": args.rank_weight,
                "residual_shrinkage": args.residual_shrinkage,
                "residual_penalty": args.residual_penalty,
                "batch_mode": args.batch_mode,
            }
        )
        summary_rows.append(row)
    for baseline_name, baseline_pred in [("zero_return", zero_pred), ("train_val_mean_return", mean_pred)]:
        for row in summarize_by_horizon("test", baseline_name, test_pred["true_return"], baseline_pred, test_pred["horizon"]):
            row.update(
                {
                    "best_epoch": np.nan,
                    "best_val_mae": np.nan,
                    "best_val_rank_ic": np.nan,
                    "selection_metric": args.selection_metric,
                    "context_length": args.context_length,
                    "target_transform": args.target_transform,
                    "device": str(device),
                    "cuda_name": cuda_name(device),
                    "amp": amp_enabled,
                    "d_model": args.d_model,
                    "num_blocks": args.num_blocks,
                    "rank_weight": args.rank_weight,
                    "residual_shrinkage": args.residual_shrinkage,
                    "residual_penalty": args.residual_penalty,
                    "batch_mode": args.batch_mode,
                }
            )
            summary_rows.append(row)

    direction_data = direction_rows(
        test_dataset,
        model_name,
        test_pred["true_return"],
        test_pred["pred_return"],
        extra={
            "pred_base_return": test_pred["pred_base_return"],
            "pred_residual_return": test_pred["pred_residual_return"],
            "pred_residual_gate": test_pred["pred_residual_gate"],
            "pred_direction_prob": test_pred["pred_direction_prob"],
            "pred_volatility": test_pred["pred_volatility"],
        },
    )
    direction_data.extend(direction_rows(test_dataset, "zero_return", test_pred["true_return"], zero_pred))
    direction_data.extend(direction_rows(test_dataset, "train_val_mean_return", test_pred["true_return"], mean_pred))

    prefix = args.output_prefix or f"p16_theme_conditioned_tsmixer_ctx{args.context_length}_seed{args.seed}"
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
            "horizon_to_id": horizon_to_id,
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "best_val_rank_ic": best_val_rank_ic,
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

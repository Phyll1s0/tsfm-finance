from __future__ import annotations

import argparse
import contextlib
import copy
import math
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from tsfm_finance.utils.torch_backend import format_torch_backend_summary

from train_p52_kronos_style_token_lm import TemporalEmbedding
from train_p53_learned_token_lm import resolve_device, set_seed
from train_p53_return_aware_tokenizer import normalized_weight_vector, weighted_rankic_macro


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P53.11 cached horizon-conditioned token Transformer adapter."
    )
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "processed" / "p53_token_cache"))
    parser.add_argument("--cache-prefix", default="p53_all_a_300_horizon_aware_token_cache")
    parser.add_argument("--output-prefix", default="p53_cached_horizon_adapter")
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--return-scale", type=float, default=100.0)
    parser.add_argument("--direction-weight", type=float, default=0.05)
    parser.add_argument("--horizon-loss-weights", type=float, nargs="+", default=[0.5, 0.75, 1.75, 2.25])
    parser.add_argument("--horizon-score-weights", type=float, nargs="+", default=[0.25, 0.5, 2.0, 2.5])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--backend-check-only", action="store_true")
    return parser.parse_args()


class TokenCacheDataset(Dataset):
    def __init__(self, cache_path: Path, context_length: int) -> None:
        cache = np.load(cache_path)
        self.s1 = cache["s1"][:, :context_length].astype(np.int64)
        self.s2 = cache["s2"][:, :context_length].astype(np.int64)
        self.stamp = cache["stamp"][:, :context_length, :].astype(np.float32)
        self.returns = cache["true_returns"].astype(np.float32)
        self.origin_date = cache["origin_date"].astype(str)
        self.symbol = cache["symbol"].astype(str)
        self.horizons = cache["horizons"].astype(np.int64)

    def __len__(self) -> int:
        return int(self.s1.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        returns = self.returns[idx]
        return {
            "s1": torch.from_numpy(self.s1[idx]),
            "s2": torch.from_numpy(self.s2[idx]),
            "stamp": torch.from_numpy(self.stamp[idx]),
            "returns": torch.from_numpy(returns),
            "directions": torch.from_numpy((returns > 0).astype(np.float32)),
            "origin_date": str(self.origin_date[idx]),
            "symbol": str(self.symbol[idx]),
        }


class CachedHorizonAdapter(nn.Module):
    def __init__(
        self,
        s1_vocab_size: int,
        s2_vocab_size: int,
        horizon_count: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        max_context: int,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d-model must be divisible by num-heads")
        self.s1_embedding = nn.Embedding(s1_vocab_size, d_model)
        self.s2_embedding = nn.Embedding(s2_vocab_size, d_model)
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.time_embedding = TemporalEmbedding(d_model)
        self.position_embedding = nn.Parameter(torch.randn(1, max_context, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.horizon_embedding = nn.Embedding(horizon_count, d_model)
        self.return_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )
        self.direction_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, s1: torch.Tensor, s2: torch.Tensor, stamp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        token = torch.cat([self.s1_embedding(s1), self.s2_embedding(s2)], dim=-1)
        x = self.fusion(token) + self.time_embedding(stamp) + self.position_embedding[:, : s1.shape[1], :]
        hidden = self.norm(self.transformer(x))
        last = hidden[:, -1, :]
        mean = hidden.mean(dim=1)
        horizon_ids = torch.arange(self.horizon_embedding.num_embeddings, device=s1.device)
        horizon = self.horizon_embedding(horizon_ids)
        batch_size = s1.shape[0]
        features = torch.cat(
            [
                last[:, None, :].expand(batch_size, horizon.shape[0], -1),
                mean[:, None, :].expand(batch_size, horizon.shape[0], -1),
                horizon[None, :, :].expand(batch_size, -1, -1),
            ],
            dim=-1,
        )
        pred_returns = self.return_head(features).squeeze(-1)
        direction_logits = self.direction_head(features).squeeze(-1)
        return pred_returns, direction_logits


def make_loader(dataset: Dataset, args: argparse.Namespace, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def weighted_losses(
    pred_returns: torch.Tensor,
    direction_logits: torch.Tensor,
    returns: torch.Tensor,
    directions: torch.Tensor,
    return_scale: float,
    horizon_weights: torch.Tensor,
    direction_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = torch.isfinite(returns)
    scaled_returns = torch.where(valid, returns * float(return_scale), torch.zeros_like(returns))
    weight_matrix = horizon_weights.view(1, -1).expand_as(returns)
    if valid.any():
        weights = weight_matrix[valid]
        denom = weights.sum().clamp_min(1e-8)
        return_raw = F.smooth_l1_loss(pred_returns, scaled_returns, reduction="none")
        direction_raw = F.binary_cross_entropy_with_logits(direction_logits, directions, reduction="none")
        return_loss = (return_raw[valid] * weights).sum() / denom
        direction_loss = (direction_raw[valid] * weights).sum() / denom
    else:
        return_loss = pred_returns.sum() * 0.0
        direction_loss = direction_logits.sum() * 0.0
    return return_loss + float(direction_weight) * direction_loss, return_loss, direction_loss


def rankic_by_date(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    out: list[dict[str, object]] = []
    for horizon, horizon_frame in frame.groupby("horizon", sort=True):
        for origin_date, group in horizon_frame.groupby("origin_date", sort=False):
            group = group.replace([np.inf, -np.inf], np.nan).dropna(subset=["pred_return", "true_return"])
            if len(group) < 2 or group["pred_return"].nunique() < 2 or group["true_return"].nunique() < 2:
                continue
            rankic = group["pred_return"].rank(method="average").corr(
                group["true_return"].rank(method="average"),
                method="pearson",
            )
            if pd.notna(rankic):
                out.append(
                    {
                        "horizon": int(horizon),
                        "origin_date": origin_date,
                        "rankic": float(rankic),
                        "asset_count": int(len(group)),
                    }
                )
    return pd.DataFrame(out)


@torch.no_grad()
def evaluate(
    model: CachedHorizonAdapter,
    loader: DataLoader,
    split: str,
    horizons: np.ndarray,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    model.eval()
    rows: list[dict[str, object]] = []
    return_maes: list[float] = []
    direction_accs: list[float] = []
    losses: list[float] = []
    horizon_weights = normalized_weight_vector(args.horizon_loss_weights, len(horizons), device)
    for batch in loader:
        s1 = batch["s1"].to(device)
        s2 = batch["s2"].to(device)
        stamp = batch["stamp"].to(device)
        returns = batch["returns"].to(device)
        directions = batch["directions"].to(device)
        pred_scaled, direction_logits = model(s1, s2, stamp)
        loss, _, _ = weighted_losses(
            pred_scaled,
            direction_logits,
            returns,
            directions,
            args.return_scale,
            horizon_weights,
            args.direction_weight,
        )
        pred_returns = pred_scaled / float(args.return_scale)
        valid = torch.isfinite(returns)
        if valid.any():
            return_maes.append(float((pred_returns[valid] - returns[valid]).abs().mean().cpu()))
            direction_accs.append(float(((direction_logits[valid] > 0).float() == directions[valid]).float().mean().cpu()))
        losses.append(float(loss.cpu()))
        for row_idx, origin_date in enumerate(batch["origin_date"]):
            symbol = str(batch["symbol"][row_idx])
            for horizon_idx, horizon in enumerate(horizons.tolist()):
                rows.append(
                    {
                        "split": split,
                        "symbol": symbol,
                        "origin_date": str(origin_date),
                        "horizon": int(horizon),
                        "pred_return": float(pred_returns[row_idx, horizon_idx].cpu()),
                        "true_return": float(returns[row_idx, horizon_idx].cpu()),
                    }
                )
    rankic = rankic_by_date(rows)
    summary: dict[str, float | int | str] = {
        "split": split,
        "loss": float(np.mean(losses)),
        "return_mae": float(np.mean(return_maes)) if return_maes else float("nan"),
        "direction_accuracy": float(np.mean(direction_accs)) if direction_accs else float("nan"),
        "sample_count": int(len(loader.dataset)),
    }
    rankic_values: list[float] = []
    for horizon in horizons.tolist():
        horizon_rankic = rankic[rankic["horizon"] == horizon] if not rankic.empty else pd.DataFrame()
        value = float(horizon_rankic["rankic"].mean()) if not horizon_rankic.empty else float("nan")
        summary[f"h{int(horizon)}_rankic_mean"] = value
        summary[f"h{int(horizon)}_rankic_dates"] = int(len(horizon_rankic))
        rankic_values.append(value)
    score_weights = normalized_weight_vector(args.horizon_score_weights, len(horizons), torch.device("cpu"))
    summary["rankic_macro"] = float(np.nanmean(rankic_values))
    summary["rankic_weighted"] = weighted_rankic_macro(rankic_values, score_weights)
    return summary, rankic


def train_one_epoch(
    model: CachedHorizonAdapter,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    args: argparse.Namespace,
    scaler: torch.amp.GradScaler | None,
    horizon_count: int,
) -> dict[str, float]:
    model.train()
    horizon_weights = normalized_weight_vector(args.horizon_loss_weights, horizon_count, device)
    losses: list[float] = []
    return_losses: list[float] = []
    direction_losses: list[float] = []
    for batch in loader:
        s1 = batch["s1"].to(device)
        s2 = batch["s2"].to(device)
        stamp = batch["stamp"].to(device)
        returns = batch["returns"].to(device)
        directions = batch["directions"].to(device)
        optimizer.zero_grad(set_to_none=True)
        autocast = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if scaler is not None else contextlib.nullcontext()
        with autocast:
            pred_scaled, direction_logits = model(s1, s2, stamp)
            loss, return_loss, direction_loss = weighted_losses(
                pred_scaled,
                direction_logits,
                returns,
                directions,
                args.return_scale,
                horizon_weights,
                args.direction_weight,
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(float(loss.detach().cpu()))
        return_losses.append(float(return_loss.detach().cpu()))
        direction_losses.append(float(direction_loss.detach().cpu()))
    return {
        "loss": float(np.mean(losses)),
        "return_loss": float(np.mean(return_losses)),
        "direction_loss": float(np.mean(direction_losses)),
    }


def write_report(path: Path, args: argparse.Namespace, summary: pd.DataFrame, parameter_count: int, best_epoch: int, horizons: np.ndarray) -> None:
    horizon_list = [int(horizon) for horizon in horizons.tolist()]
    lines = [
        "# P53.11 Cached Horizon Adapter",
        "",
        "This run trains a horizon-conditioned Transformer adapter directly on cached learned tokens. It avoids online tokenizer execution and explicitly conditions prediction on h1/h5/h20/h30.",
        "",
        f"- cache_prefix: {args.cache_prefix}",
        f"- horizons: {horizon_list}",
        f"- Transformer: d_model={args.d_model}, layers={args.num_layers}, heads={args.num_heads}",
        f"- parameters: {parameter_count}",
        f"- best_epoch: {best_epoch}",
        "",
        "| split | loss | return MAE | dir acc | rankic weighted | "
        + " | ".join([f"h{h} RankIC" for h in horizon_list])
        + " |",
        "|---|---:|---:|---:|---:|" + "---:|" * len(horizon_list),
    ]
    for row in summary.to_dict("records"):
        horizon_cells = " | ".join([f"{row.get(f'h{h}_rankic_mean', float('nan')):.6f}" for h in horizon_list])
        lines.append(
            "| {split} | {loss:.6f} | {return_mae:.6f} | {direction_accuracy:.4f} | {rankic_weighted:.6f} | ".format(
                **row
            )
            + horizon_cells
            + " |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- This is not a causal next-token LM; it is a sequence-aware adapter over cached tokens.",
            "- Use it to test whether learned token sequences contain horizon-specific return information once the bottleneck of autoregressive decoding is removed.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    scaler = torch.amp.GradScaler("cuda") if args.amp and device.type == "cuda" else None
    print(format_torch_backend_summary(device))
    if args.backend_check_only:
        return
    cache_dir = Path(args.cache_dir)
    train_dataset = TokenCacheDataset(cache_dir / f"{args.cache_prefix}_train.npz", args.context_length)
    val_dataset = TokenCacheDataset(cache_dir / f"{args.cache_prefix}_val.npz", args.context_length)
    test_dataset = TokenCacheDataset(cache_dir / f"{args.cache_prefix}_test.npz", args.context_length)
    horizons = train_dataset.horizons
    train_loader = make_loader(train_dataset, args, shuffle=True, device=device)
    val_loader = make_loader(val_dataset, args, shuffle=False, device=device)
    test_loader = make_loader(test_dataset, args, shuffle=False, device=device)

    s1_vocab_size = int(max(train_dataset.s1.max(), val_dataset.s1.max(), test_dataset.s1.max()) + 1)
    s2_vocab_size = int(max(train_dataset.s2.max(), val_dataset.s2.max(), test_dataset.s2.max()) + 1)
    model = CachedHorizonAdapter(
        s1_vocab_size=max(s1_vocab_size, 64),
        s2_vocab_size=max(s2_vocab_size, 128),
        horizon_count=len(horizons),
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_context=args.context_length,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.05,
        div_factor=10,
    )
    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"device={device} amp={scaler is not None} train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset)} "
        f"s1_vocab={max(s1_vocab_size, 64)} s2_vocab={max(s2_vocab_size, 128)} parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score = float("-inf")
    train_rows: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, scheduler, device, args, scaler, len(horizons))
        val_summary, _ = evaluate(model, val_loader, "val", horizons, device, args)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_return_loss": train_metrics["return_loss"],
            "train_direction_loss": train_metrics["direction_loss"],
            "val_loss": float(val_summary["loss"]),
            "val_rankic_macro": float(val_summary["rankic_macro"]),
            "val_rankic_weighted": float(val_summary["rankic_weighted"]),
        }
        train_rows.append(row)
        print(
            f"epoch={epoch:03d} train_loss={row['train_loss']:.6f} val_loss={row['val_loss']:.6f} "
            f"val_rankic_macro={row['val_rankic_macro']:.6f} val_rankic_weighted={row['val_rankic_weighted']:.6f}"
        )
        if float(val_summary["rankic_weighted"]) > best_score:
            best_score = float(val_summary["rankic_weighted"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_summary, val_rankic = evaluate(model, val_loader, "val", horizons, device, args)
    test_summary, test_rankic = evaluate(model, test_loader, "test", horizons, device, args)
    summary = pd.DataFrame([val_summary, test_summary])
    rankic = pd.concat([val_rankic.assign(split="val"), test_rankic.assign(split="test")], ignore_index=True)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    models_dir = PROJECT_ROOT / "results" / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic_by_date.csv"
    train_log_path = metrics_dir / f"{prefix}_train_log.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    model_path = models_dir / f"{prefix}.pt"
    summary.to_csv(summary_path, index=False)
    rankic.to_csv(rankic_path, index=False)
    pd.DataFrame(train_rows).to_csv(train_log_path, index=False)
    torch.save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "horizons": horizons.tolist(),
            "parameter_count": parameter_count,
            "best_epoch": best_epoch,
            "best_score": best_score,
        },
        model_path,
    )
    write_report(report_path, args, summary, parameter_count, best_epoch, horizons)
    print(f"wrote {summary_path}")
    print(f"wrote {rankic_path}")
    print(f"wrote {train_log_path}")
    print(f"wrote {report_path}")
    print(f"wrote {model_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

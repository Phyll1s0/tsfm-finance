from __future__ import annotations

import argparse
import contextlib
import copy
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from train_p53_learned_kline_tokenizer import (
    FEATURE_COLUMNS,
    LearnedKlineTokenizer,
    feature_weights,
    load_ohlcv,
    normalized_kl_to_uniform,
    resolve_device,
    set_seed,
    temperature_for_epoch,
    weighted_reconstruction_loss,
)


@dataclass(frozen=True)
class ReturnAwareSample:
    symbol: str
    start_idx: int
    origin_date: str
    split: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P53.6 return-aware K-line tokenizer with reconstruction, code balance, return, and direction objectives."
    )
    parser.add_argument("--ohlcv-data", default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"))
    parser.add_argument("--sample-size", default="300")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--prediction-length", type=int, default=30)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20, 30])
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--s1-vocab-size", type=int, default=64)
    parser.add_argument("--s2-vocab-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--balance-weight", type=float, default=0.02)
    parser.add_argument("--return-weight", type=float, default=0.15)
    parser.add_argument("--direction-weight", type=float, default=0.05)
    parser.add_argument("--horizon-loss-weights", type=float, nargs="+", default=None)
    parser.add_argument("--horizon-score-weights", type=float, nargs="+", default=None)
    parser.add_argument("--return-scale", type=float, default=100.0)
    parser.add_argument("--temperature-start", type=float, default=1.0)
    parser.add_argument("--temperature-end", type=float, default=0.35)
    parser.add_argument("--max-train-samples", type=int, default=80000)
    parser.add_argument("--max-val-samples", type=int, default=20000)
    parser.add_argument("--max-test-samples", type=int, default=20000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--output-prefix", default="p53_return_aware_tokenizer")
    return parser.parse_args()


class ReturnAwareTokenizerDataset(Dataset):
    def __init__(self, data: pd.DataFrame, split: str, args: argparse.Namespace) -> None:
        self.split = split
        self.context_length = int(args.context_length)
        self.prediction_length = max(int(args.prediction_length), max(int(horizon) for horizon in args.horizons))
        self.window_length = self.context_length + self.prediction_length + 1
        self.clip = float(args.clip)
        self.horizons = [int(horizon) for horizon in args.horizons]
        self.train_end = pd.Timestamp(args.train_end)
        self.val_end = pd.Timestamp(args.val_end)
        self.frames: dict[str, pd.DataFrame] = {}
        self.samples: list[ReturnAwareSample] = []

        for symbol, symbol_frame in data.groupby("symbol", sort=False):
            frame = symbol_frame.sort_values("date").reset_index(drop=True).copy()
            if len(frame) < self.window_length:
                continue
            self.frames[str(symbol)] = frame
            for start_idx in range(0, len(frame) - self.window_length + 1):
                origin_idx = start_idx + self.context_length - 1
                origin_date = pd.Timestamp(frame.at[origin_idx, "date"])
                sample_split = self._date_split(origin_date)
                if sample_split == split:
                    self.samples.append(ReturnAwareSample(str(symbol), start_idx, str(origin_date.date()), sample_split))

        cap = {
            "train": int(args.max_train_samples),
            "val": int(args.max_val_samples),
            "test": int(args.max_test_samples),
        }.get(split, 0)
        if cap > 0 and len(self.samples) > cap:
            rng = random.Random(args.seed + {"train": 31, "val": 32, "test": 33}[split])
            rng.shuffle(self.samples)
            self.samples = self.samples[:cap]
        if not self.samples:
            raise ValueError(f"no samples for split={split}")

    def _date_split(self, date: pd.Timestamp) -> str:
        if date <= self.train_end:
            return "train"
        if date <= self.val_end:
            return "val"
        return "test"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        sample = self.samples[idx]
        frame = self.frames[sample.symbol]
        window = frame.iloc[sample.start_idx : sample.start_idx + self.window_length]
        raw = window[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        past = raw[: self.context_length]
        mean = np.nanmean(past, axis=0)
        std = np.nanstd(past, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        x = np.clip((raw - mean) / (std + 1e-5), -self.clip, self.clip).astype(np.float32)

        context_idx = self.context_length - 1
        current_close = float(raw[context_idx, 3])
        returns: list[float] = []
        for horizon in self.horizons:
            future_close = float(raw[context_idx + horizon, 3])
            if current_close <= 0 or future_close <= 0:
                returns.append(float("nan"))
            else:
                returns.append(float(np.log(future_close) - np.log(current_close)))
        returns_array = np.asarray(returns, dtype=np.float32)
        return {
            "x": torch.from_numpy(x),
            "returns": torch.from_numpy(returns_array),
            "directions": torch.from_numpy((returns_array > 0).astype(np.float32)),
            "origin_date": sample.origin_date,
            "symbol": sample.symbol,
        }


class ReturnAwareKlineTokenizer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        s1_vocab_size: int,
        s2_vocab_size: int,
        d_model: int,
        dropout: float,
        horizon_count: int,
    ) -> None:
        super().__init__()
        self.tokenizer = LearnedKlineTokenizer(input_dim, s1_vocab_size, s2_vocab_size, d_model, dropout)
        self.horizon_count = int(horizon_count)
        self.context_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        self.return_head = nn.Linear(d_model, horizon_count)
        self.direction_head = nn.Linear(d_model, horizon_count)

    def _soft_token_z(self, s1_logits: torch.Tensor, s2_logits: torch.Tensor, temperature: float) -> torch.Tensor:
        tau = max(float(temperature), 1e-3)
        s1_soft = torch.softmax(s1_logits.float() / tau, dim=-1).to(dtype=s1_logits.dtype)
        s2_soft = torch.softmax(s2_logits.float() / tau, dim=-1).to(dtype=s2_logits.dtype)
        s1_z = s1_soft @ self.tokenizer.s1_embedding
        s2_z = s2_soft @ self.tokenizer.s2_embedding
        return torch.cat([s1_z, s2_z], dim=-1)

    def forward(self, x: torch.Tensor, temperature: float, context_length: int) -> dict[str, torch.Tensor]:
        out = self.tokenizer(x, temperature=temperature, hard=True)
        token_z = self._soft_token_z(out["s1_logits"], out["s2_logits"], temperature)
        context_idx = int(context_length) - 1
        context_z = token_z[:, context_idx, :]
        past_z = token_z[:, :context_length, :].mean(dim=1)
        summary = self.context_head(torch.cat([context_z, past_z], dim=-1))
        out["pred_returns"] = self.return_head(summary)
        out["direction_logits"] = self.direction_head(summary)
        return out


def make_loader(dataset: Dataset, args: argparse.Namespace, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def return_losses(
    pred_returns: torch.Tensor,
    direction_logits: torch.Tensor,
    returns: torch.Tensor,
    directions: torch.Tensor,
    return_scale: float,
    horizon_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = torch.isfinite(returns)
    scaled_returns = torch.where(valid, returns * float(return_scale), torch.zeros_like(returns))
    weight_matrix = horizon_weights.view(1, -1).expand_as(returns)
    if valid.any():
        valid_weights = weight_matrix[valid]
        return_loss_raw = F.smooth_l1_loss(pred_returns, scaled_returns, reduction="none")
        direction_loss_raw = F.binary_cross_entropy_with_logits(direction_logits, directions, reduction="none")
        denom = valid_weights.sum().clamp_min(1e-8)
        return_loss = (return_loss_raw[valid] * valid_weights).sum() / denom
        direction_loss = (direction_loss_raw[valid] * valid_weights).sum() / denom
    else:
        return_loss = pred_returns.sum() * 0.0
        direction_loss = direction_logits.sum() * 0.0
    return return_loss, direction_loss


def normalized_weight_vector(values: list[float] | None, count: int, device: torch.device) -> torch.Tensor:
    if values is None:
        values = [1.0] * count
    if len(values) != count:
        raise ValueError(f"weight count {len(values)} does not match horizon count {count}")
    weights = torch.tensor(values, dtype=torch.float32, device=device)
    if torch.any(weights <= 0):
        raise ValueError("horizon weights must be positive")
    return weights / weights.mean().clamp_min(1e-8)


def weighted_rankic_macro(rankic_values: list[float], weights: torch.Tensor) -> float:
    pairs = [
        (value, float(weights[idx].detach().cpu()))
        for idx, value in enumerate(rankic_values)
        if np.isfinite(value)
    ]
    if not pairs:
        return float("nan")
    total_weight = sum(weight for _, weight in pairs)
    return float(sum(value * weight for value, weight in pairs) / max(total_weight, 1e-8))


def train_one_epoch(
    model: ReturnAwareKlineTokenizer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
    scaler: torch.amp.GradScaler | None,
    temperature: float,
) -> dict[str, float]:
    model.train()
    weights = feature_weights(device)
    horizon_weights = normalized_weight_vector(args.horizon_loss_weights, len(args.horizons), device)
    totals: dict[str, list[float]] = {"loss": [], "recon": [], "balance": [], "return": [], "direction": []}
    for batch in loader:
        x = batch["x"].to(device)
        returns = batch["returns"].to(device)
        directions = batch["directions"].to(device)
        optimizer.zero_grad(set_to_none=True)
        autocast = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if scaler is not None else contextlib.nullcontext()
        with autocast:
            out = model(x, temperature=temperature, context_length=args.context_length)
            recon_loss = weighted_reconstruction_loss(out["recon"], x, weights)
            balance_loss = normalized_kl_to_uniform(out["s1_logits"]) + normalized_kl_to_uniform(out["s2_logits"])
            ret_loss, dir_loss = return_losses(
                out["pred_returns"],
                out["direction_logits"],
                returns,
                directions,
                args.return_scale,
                horizon_weights,
            )
            loss = (
                recon_loss
                + float(args.balance_weight) * balance_loss
                + float(args.return_weight) * ret_loss
                + float(args.direction_weight) * dir_loss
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
        totals["loss"].append(float(loss.detach().cpu()))
        totals["recon"].append(float(recon_loss.detach().cpu()))
        totals["balance"].append(float(balance_loss.detach().cpu()))
        totals["return"].append(float(ret_loss.detach().cpu()))
        totals["direction"].append(float(dir_loss.detach().cpu()))
    return {key: float(np.mean(values)) for key, values in totals.items()}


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
    model: ReturnAwareKlineTokenizer,
    loader: DataLoader,
    split: str,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[dict[str, float | int | str], pd.DataFrame, pd.DataFrame]:
    model.eval()
    weights = feature_weights(device)
    recon_losses: list[float] = []
    mse_losses: list[float] = []
    close_mses: list[float] = []
    return_maes: list[float] = []
    direction_accs: list[float] = []
    s1_counts = torch.zeros(args.s1_vocab_size, dtype=torch.long)
    s2_counts = torch.zeros(args.s2_vocab_size, dtype=torch.long)
    pred_rows: list[dict[str, object]] = []
    sample_count = 0
    token_count = 0
    horizons = [int(horizon) for horizon in args.horizons]

    for batch in loader:
        x = batch["x"].to(device)
        returns = batch["returns"].to(device)
        directions = batch["directions"].to(device)
        out = model(x, temperature=float(args.temperature_end), context_length=args.context_length)
        recon = out["recon"]
        pred_returns = out["pred_returns"] / float(args.return_scale)
        direction_logits = out["direction_logits"]
        valid = torch.isfinite(returns)

        recon_losses.append(float(weighted_reconstruction_loss(recon, x, weights).cpu()))
        mse_losses.append(float((recon - x).pow(2).mean().cpu()))
        close_mses.append(float((recon[:, :, 3] - x[:, :, 3]).pow(2).mean().cpu()))
        if valid.any():
            return_maes.append(float((pred_returns[valid] - returns[valid]).abs().mean().cpu()))
            direction_pred = (direction_logits[valid] > 0).float()
            direction_accs.append(float((direction_pred == directions[valid]).float().mean().cpu()))

        s1_counts += torch.bincount(out["s1_ids"].reshape(-1).cpu(), minlength=args.s1_vocab_size)
        s2_counts += torch.bincount(out["s2_ids"].reshape(-1).cpu(), minlength=args.s2_vocab_size)
        sample_count += int(x.shape[0])
        token_count += int(x.shape[0] * x.shape[1])

        for row_idx, origin_date in enumerate(batch["origin_date"]):
            symbol = str(batch["symbol"][row_idx])
            for horizon_idx, horizon in enumerate(horizons):
                pred_rows.append(
                    {
                        "split": split,
                        "symbol": symbol,
                        "origin_date": str(origin_date),
                        "horizon": int(horizon),
                        "pred_return": float(pred_returns[row_idx, horizon_idx].cpu()),
                        "true_return": float(returns[row_idx, horizon_idx].cpu()),
                    }
                )

    rankic = rankic_by_date(pred_rows)
    s1_prob = (s1_counts.float() / s1_counts.sum().clamp_min(1)).clamp_min(1e-12)
    s2_prob = (s2_counts.float() / s2_counts.sum().clamp_min(1)).clamp_min(1e-12)
    s1_entropy = float(-(s1_prob * s1_prob.log()).sum())
    s2_entropy = float(-(s2_prob * s2_prob.log()).sum())
    summary: dict[str, float | int | str] = {
        "split": split,
        "weighted_recon_mse": float(np.mean(recon_losses)),
        "plain_recon_mse": float(np.mean(mse_losses)),
        "close_recon_mse": float(np.mean(close_mses)),
        "return_mae": float(np.mean(return_maes)) if return_maes else float("nan"),
        "direction_accuracy": float(np.mean(direction_accs)) if direction_accs else float("nan"),
        "s1_entropy": s1_entropy,
        "s1_perplexity": float(math.exp(s1_entropy)),
        "s1_used_codes": int((s1_counts > 0).sum()),
        "s1_vocab_size": int(args.s1_vocab_size),
        "s2_entropy": s2_entropy,
        "s2_perplexity": float(math.exp(s2_entropy)),
        "s2_used_codes": int((s2_counts > 0).sum()),
        "s2_vocab_size": int(args.s2_vocab_size),
        "sample_count": sample_count,
        "token_count": token_count,
    }
    for horizon in horizons:
        horizon_rankic = rankic[rankic["horizon"] == horizon] if not rankic.empty else pd.DataFrame()
        summary[f"h{horizon}_rankic_mean"] = float(horizon_rankic["rankic"].mean()) if not horizon_rankic.empty else float("nan")
        summary[f"h{horizon}_rankic_dates"] = int(len(horizon_rankic))

    usage_rows: list[dict[str, float | int | str]] = []
    for level, counts, vocab_size in [
        ("s1", s1_counts, args.s1_vocab_size),
        ("s2", s2_counts, args.s2_vocab_size),
    ]:
        total = int(counts.sum())
        for token_id, count in enumerate(counts.tolist()):
            if count:
                usage_rows.append(
                    {
                        "split": split,
                        "level": level,
                        "token_id": int(token_id),
                        "count": int(count),
                        "share": float(count / total) if total else 0.0,
                        "vocab_size": int(vocab_size),
                    }
                )
    return summary, rankic, pd.DataFrame(usage_rows)


def write_report(path: Path, args: argparse.Namespace, summary: pd.DataFrame, parameter_count: int, best_epoch: int) -> None:
    horizons = [int(horizon) for horizon in args.horizons]
    lines = [
        "# P53.6 Return-Aware K-line Tokenizer",
        "",
        "This tokenizer keeps P53 reconstruction/code-usage objectives, but adds future return regression and direction classification heads from the context token representation.",
        "",
        f"- horizons: {horizons}",
        f"- return_scale: {args.return_scale}",
        f"- return_weight: {args.return_weight}",
        f"- direction_weight: {args.direction_weight}",
        f"- horizon_loss_weights: {args.horizon_loss_weights}",
        f"- horizon_score_weights: {args.horizon_score_weights}",
        f"- parameters: {parameter_count}",
        f"- best_epoch: {best_epoch}",
        "",
        "| split | recon MSE | close MSE | return MAE | dir acc | s1 used | s2 used | "
        + " | ".join([f"h{h} RankIC" for h in horizons])
        + " |",
        "|---|---:|---:|---:|---:|---:|---:|"
        + "---:|" * len(horizons),
    ]
    for row in summary.to_dict("records"):
        horizon_cells = " | ".join([f"{row.get(f'h{h}_rankic_mean', float('nan')):.6f}" for h in horizons])
        lines.append(
            "| {split} | {weighted_recon_mse:.6f} | {close_recon_mse:.6f} | {return_mae:.6f} | {direction_accuracy:.4f} | {s1_used_codes}/{s1_vocab_size} | {s2_used_codes}/{s2_vocab_size} | ".format(
                **row
            )
            + horizon_cells
            + " |"
        )
    lines.extend(
        [
            "",
            "Decision rule:",
            "- If auxiliary h5/h20/h30 RankIC improves over reconstruction-only P53 signals, freeze this tokenizer and retrain the P52 causal LM.",
            "- If it only improves the auxiliary head but not the autoregressive LM, move to official Kronos tokenizer adaptation or sequence-level token cache.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    data = load_ohlcv(Path(args.ohlcv_data), args)
    train_dataset = ReturnAwareTokenizerDataset(data, "train", args)
    val_dataset = ReturnAwareTokenizerDataset(data, "val", args)
    test_dataset = ReturnAwareTokenizerDataset(data, "test", args)
    train_loader = make_loader(train_dataset, args, shuffle=True, device=device)
    val_loader = make_loader(val_dataset, args, shuffle=False, device=device)
    test_loader = make_loader(test_dataset, args, shuffle=False, device=device)

    model = ReturnAwareKlineTokenizer(
        input_dim=len(FEATURE_COLUMNS),
        s1_vocab_size=args.s1_vocab_size,
        s2_vocab_size=args.s2_vocab_size,
        d_model=args.d_model,
        dropout=args.dropout,
        horizon_count=len(args.horizons),
    ).to(device)
    if args.init_checkpoint:
        checkpoint_path = Path(args.init_checkpoint)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = checkpoint.get("model_state", checkpoint)
        model.load_state_dict(state)
        print(f"loaded init_checkpoint={checkpoint_path}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"device={device} amp={amp_enabled} symbols={data['symbol'].nunique()} "
        f"train_samples={len(train_dataset)} val_samples={len(val_dataset)} test_samples={len(test_dataset)} "
        f"parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_score = float("-inf")
    best_epoch = 0
    train_log: list[dict[str, float | int]] = []
    score_weights = normalized_weight_vector(args.horizon_score_weights, len(args.horizons), torch.device("cpu"))
    for epoch in range(1, args.epochs + 1):
        temperature = temperature_for_epoch(args, epoch)
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, args, scaler, temperature)
        val_summary, _, _ = evaluate(model, val_loader, "val", device, args)
        rankic_values = [
            float(val_summary.get(f"h{int(horizon)}_rankic_mean", float("nan")))
            for horizon in args.horizons
        ]
        valid_rankics = [value for value in rankic_values if np.isfinite(value)]
        val_rankic_macro = float(np.mean(valid_rankics)) if valid_rankics else float("nan")
        val_rankic_weighted = weighted_rankic_macro(rankic_values, score_weights)
        row = {
            "epoch": int(epoch),
            "temperature": float(temperature),
            "train_loss": train_metrics["loss"],
            "train_recon_loss": train_metrics["recon"],
            "train_return_loss": train_metrics["return"],
            "train_direction_loss": train_metrics["direction"],
            "val_weighted_recon_mse": float(val_summary["weighted_recon_mse"]),
            "val_return_mae": float(val_summary["return_mae"]),
            "val_direction_accuracy": float(val_summary["direction_accuracy"]),
            "val_rankic_macro": val_rankic_macro,
            "val_rankic_weighted": val_rankic_weighted,
            "val_s1_used_codes": int(val_summary["s1_used_codes"]),
            "val_s2_used_codes": int(val_summary["s2_used_codes"]),
        }
        train_log.append(row)
        print(
            f"epoch={epoch:03d} temp={temperature:.3f} train_recon={row['train_recon_loss']:.6f} "
            f"train_return={row['train_return_loss']:.6f} val_recon={row['val_weighted_recon_mse']:.6f} "
            f"val_ret_mae={row['val_return_mae']:.6f} val_dir_acc={row['val_direction_accuracy']:.4f} "
            f"val_rankic_macro={row['val_rankic_macro']:.6f} val_rankic_weighted={row['val_rankic_weighted']:.6f} "
            f"s1_used={row['val_s1_used_codes']} s2_used={row['val_s2_used_codes']}"
        )
        score = val_rankic_weighted - 0.05 * float(val_summary["weighted_recon_mse"])
        if np.isfinite(score) and score > best_val_score:
            best_val_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_summary, val_rankic, val_usage = evaluate(model, val_loader, "val", device, args)
    test_summary, test_rankic, test_usage = evaluate(model, test_loader, "test", device, args)
    summary = pd.DataFrame([val_summary, test_summary])
    rankic = pd.concat([val_rankic.assign(split="val"), test_rankic.assign(split="test")], ignore_index=True)
    usage = pd.concat([val_usage, test_usage], ignore_index=True)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    models_dir = PROJECT_ROOT / "results" / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic_by_date.csv"
    usage_path = metrics_dir / f"{prefix}_token_usage.csv"
    log_path = metrics_dir / f"{prefix}_train_log.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    model_path = models_dir / f"{prefix}.pt"
    summary.to_csv(summary_path, index=False)
    rankic.to_csv(rankic_path, index=False)
    usage.to_csv(usage_path, index=False)
    pd.DataFrame(train_log).to_csv(log_path, index=False)
    torch.save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "feature_columns": FEATURE_COLUMNS,
            "parameter_count": parameter_count,
            "best_epoch": best_epoch,
            "best_val_score": best_val_score,
        },
        model_path,
    )
    write_report(report_path, args, summary, parameter_count, best_epoch)
    print(f"wrote {summary_path}")
    print(f"wrote {rankic_path}")
    print(f"wrote {usage_path}")
    print(f"wrote {log_path}")
    print(f"wrote {report_path}")
    print(f"wrote {model_path}")


if __name__ == "__main__":
    main()

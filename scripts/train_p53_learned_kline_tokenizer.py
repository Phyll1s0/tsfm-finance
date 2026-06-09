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


FEATURE_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


@dataclass(frozen=True)
class WindowSample:
    symbol: str
    start_idx: int
    origin_date: str
    split: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P53 learned K-line tokenizer: lightweight two-level Gumbel tokenizer for Kronos-style token LM."
    )
    parser.add_argument("--ohlcv-data", default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"))
    parser.add_argument("--sample-size", default="300")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--prediction-length", type=int, default=30)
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
    parser.add_argument("--temperature-start", type=float, default=1.0)
    parser.add_argument("--temperature-end", type=float, default=0.35)
    parser.add_argument("--max-train-samples", type=int, default=80000)
    parser.add_argument("--max-val-samples", type=int, default=20000)
    parser.add_argument("--max-test-samples", type=int, default=20000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--output-prefix", default="p53_learned_kline_tokenizer")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_sample_size(value: str, eligible_count: int) -> int:
    value = str(value).strip().lower()
    if value in {"all", "full"}:
        return eligible_count
    size = int(value)
    if size <= 0:
        raise ValueError(f"sample-size must be positive: {value}")
    return min(size, eligible_count)


def load_ohlcv(path: Path, args: argparse.Namespace) -> pd.DataFrame:
    required = ["symbol", "date", "open", "high", "low", "close", "volume"]
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=500_000):
        missing = set(required) - set(chunk.columns)
        if missing:
            raise ValueError(f"OHLCV file is missing columns: {sorted(missing)}")
        chunk = chunk.copy()
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= pd.Timestamp(args.start_date)]
        if not chunk.empty:
            parts.append(chunk[required])
    if not parts:
        raise ValueError("no OHLCV rows after start-date filter")
    data = pd.concat(parts, ignore_index=True)
    for column in ["open", "high", "low", "close", "volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=required)
    counts = data.groupby("symbol")["date"].count()
    eligible = counts[counts >= args.min_history_days].index.sort_values().to_numpy()
    if len(eligible) == 0:
        raise ValueError("no symbols satisfy min-history-days")
    rng = np.random.default_rng(args.seed)
    rng.shuffle(eligible)
    selected = set(eligible[: parse_sample_size(args.sample_size, len(eligible))])
    data = data[data["symbol"].isin(selected)].copy()
    data["amount"] = data["volume"] * data[["open", "high", "low", "close"]].mean(axis=1)
    return data.sort_values(["symbol", "date"]).reset_index(drop=True)


class TokenizerWindowDataset(Dataset):
    def __init__(self, data: pd.DataFrame, split: str, args: argparse.Namespace) -> None:
        self.split = split
        self.context_length = int(args.context_length)
        self.prediction_length = int(args.prediction_length)
        self.window_length = self.context_length + self.prediction_length + 1
        self.clip = float(args.clip)
        self.train_end = pd.Timestamp(args.train_end)
        self.val_end = pd.Timestamp(args.val_end)
        self.frames: dict[str, pd.DataFrame] = {}
        self.samples: list[WindowSample] = []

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
                    self.samples.append(WindowSample(str(symbol), start_idx, str(origin_date.date()), sample_split))

        cap = {
            "train": int(args.max_train_samples),
            "val": int(args.max_val_samples),
            "test": int(args.max_test_samples),
        }.get(split, 0)
        if cap > 0 and len(self.samples) > cap:
            rng = random.Random(args.seed + {"train": 11, "val": 12, "test": 13}[split])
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
        return {
            "x": torch.from_numpy(x),
            "origin_date": sample.origin_date,
            "symbol": sample.symbol,
        }


class LearnedKlineTokenizer(nn.Module):
    def __init__(self, input_dim: int, s1_vocab_size: int, s2_vocab_size: int, d_model: int, dropout: float) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d-model must be even so s1/s2 embeddings can be concatenated")
        self.s1_vocab_size = int(s1_vocab_size)
        self.s2_vocab_size = int(s2_vocab_size)
        self.d_model = int(d_model)
        half = d_model // 2
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.s1_head = nn.Linear(d_model, s1_vocab_size)
        self.s2_head = nn.Sequential(
            nn.Linear(d_model + half, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, s2_vocab_size),
        )
        self.s1_embedding = nn.Parameter(torch.randn(s1_vocab_size, half) * 0.02)
        self.s2_embedding = nn.Parameter(torch.randn(s2_vocab_size, half) * 0.02)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, input_dim),
        )

    @staticmethod
    def _hard_one_hot(logits: torch.Tensor) -> torch.Tensor:
        ids = logits.argmax(dim=-1)
        return F.one_hot(ids, num_classes=logits.shape[-1]).to(dtype=logits.dtype)

    def forward(self, x: torch.Tensor, temperature: float, hard: bool = True) -> dict[str, torch.Tensor]:
        hidden = self.encoder(x)
        s1_logits = self.s1_head(hidden)
        if self.training:
            s1_soft = F.gumbel_softmax(s1_logits, tau=temperature, hard=hard, dim=-1)
        else:
            s1_soft = self._hard_one_hot(s1_logits)
        s1_z = s1_soft @ self.s1_embedding
        s2_logits = self.s2_head(torch.cat([hidden, s1_z], dim=-1))
        if self.training:
            s2_soft = F.gumbel_softmax(s2_logits, tau=temperature, hard=hard, dim=-1)
        else:
            s2_soft = self._hard_one_hot(s2_logits)
        s2_z = s2_soft @ self.s2_embedding
        recon = self.decoder(torch.cat([s1_z, s2_z], dim=-1))
        return {
            "recon": recon,
            "s1_logits": s1_logits,
            "s2_logits": s2_logits,
            "s1_ids": s1_logits.argmax(dim=-1),
            "s2_ids": s2_logits.argmax(dim=-1),
        }


def make_loader(dataset: Dataset, args: argparse.Namespace, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def feature_weights(device: torch.device) -> torch.Tensor:
    weights = torch.tensor([1.0, 1.0, 1.0, 2.0, 0.5, 0.5], device=device)
    return weights / weights.mean()


def weighted_reconstruction_loss(recon: torch.Tensor, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return ((recon - x).pow(2) * weights.view(1, 1, -1)).mean()


def normalized_kl_to_uniform(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits.float(), dim=-1).mean(dim=(0, 1)).clamp_min(1e-8)
    vocab_size = probs.numel()
    kl = (probs * (probs.log() - math.log(1.0 / vocab_size))).sum()
    return kl / math.log(vocab_size)


def temperature_for_epoch(args: argparse.Namespace, epoch: int) -> float:
    if args.epochs <= 1:
        return float(args.temperature_end)
    progress = (epoch - 1) / (args.epochs - 1)
    return float(args.temperature_start * (args.temperature_end / args.temperature_start) ** progress)


def train_one_epoch(
    model: LearnedKlineTokenizer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
    scaler: torch.amp.GradScaler | None,
    temperature: float,
) -> dict[str, float]:
    model.train()
    weights = feature_weights(device)
    losses: list[float] = []
    recon_losses: list[float] = []
    balance_losses: list[float] = []
    for batch in loader:
        x = batch["x"].to(device)
        optimizer.zero_grad(set_to_none=True)
        autocast = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if scaler is not None else contextlib.nullcontext()
        with autocast:
            out = model(x, temperature=temperature, hard=True)
            recon_loss = weighted_reconstruction_loss(out["recon"], x, weights)
            balance_loss = normalized_kl_to_uniform(out["s1_logits"]) + normalized_kl_to_uniform(out["s2_logits"])
            loss = recon_loss + float(args.balance_weight) * balance_loss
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
        losses.append(float(loss.detach().cpu()))
        recon_losses.append(float(recon_loss.detach().cpu()))
        balance_losses.append(float(balance_loss.detach().cpu()))
    return {
        "loss": float(np.mean(losses)),
        "recon_loss": float(np.mean(recon_losses)),
        "balance_loss": float(np.mean(balance_losses)),
    }


@torch.no_grad()
def evaluate(
    model: LearnedKlineTokenizer,
    loader: DataLoader,
    split: str,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    model.eval()
    weights = feature_weights(device)
    recon_losses: list[float] = []
    mse_losses: list[float] = []
    close_mses: list[float] = []
    s1_counts = torch.zeros(args.s1_vocab_size, dtype=torch.long)
    s2_counts = torch.zeros(args.s2_vocab_size, dtype=torch.long)
    sample_count = 0
    token_count = 0
    for batch in loader:
        x = batch["x"].to(device)
        out = model(x, temperature=float(args.temperature_end), hard=True)
        recon = out["recon"]
        recon_losses.append(float(weighted_reconstruction_loss(recon, x, weights).cpu()))
        mse_losses.append(float((recon - x).pow(2).mean().cpu()))
        close_mses.append(float((recon[:, :, 3] - x[:, :, 3]).pow(2).mean().cpu()))
        s1_counts += torch.bincount(out["s1_ids"].reshape(-1).cpu(), minlength=args.s1_vocab_size)
        s2_counts += torch.bincount(out["s2_ids"].reshape(-1).cpu(), minlength=args.s2_vocab_size)
        sample_count += int(x.shape[0])
        token_count += int(x.shape[0] * x.shape[1])

    s1_prob = (s1_counts.float() / s1_counts.sum().clamp_min(1)).clamp_min(1e-12)
    s2_prob = (s2_counts.float() / s2_counts.sum().clamp_min(1)).clamp_min(1e-12)
    s1_entropy = float(-(s1_prob * s1_prob.log()).sum())
    s2_entropy = float(-(s2_prob * s2_prob.log()).sum())
    s1_perplexity = float(math.exp(s1_entropy))
    s2_perplexity = float(math.exp(s2_entropy))
    s1_usage = int((s1_counts > 0).sum())
    s2_usage = int((s2_counts > 0).sum())
    summary = {
        "split": split,
        "weighted_recon_mse": float(np.mean(recon_losses)),
        "plain_recon_mse": float(np.mean(mse_losses)),
        "close_recon_mse": float(np.mean(close_mses)),
        "s1_entropy": s1_entropy,
        "s1_perplexity": s1_perplexity,
        "s1_used_codes": s1_usage,
        "s1_vocab_size": int(args.s1_vocab_size),
        "s2_entropy": s2_entropy,
        "s2_perplexity": s2_perplexity,
        "s2_used_codes": s2_usage,
        "s2_vocab_size": int(args.s2_vocab_size),
        "sample_count": sample_count,
        "token_count": token_count,
    }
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
    return summary, pd.DataFrame(usage_rows)


def write_report(path: Path, args: argparse.Namespace, summary: pd.DataFrame, parameter_count: int, best_epoch: int) -> None:
    lines = [
        "# P53 Learned K-line Tokenizer",
        "",
        "P53 tests whether P52 is bottlenecked by deterministic hand-made K-line tokens. It trains a small two-level Gumbel tokenizer to reconstruct past-only-normalized OHLCV windows, then audits token usage before retraining the P52 language model.",
        "",
        f"- context_length: {args.context_length}",
        f"- prediction_length: {args.prediction_length}",
        f"- s1_vocab_size: {args.s1_vocab_size}",
        f"- s2_vocab_size: {args.s2_vocab_size}",
        f"- d_model: {args.d_model}",
        f"- balance_weight: {args.balance_weight}",
        f"- parameters: {parameter_count}",
        f"- best_epoch: {best_epoch}",
        "",
        "| split | weighted recon MSE | close MSE | s1 ppl | s1 used | s2 ppl | s2 used | samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            "| {split} | {weighted_recon_mse:.6f} | {close_recon_mse:.6f} | {s1_perplexity:.2f} | {s1_used_codes}/{s1_vocab_size} | {s2_perplexity:.2f} | {s2_used_codes}/{s2_vocab_size} | {sample_count} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Decision rule:",
            "- If reconstruction is stable and both token levels avoid collapse, use learned tokens to retrain the P52 causal LM under the same all-A 300 protocol.",
            "- If usage collapses, prioritize official Kronos tokenizer adaptation or stronger balance/sequence-aware tokenizer training before larger LM training.",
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
    train_dataset = TokenizerWindowDataset(data, "train", args)
    val_dataset = TokenizerWindowDataset(data, "val", args)
    test_dataset = TokenizerWindowDataset(data, "test", args)
    train_loader = make_loader(train_dataset, args, shuffle=True, device=device)
    val_loader = make_loader(val_dataset, args, shuffle=False, device=device)
    test_loader = make_loader(test_dataset, args, shuffle=False, device=device)

    model = LearnedKlineTokenizer(
        input_dim=len(FEATURE_COLUMNS),
        s1_vocab_size=args.s1_vocab_size,
        s2_vocab_size=args.s2_vocab_size,
        d_model=args.d_model,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"device={device} amp={amp_enabled} symbols={data['symbol'].nunique()} "
        f"train_samples={len(train_dataset)} val_samples={len(val_dataset)} test_samples={len(test_dataset)} "
        f"parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_recon = float("inf")
    best_epoch = 0
    train_log: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        temperature = temperature_for_epoch(args, epoch)
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, args, scaler, temperature)
        val_summary, _ = evaluate(model, val_loader, "val", device, args)
        row = {
            "epoch": int(epoch),
            "temperature": float(temperature),
            "train_loss": train_metrics["loss"],
            "train_recon_loss": train_metrics["recon_loss"],
            "train_balance_loss": train_metrics["balance_loss"],
            "val_weighted_recon_mse": float(val_summary["weighted_recon_mse"]),
            "val_close_recon_mse": float(val_summary["close_recon_mse"]),
            "val_s1_used_codes": int(val_summary["s1_used_codes"]),
            "val_s2_used_codes": int(val_summary["s2_used_codes"]),
        }
        train_log.append(row)
        print(
            f"epoch={epoch:03d} temp={temperature:.3f} train_recon={row['train_recon_loss']:.6f} "
            f"val_recon={row['val_weighted_recon_mse']:.6f} close_mse={row['val_close_recon_mse']:.6f} "
            f"s1_used={row['val_s1_used_codes']} s2_used={row['val_s2_used_codes']}"
        )
        if float(val_summary["weighted_recon_mse"]) < best_val_recon:
            best_val_recon = float(val_summary["weighted_recon_mse"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_summary, val_usage = evaluate(model, val_loader, "val", device, args)
    test_summary, test_usage = evaluate(model, test_loader, "test", device, args)
    summary = pd.DataFrame([val_summary, test_summary])
    usage = pd.concat([val_usage, test_usage], ignore_index=True)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    models_dir = PROJECT_ROOT / "results" / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    usage_path = metrics_dir / f"{prefix}_token_usage.csv"
    log_path = metrics_dir / f"{prefix}_train_log.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    model_path = models_dir / f"{prefix}.pt"
    summary.to_csv(summary_path, index=False)
    usage.to_csv(usage_path, index=False)
    pd.DataFrame(train_log).to_csv(log_path, index=False)
    torch.save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "feature_columns": FEATURE_COLUMNS,
            "parameter_count": parameter_count,
            "best_epoch": best_epoch,
            "best_val_recon": best_val_recon,
        },
        model_path,
    )
    write_report(report_path, args, summary, parameter_count, best_epoch)
    print(f"wrote {summary_path}")
    print(f"wrote {usage_path}")
    print(f"wrote {log_path}")
    print(f"wrote {report_path}")
    print(f"wrote {model_path}")


if __name__ == "__main__":
    main()

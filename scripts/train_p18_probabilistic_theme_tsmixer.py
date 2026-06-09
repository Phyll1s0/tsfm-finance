from __future__ import annotations

import argparse
import copy
import contextlib
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch import nn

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
from train_p16_theme_conditioned_tsmixer import (  # noqa: E402
    MultiHorizonThemeSequenceDataset,
    add_training_targets,
    attach_theme_buckets,
    direction_rows,
    load_manifest,
    make_date_loader,
    mean_rank_ic,
    normalize_features,
    set_seed,
    summarize_by_horizon,
)
from tsfm_finance.data.features import finlite_feature_columns  # noqa: E402
from tsfm_finance.models.finlite import TSMixerBlock  # noqa: E402


CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = {0: "bottom", 1: "middle", 2: "top"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P18 Chronos-style return-bin auxiliary head for P16 theme residual TSMixer."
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
    parser.add_argument("--top-fraction", type=float, default=1.0 / 3.0)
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
    parser.add_argument("--bin-ce-weight", type=float, default=0.03)
    parser.add_argument("--prob-score-weight", type=float, default=0.25)
    parser.add_argument("--residual-shrinkage", type=float, default=0.35)
    parser.add_argument("--residual-penalty", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=16)
    parser.add_argument("--clip-features", type=float, default=8.0)
    parser.add_argument("--batch-mode", choices=["random", "date"], default="date")
    parser.add_argument("--date-batch-count", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-name", default="p18_probabilistic_theme_tsmixer")
    parser.add_argument(
        "--selection-metric",
        choices=["val_mae", "val_rank_ic", "val_prob_rank_ic", "val_joint_rank_ic"],
        default="val_joint_rank_ic",
    )
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args()


def add_return_bins(data: pd.DataFrame, horizons: list[int], top_fraction: float) -> pd.DataFrame:
    if not 0 < top_fraction < 0.5:
        raise ValueError("--top-fraction must be in (0, 0.5)")
    out = data.copy()
    for horizon in horizons:
        target_col = f"target_return_{horizon}"
        rank_pct = out.groupby("date")[target_col].rank(pct=True, method="average")
        out[f"return_bin_{horizon}"] = np.select(
            [rank_pct <= top_fraction, rank_pct >= 1.0 - top_fraction],
            [0, 2],
            default=1,
        )
        out.loc[rank_pct.isna(), f"return_bin_{horizon}"] = np.nan
    return out


class ProbabilisticMultiHorizonDataset(MultiHorizonThemeSequenceDataset):
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = super().__getitem__(idx)
        _, target_idx, horizon, _ = self._samples[idx]
        item["target_bin"] = torch.tensor(
            int(self._data.at[target_idx, f"return_bin_{horizon}"]),
            dtype=torch.long,
        )
        return item


class ProbabilisticThemeResidualTSMixer(nn.Module):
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
        self.bin_head = nn.Sequential(
            nn.LayerNorm(head_hidden + d_model),
            nn.Linear(head_hidden + d_model, max(16, head_hidden // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, head_hidden // 2), len(CLASS_LABELS)),
        )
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
        bin_condition = torch.cat([hidden, horizon_condition], dim=-1)
        return {
            "return": base_return + residual,
            "base_return": base_return,
            "residual_return": residual,
            "residual_gate": residual_gate,
            "direction_logit": self.direction_head(hidden).squeeze(-1),
            "volatility": self.volatility_head(hidden).squeeze(-1),
            "bin_logits": self.bin_head(bin_condition),
        }


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    top_true = (y_true == 2).astype(float)
    top_prob = probs[:, 2]
    eps = 1e-12
    ce = -np.log(np.clip(probs[np.arange(len(y_true)), y_true.astype(int)], eps, 1.0)).mean()
    return {
        "bin_cross_entropy": float(ce),
        "bin_accuracy": float((pred == y_true).mean()),
        "top_brier": float(np.mean((top_prob - top_true) ** 2)),
        "mean_p_top": float(np.mean(top_prob)),
    }


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    direction_weight: float,
    volatility_weight: float,
    rank_weight: float,
    rank_margin: float,
    rank_temperature: float,
    residual_penalty: float,
    bin_ce_weight: float,
    grad_clip: float,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None,
) -> float:
    model.train()
    return_loss = nn.HuberLoss()
    direction_loss = nn.BCEWithLogitsLoss()
    volatility_loss = nn.L1Loss()
    bin_loss = nn.CrossEntropyLoss()
    losses: list[float] = []
    for batch in loader:
        x = batch["x"].to(device)
        theme_id = batch["theme_id"].to(device)
        horizon_id = batch["horizon_id"].to(device)
        y_return = batch["target_return"].to(device)
        y_direction = batch["target_direction"].to(device)
        y_volatility = batch["target_volatility"].to(device)
        y_bin = batch["target_bin"].to(device)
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
            if bin_ce_weight:
                loss = loss + bin_ce_weight * bin_loss(output["bin_logits"], y_bin)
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
def predict(model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    keys = [
        "pred_return",
        "pred_base_return",
        "pred_residual_return",
        "pred_residual_gate",
        "pred_direction_prob",
        "pred_volatility",
        "pred_bin_score",
        "pred_bin_confidence_score",
        "p_bottom",
        "p_middle",
        "p_top",
        "pred_bin_label",
        "true_return",
        "raw_true_return",
        "true_direction",
        "true_volatility",
        "target_bin",
        "horizon",
    ]
    out: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    for batch in loader:
        x = batch["x"].to(device)
        theme_id = batch["theme_id"].to(device)
        horizon_id = batch["horizon_id"].to(device)
        output = model(x, theme_id, horizon_id)
        probs = torch.softmax(output["bin_logits"], dim=-1)
        entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=1) / np.log(len(CLASS_LABELS))
        bin_score = probs[:, 2] - probs[:, 0]
        out["pred_return"].append(output["return"].detach().cpu().numpy())
        out["pred_base_return"].append(output["base_return"].detach().cpu().numpy())
        out["pred_residual_return"].append(output["residual_return"].detach().cpu().numpy())
        out["pred_residual_gate"].append(output["residual_gate"].detach().cpu().numpy())
        out["pred_direction_prob"].append(torch.sigmoid(output["direction_logit"]).detach().cpu().numpy())
        out["pred_volatility"].append(output["volatility"].detach().cpu().numpy())
        out["pred_bin_score"].append(bin_score.detach().cpu().numpy())
        out["pred_bin_confidence_score"].append((bin_score * (1.0 - entropy)).detach().cpu().numpy())
        out["p_bottom"].append(probs[:, 0].detach().cpu().numpy())
        out["p_middle"].append(probs[:, 1].detach().cpu().numpy())
        out["p_top"].append(probs[:, 2].detach().cpu().numpy())
        out["pred_bin_label"].append(probs.argmax(dim=1).detach().cpu().numpy())
        out["true_return"].append(batch["target_return"].numpy())
        out["raw_true_return"].append(batch["raw_target_return"].numpy())
        out["true_direction"].append(batch["target_direction"].numpy())
        out["true_volatility"].append(batch["target_volatility"].numpy())
        out["target_bin"].append(batch["target_bin"].numpy())
        out["horizon"].append(batch["horizon"].numpy())
    return {key: np.concatenate(values) for key, values in out.items()}


def selection_score(metric: str, val_mae: float, val_rank_ic: float, val_prob_rank_ic: float, prob_weight: float) -> float:
    if metric == "val_mae":
        return val_mae
    if metric == "val_rank_ic":
        return val_rank_ic
    if metric == "val_prob_rank_ic":
        return val_prob_rank_ic
    prob_weight = float(np.clip(prob_weight, 0.0, 1.0))
    return (1.0 - prob_weight) * val_rank_ic + prob_weight * val_prob_rank_ic


def p18_direction_rows(
    dataset: ProbabilisticMultiHorizonDataset,
    model_name: str,
    pred: dict[str, np.ndarray],
    prob_score_key: str,
) -> list[dict]:
    rows = direction_rows(
        dataset,
        model_name,
        pred["true_return"],
        pred["pred_return"],
        extra={
            "pred_base_return": pred["pred_base_return"],
            "pred_residual_return": pred["pred_residual_return"],
            "pred_residual_gate": pred["pred_residual_gate"],
            "pred_direction_prob": pred["pred_direction_prob"],
            "pred_volatility": pred["pred_volatility"],
            "target_bin": pred["target_bin"],
            "pred_bin_label": pred["pred_bin_label"],
            "p_bottom": pred["p_bottom"],
            "p_middle": pred["p_middle"],
            "p_top": pred["p_top"],
            "pred_bin_score": pred["pred_bin_score"],
            "pred_bin_confidence_score": pred["pred_bin_confidence_score"],
        },
    )
    prob_rows = direction_rows(
        dataset,
        f"{model_name}_{prob_score_key}",
        pred["true_return"],
        pred[prob_score_key],
        extra={
            "target_bin": pred["target_bin"],
            "pred_bin_label": pred["pred_bin_label"],
            "p_bottom": pred["p_bottom"],
            "p_middle": pred["p_middle"],
            "p_top": pred["p_top"],
        },
    )
    return rows + prob_rows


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

    horizons = [int(item) for item in args.horizons]
    data = add_return_bins(data, horizons, args.top_fraction)
    required = ["symbol", "date", "split", "theme_bucket", *feature_cols]
    for horizon in horizons:
        required.extend(
            [
                f"target_return_{horizon}",
                f"target_direction_{horizon}",
                f"target_realized_vol_{horizon}",
                f"return_bin_{horizon}",
            ]
        )
    data = data.dropna(subset=required).reset_index(drop=True)
    data = add_training_targets(data, horizons, args.target_transform)
    data = normalize_features(data, feature_cols, args.clip_features)

    horizon_to_id = {horizon: idx for idx, horizon in enumerate(horizons)}
    themes = sorted(data["theme_bucket"].astype(str).unique().tolist())
    theme_to_id = {theme: idx for idx, theme in enumerate(themes)}

    train_dataset = ProbabilisticMultiHorizonDataset(
        data, feature_cols, horizons, horizon_to_id, theme_to_id, "train", args.context_length
    )
    val_dataset = ProbabilisticMultiHorizonDataset(
        data, feature_cols, horizons, horizon_to_id, theme_to_id, "val", args.context_length
    )
    test_dataset = ProbabilisticMultiHorizonDataset(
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

    model = ProbabilisticThemeResidualTSMixer(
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
        f"horizons={horizons} parameters={parameter_count} bin_ce_weight={args.bin_ce_weight}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_mae = float("inf")
    best_val_rank_ic = float("-inf")
    best_val_prob_rank_ic = float("-inf")
    best_val_joint_rank_ic = float("-inf")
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
            args.direction_weight,
            args.volatility_weight,
            args.rank_weight,
            args.rank_margin,
            args.rank_temperature,
            args.residual_penalty,
            args.bin_ce_weight,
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
        val_prob_rank_ic = mean_rank_ic(
            val_dataset,
            val_pred["true_return"],
            val_pred["pred_bin_score"],
            val_pred["horizon"],
        )
        prob_weight = float(np.clip(args.prob_score_weight, 0.0, 1.0))
        val_joint_rank_ic = (1.0 - prob_weight) * val_rank_ic + prob_weight * val_prob_rank_ic
        cls = classification_metrics(val_pred["target_bin"], np.column_stack([val_pred["p_bottom"], val_pred["p_middle"], val_pred["p_top"]]))
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_rank_ic": val_rank_ic,
                "val_prob_rank_ic": val_prob_rank_ic,
                "val_joint_rank_ic": val_joint_rank_ic,
                "mean_abs_residual": float(np.mean(np.abs(val_pred["pred_residual_return"]))),
                "mean_residual_gate": float(np.mean(val_pred["pred_residual_gate"])),
                **cls,
            }
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} val_mae={val_mae:.6f} "
            f"val_rank_ic={val_rank_ic:.6f} val_prob_rank_ic={val_prob_rank_ic:.6f} "
            f"val_joint_rank_ic={val_joint_rank_ic:.6f} ce={cls['bin_cross_entropy']:.6f} "
            f"bin_acc={cls['bin_accuracy']:.4f} gate={np.mean(val_pred['pred_residual_gate']):.6f}"
        )
        current_selection_score = selection_score(
            args.selection_metric,
            val_mae,
            val_rank_ic,
            val_prob_rank_ic,
            args.prob_score_weight,
        )
        if is_better_metric("val_mae" if args.selection_metric == "val_mae" else "val_rank_ic", current_selection_score, best_selection_score):
            best_selection_score = current_selection_score
            best_val_mae = val_mae
            best_val_rank_ic = val_rank_ic
            best_val_prob_rank_ic = val_prob_rank_ic
            best_val_joint_rank_ic = val_joint_rank_ic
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
    for score_name, score_values in [
        (model_name, test_pred["pred_return"]),
        (f"{model_name}_pred_bin_score", test_pred["pred_bin_score"]),
        (f"{model_name}_pred_bin_confidence_score", test_pred["pred_bin_confidence_score"]),
    ]:
        for row in summarize_by_horizon("test", score_name, test_pred["true_return"], score_values, test_pred["horizon"]):
            cls = classification_metrics(
                test_pred["target_bin"],
                np.column_stack([test_pred["p_bottom"], test_pred["p_middle"], test_pred["p_top"]]),
            )
            row.update(
                {
                    "best_epoch": best_epoch,
                    "best_val_mae": best_val_mae,
                    "best_val_rank_ic": best_val_rank_ic,
                    "best_val_prob_rank_ic": best_val_prob_rank_ic,
                    "best_val_joint_rank_ic": best_val_joint_rank_ic,
                    "selection_metric": args.selection_metric,
                    "context_length": args.context_length,
                    "target_transform": args.target_transform,
                    "top_fraction": args.top_fraction,
                    "bin_ce_weight": args.bin_ce_weight,
                    "device": str(device),
                    "cuda_name": cuda_name(device),
                    "amp": amp_enabled,
                    "d_model": args.d_model,
                    "num_blocks": args.num_blocks,
                    "rank_weight": args.rank_weight,
                    "residual_shrinkage": args.residual_shrinkage,
                    "residual_penalty": args.residual_penalty,
                    "batch_mode": args.batch_mode,
                    **cls,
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
                    "best_val_prob_rank_ic": np.nan,
                    "best_val_joint_rank_ic": np.nan,
                    "selection_metric": args.selection_metric,
                    "context_length": args.context_length,
                    "target_transform": args.target_transform,
                    "top_fraction": args.top_fraction,
                    "bin_ce_weight": args.bin_ce_weight,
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

    direction_data = p18_direction_rows(test_dataset, model_name, test_pred, "pred_bin_score")
    direction_data.extend(p18_direction_rows(test_dataset, model_name, test_pred, "pred_bin_confidence_score"))
    direction_data.extend(direction_rows(test_dataset, "zero_return", test_pred["true_return"], zero_pred))
    direction_data.extend(direction_rows(test_dataset, "train_val_mean_return", test_pred["true_return"], mean_pred))

    prefix = args.output_prefix or f"p18_probabilistic_theme_tsmixer_ctx{args.context_length}_seed{args.seed}"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    models_dir = PROJECT_ROOT / "results" / "models"
    forecasts_dir = PROJECT_ROOT / "results" / "forecasts"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    forecasts_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(summary_rows).sort_values(["horizon", "mae"])
    directions = pd.DataFrame(direction_data).drop_duplicates(["symbol", "origin_date", "horizon", "model"], keep="first")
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
            "best_val_prob_rank_ic": best_val_prob_rank_ic,
            "best_val_joint_rank_ic": best_val_joint_rank_ic,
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

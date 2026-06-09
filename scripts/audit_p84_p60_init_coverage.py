from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.models.finlite import FinancialPatchTSTMoE


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "models"
    / "p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4_seed7.pt"
)
DEFAULT_REPORT = PROJECT_ROOT / "results" / "metrics" / "p84_p60_init_coverage_report.md"
DEFAULT_CSV = PROJECT_ROOT / "results" / "metrics" / "p84_p60_init_coverage_keys.csv"
DEFAULT_JSON = PROJECT_ROOT / "results" / "metrics" / "p84_p60_init_coverage_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit which P60 PatchTST checkpoint parameters initialize P84 PatchTST-MoE."
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--industry-labels", default=str(PROJECT_ROOT / "configs" / "a_share_industry_labels.csv"))
    parser.add_argument(
        "--condition-columns",
        nargs="+",
        default=["industry_l1", "industry_l2", "board_group", "volatility_regime", "liquidity_regime"],
    )
    parser.add_argument("--condition-embedding-dim", type=int, default=8)
    parser.add_argument("--moe-experts", type=int, default=6)
    parser.add_argument("--gate-temperature", type=float, default=1.0)
    parser.add_argument("--pooling", choices=["mean", "attention"], default="mean")
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--json", default=str(DEFAULT_JSON))
    return parser.parse_args()


def infer_board_group(symbol: str) -> str:
    symbol = str(symbol)
    code = symbol.split(".", 1)[0]
    suffix = symbol.split(".", 1)[1] if "." in symbol else ""
    if suffix in {"SS", "SH"}:
        if code.startswith("688"):
            return "sse_star"
        return "sse_main"
    if suffix == "SZ":
        if code.startswith(("300", "301")):
            return "sz_chinext"
        if code.startswith(("002", "003")):
            return "sz_sme"
        return "sz_main"
    if suffix == "BJ":
        return "bse"
    return "other"


def condition_cardinalities(label_path: Path, condition_columns: list[str]) -> dict[str, int]:
    labels = pd.read_csv(label_path) if label_path.exists() else pd.DataFrame()
    out: dict[str, int] = {}
    for column in condition_columns:
        if column in {"volatility_regime", "liquidity_regime", "trend_regime"}:
            out[column] = 3
        elif column == "board_group":
            if "symbol" in labels.columns:
                out[column] = int(labels["symbol"].map(infer_board_group).nunique())
            else:
                out[column] = 5
        elif column in labels.columns:
            out[column] = int(labels[column].fillna("unknown").astype(str).nunique())
        else:
            out[column] = 1
        out[column] = max(out[column], 1)
    return out


def tensor_param_count(state: dict[str, torch.Tensor]) -> int:
    return int(sum(int(value.numel()) for value in state.values() if hasattr(value, "numel")))


def key_family(key: str) -> str:
    if key.startswith(("input_norm", "patch_projection", "position_embedding", "channel_embedding", "encoder", "output_norm", "shared_head")):
        return "shared_patchtst_backbone"
    if key.startswith(("return_head", "direction_head", "volatility_head")):
        return "p60_single_heads"
    if key.startswith(("return_experts", "direction_experts", "volatility_experts", "gate", "condition_embeddings")):
        return "p84_moe_new"
    if key.startswith(("bin_head", "quantile_head")):
        return "auxiliary_heads"
    return "other"


def load_checkpoint(path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    return checkpoint if isinstance(checkpoint, dict) else {}, state


def build_p84_model(checkpoint: dict, args: argparse.Namespace, cardinalities: dict[str, int]) -> FinancialPatchTSTMoE:
    ckpt_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    feature_columns = checkpoint.get("feature_columns", []) if isinstance(checkpoint, dict) else []
    horizons = checkpoint.get("horizons", []) if isinstance(checkpoint, dict) else []
    input_dim = len(feature_columns) or int(ckpt_args.get("input_dim", 62))
    horizon_count = len(horizons) or 3
    return FinancialPatchTSTMoE(
        input_dim=input_dim,
        context_length=int(ckpt_args.get("context_length", 60)),
        horizon_count=horizon_count,
        patch_length=int(ckpt_args.get("patch_length", 15)),
        patch_stride=int(ckpt_args.get("patch_stride", 15)),
        d_model=int(ckpt_args.get("d_model", 16)),
        num_layers=int(ckpt_args.get("num_layers", 1)),
        num_heads=int(ckpt_args.get("num_heads", 4)),
        dropout=float(ckpt_args.get("dropout", 0.1)),
        head_hidden=int(ckpt_args.get("head_hidden", 64)),
        expert_count=int(args.moe_experts),
        gate_temperature=float(args.gate_temperature),
        pooling=str(args.pooling),
        condition_cardinalities=[cardinalities[column] for column in args.condition_columns],
        condition_embedding_dim=int(args.condition_embedding_dim),
        return_bins=int(ckpt_args.get("return_bins", 0)),
        quantile_count=len(ckpt_args.get("quantiles", []) or []),
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nan"
        return f"{value:.6f}"
    return str(value)


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    if not rows:
        return "pending"
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint, p60_state = load_checkpoint(checkpoint_path)
    cardinalities = condition_cardinalities(Path(args.industry_labels), args.condition_columns)
    model = build_p84_model(checkpoint, args, cardinalities)
    p84_state = model.state_dict()

    key_rows: list[dict[str, object]] = []
    matched_keys: list[str] = []
    for key, value in p60_state.items():
        p84_value = p84_state.get(key)
        p60_shape = tuple(value.shape) if hasattr(value, "shape") else ()
        p84_shape = tuple(p84_value.shape) if p84_value is not None and hasattr(p84_value, "shape") else ()
        status = "matched_loaded" if p84_value is not None and p60_shape == p84_shape else "not_loaded"
        if status == "matched_loaded":
            matched_keys.append(key)
        key_rows.append(
            {
                "key": key,
                "family": key_family(key),
                "status": status,
                "p60_shape": str(p60_shape),
                "p84_shape": str(p84_shape) if p84_shape else "missing",
                "param_count": int(value.numel()) if hasattr(value, "numel") else 0,
            }
        )
    for key, value in p84_state.items():
        if key in p60_state:
            continue
        key_rows.append(
            {
                "key": key,
                "family": key_family(key),
                "status": "p84_new",
                "p60_shape": "missing",
                "p84_shape": str(tuple(value.shape)) if hasattr(value, "shape") else "",
                "param_count": int(value.numel()) if hasattr(value, "numel") else 0,
            }
        )

    load_result = model.load_state_dict(p60_state, strict=False)
    loaded_param_count = sum(int(p60_state[key].numel()) for key in matched_keys)
    p60_param_count = tensor_param_count(p60_state)
    p84_param_count = sum(int(value.numel()) for value in p84_state.values())
    backbone_rows: list[dict[str, object]] = []
    by_family: dict[str, dict[str, int]] = {}
    for row in key_rows:
        family = str(row["family"])
        stats = by_family.setdefault(family, {"matched": 0, "not_loaded": 0, "new": 0, "params": 0})
        if row["status"] == "matched_loaded":
            stats["matched"] += 1
            stats["params"] += int(row["param_count"])
        elif row["status"] == "p84_new":
            stats["new"] += 1
        else:
            stats["not_loaded"] += 1
    for family, stats in sorted(by_family.items()):
        backbone_rows.append({"family": family, **stats})

    resolved_checkpoint = checkpoint_path.resolve()
    try:
        checkpoint_label = str(resolved_checkpoint.relative_to(PROJECT_ROOT))
    except ValueError:
        checkpoint_label = str(checkpoint_path)

    summary = {
        "checkpoint": checkpoint_label,
        "condition_columns": args.condition_columns,
        "condition_cardinalities": cardinalities,
        "p60_param_count": p60_param_count,
        "p84_param_count": p84_param_count,
        "matched_key_count": len(matched_keys),
        "p60_key_count": len(p60_state),
        "p84_key_count": len(p84_state),
        "loaded_param_count": loaded_param_count,
        "loaded_param_ratio_vs_p60": loaded_param_count / p60_param_count if p60_param_count else float("nan"),
        "loaded_param_ratio_vs_p84": loaded_param_count / p84_param_count if p84_param_count else float("nan"),
        "missing_key_count_after_load": len(load_result.missing_keys),
        "unexpected_key_count_after_load": len(load_result.unexpected_keys),
        "missing_key_preview": list(load_result.missing_keys)[:40],
        "unexpected_key_preview": list(load_result.unexpected_keys)[:40],
    }

    write_csv(Path(args.csv), key_rows)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# P84 P60 Checkpoint Initialization Coverage",
        "",
        "This audit verifies what is actually transferred when P84 PatchTST-MoE is initialized from the P60 PatchTST checkpoint with non-strict loading.",
        "",
        "## Summary",
        "",
        markdown_table(
            [
                {
                    "checkpoint": summary["checkpoint"],
                    "matched_keys": summary["matched_key_count"],
                    "p60_keys": summary["p60_key_count"],
                    "p84_keys": summary["p84_key_count"],
                    "loaded_params": summary["loaded_param_count"],
                    "ratio_vs_p60": summary["loaded_param_ratio_vs_p60"],
                    "ratio_vs_p84": summary["loaded_param_ratio_vs_p84"],
                }
            ],
            ["checkpoint", "matched_keys", "p60_keys", "p84_keys", "loaded_params", "ratio_vs_p60", "ratio_vs_p84"],
        ),
        "",
        "## Family Breakdown",
        "",
        markdown_table(backbone_rows, ["family", "matched", "not_loaded", "new", "params"]),
        "",
        "## Condition Setup",
        "",
        markdown_table(
            [{"condition": key, "cardinality": value} for key, value in cardinalities.items()],
            ["condition", "cardinality"],
        ),
        "",
        "## Interpretation",
        "",
        "- Matched keys are the parameters actually initialized from P60.",
        "- P60 single heads are expected not to load, because P84 replaces them with expert heads plus a gate.",
        "- P84-new keys are condition embeddings, gate layers and MoE expert heads that must be learned during P84 training.",
        "- A valid P84 claim should say P60 initializes the shared PatchTST representation, not the complete MoE.",
        "",
        f"Key-level CSV: `{Path(args.csv).relative_to(PROJECT_ROOT)}`",
        f"JSON summary: `{Path(args.json).relative_to(PROJECT_ROOT)}`",
        "",
    ]
    Path(args.report).write_text("\n".join(report_lines), encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    main()

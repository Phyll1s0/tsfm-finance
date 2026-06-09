from __future__ import annotations

import torch
from torch import nn


class TSMixerBlock(nn.Module):
    def __init__(
        self,
        context_length: int,
        d_model: int,
        time_hidden: int,
        feature_hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.time_norm = nn.LayerNorm(d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(context_length, time_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(time_hidden, context_length),
            nn.Dropout(dropout),
        )
        self.feature_norm = nn.LayerNorm(d_model)
        self.feature_mlp = nn.Sequential(
            nn.Linear(d_model, feature_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time_mixed = self.time_norm(x).transpose(1, 2)
        x = x + self.time_mlp(time_mixed).transpose(1, 2)
        x = x + self.feature_mlp(self.feature_norm(x))
        return x


class FinLiteTSMixer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        context_length: int,
        d_model: int = 64,
        num_blocks: int = 3,
        time_hidden: int | None = None,
        feature_hidden: int | None = None,
        dropout: float = 0.1,
        head_hidden: int = 64,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        time_hidden = time_hidden or context_length * 2
        feature_hidden = feature_hidden or d_model * 2

        self.input_projection = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                TSMixerBlock(
                    context_length=context_length,
                    d_model=d_model,
                    time_hidden=time_hidden,
                    feature_hidden=feature_hidden,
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
        self.return_head = nn.Linear(head_hidden, 1)
        self.direction_head = nn.Linear(head_hidden, 1)
        self.volatility_head = nn.Sequential(nn.Linear(head_hidden, 1), nn.Softplus())

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.input_projection(x)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x)
        pooled = torch.cat([x[:, -1, :], x.mean(dim=1)], dim=-1)
        hidden = self.shared_head(pooled)
        return {
            "return": self.return_head(hidden).squeeze(-1),
            "direction_logit": self.direction_head(hidden).squeeze(-1),
            "volatility": self.volatility_head(hidden).squeeze(-1),
        }


class FinancialPatchTransformer(nn.Module):
    """Patch-based time-series Transformer for financial OHLCV/K-line sequences."""

    def __init__(
        self,
        input_dim: int,
        context_length: int,
        horizon_count: int,
        patch_length: int = 5,
        patch_stride: int = 5,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        head_hidden: int = 128,
        return_bins: int = 0,
        quantile_count: int = 0,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if horizon_count <= 0:
            raise ValueError("horizon_count must be positive")
        if patch_length <= 0 or patch_stride <= 0:
            raise ValueError("patch_length and patch_stride must be positive")
        if patch_length > context_length:
            raise ValueError("patch_length cannot exceed context_length")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        dim_feedforward = dim_feedforward or d_model * 4
        self.context_length = int(context_length)
        self.patch_length = int(patch_length)
        self.patch_stride = int(patch_stride)
        self.horizon_count = int(horizon_count)
        self.return_bins = int(return_bins)
        self.quantile_count = int(quantile_count)
        self.num_patches = 1 + (context_length - patch_length) // patch_stride

        self.input_norm = nn.LayerNorm(input_dim)
        self.patch_projection = nn.Linear(input_dim * patch_length, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position_embedding = nn.Parameter(torch.zeros(1, self.num_patches + 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(d_model)
        pooled_dim = d_model * 2
        self.shared_head = nn.Sequential(
            nn.Linear(pooled_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.return_head = nn.Linear(head_hidden, horizon_count)
        self.direction_head = nn.Linear(head_hidden, horizon_count)
        self.volatility_head = nn.Sequential(nn.Linear(head_hidden, horizon_count), nn.Softplus())
        self.bin_head = nn.Linear(head_hidden, horizon_count * return_bins) if return_bins > 1 else None
        self.quantile_head = nn.Linear(head_hidden, horizon_count * quantile_count) if quantile_count > 0 else None

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, time, features]")
        x = self.input_norm(x)
        patches = x.unfold(dimension=1, size=self.patch_length, step=self.patch_stride)
        patches = patches.contiguous().flatten(start_dim=2)
        tokens = self.patch_projection(patches)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.position_embedding[:, : tokens.shape[1], :]
        encoded = self.output_norm(self.encoder(tokens))
        pooled = torch.cat([encoded[:, 0, :], encoded[:, 1:, :].mean(dim=1)], dim=-1)
        hidden = self.shared_head(pooled)
        output = {
            "return_path": self.return_head(hidden),
            "direction_logit_path": self.direction_head(hidden),
            "volatility_path": self.volatility_head(hidden),
        }
        if self.bin_head is not None:
            output["bin_logits_path"] = self.bin_head(hidden).view(
                hidden.shape[0],
                self.horizon_count,
                self.return_bins,
            )
        if self.quantile_head is not None:
            output["quantile_path"] = self.quantile_head(hidden).view(
                hidden.shape[0],
                self.horizon_count,
                self.quantile_count,
            )
        return output


class FinancialDLinear(nn.Module):
    """DLinear-style decomposition baseline for multi-horizon financial ranking."""

    def __init__(
        self,
        input_dim: int,
        context_length: int,
        horizon_count: int,
        decomposition_kernel: int = 25,
        head_hidden: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if horizon_count <= 0:
            raise ValueError("horizon_count must be positive")
        if decomposition_kernel <= 0:
            raise ValueError("decomposition_kernel must be positive")
        if decomposition_kernel % 2 == 0:
            decomposition_kernel += 1

        self.input_dim = int(input_dim)
        self.context_length = int(context_length)
        self.horizon_count = int(horizon_count)
        self.decomposition_kernel = int(min(decomposition_kernel, context_length if context_length % 2 else context_length - 1))
        self.input_norm = nn.LayerNorm(input_dim)
        self.avg_pool = nn.AvgPool1d(kernel_size=self.decomposition_kernel, stride=1)
        self.seasonal_linear = nn.Linear(context_length, horizon_count)
        self.trend_linear = nn.Linear(context_length, horizon_count)
        self.shared_head = nn.Sequential(
            nn.Linear(input_dim * horizon_count, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.return_head = nn.Linear(head_hidden, horizon_count)
        self.direction_head = nn.Linear(head_hidden, horizon_count)
        self.volatility_head = nn.Sequential(nn.Linear(head_hidden, horizon_count), nn.Softplus())

    def moving_average(self, x: torch.Tensor) -> torch.Tensor:
        pad = (self.decomposition_kernel - 1) // 2
        if pad > 0:
            front = x[:, :1, :].expand(-1, pad, -1)
            end = x[:, -1:, :].expand(-1, pad, -1)
            x = torch.cat([front, x, end], dim=1)
        return self.avg_pool(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, time, features]")
        x = self.input_norm(x)
        trend = self.moving_average(x)
        seasonal = x - trend
        seasonal_path = self.seasonal_linear(seasonal.transpose(1, 2))
        trend_path = self.trend_linear(trend.transpose(1, 2))
        features = (seasonal_path + trend_path).transpose(1, 2).flatten(start_dim=1)
        hidden = self.shared_head(features)
        return {
            "return_path": self.return_head(hidden),
            "direction_logit_path": self.direction_head(hidden),
            "volatility_path": self.volatility_head(hidden),
        }


class FinancialPatchTST(nn.Module):
    """PatchTST-style channel-independent Transformer baseline."""

    def __init__(
        self,
        input_dim: int,
        context_length: int,
        horizon_count: int,
        patch_length: int = 12,
        patch_stride: int = 6,
        d_model: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        head_hidden: int = 128,
        return_bins: int = 0,
        quantile_count: int = 0,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if horizon_count <= 0:
            raise ValueError("horizon_count must be positive")
        if patch_length <= 0 or patch_stride <= 0:
            raise ValueError("patch_length and patch_stride must be positive")
        if patch_length > context_length:
            raise ValueError("patch_length cannot exceed context_length")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        dim_feedforward = dim_feedforward or d_model * 4
        self.input_dim = int(input_dim)
        self.context_length = int(context_length)
        self.horizon_count = int(horizon_count)
        self.patch_length = int(patch_length)
        self.patch_stride = int(patch_stride)
        self.return_bins = int(return_bins)
        self.quantile_count = int(quantile_count)
        self.num_patches = 1 + (context_length - patch_length) // patch_stride

        self.input_norm = nn.LayerNorm(input_dim)
        self.patch_projection = nn.Linear(patch_length, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, 1, self.num_patches, d_model))
        self.channel_embedding = nn.Parameter(torch.zeros(1, input_dim, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(d_model)
        pooled_dim = input_dim * d_model
        self.shared_head = nn.Sequential(
            nn.Linear(pooled_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.return_head = nn.Linear(head_hidden, horizon_count)
        self.direction_head = nn.Linear(head_hidden, horizon_count)
        self.volatility_head = nn.Sequential(nn.Linear(head_hidden, horizon_count), nn.Softplus())
        self.bin_head = nn.Linear(head_hidden, horizon_count * return_bins) if return_bins > 1 else None
        self.quantile_head = nn.Linear(head_hidden, horizon_count * quantile_count) if quantile_count > 0 else None

        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.channel_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, time, features]")
        batch_size = x.shape[0]
        x = self.input_norm(x).transpose(1, 2)
        patches = x.unfold(dimension=2, size=self.patch_length, step=self.patch_stride)
        tokens = self.patch_projection(patches)
        tokens = tokens + self.position_embedding[:, :, : tokens.shape[2], :] + self.channel_embedding
        tokens = tokens.reshape(batch_size * self.input_dim, self.num_patches, -1)
        encoded = self.output_norm(self.encoder(tokens))
        channel_summary = encoded.mean(dim=1).reshape(batch_size, self.input_dim, -1)
        hidden = self.shared_head(channel_summary.flatten(start_dim=1))
        output = {
            "return_path": self.return_head(hidden),
            "direction_logit_path": self.direction_head(hidden),
            "volatility_path": self.volatility_head(hidden),
        }
        if self.bin_head is not None:
            output["bin_logits_path"] = self.bin_head(hidden).view(
                hidden.shape[0],
                self.horizon_count,
                self.return_bins,
            )
        if self.quantile_head is not None:
            output["quantile_path"] = self.quantile_head(hidden).view(
                hidden.shape[0],
                self.horizon_count,
                self.quantile_count,
            )
        return output


class PatchAttentionPool(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(encoded), dim=1)
        return (encoded * weights).sum(dim=1)


class FinancialPatchTSTMoE(nn.Module):
    """PatchTST backbone with a soft mixture of horizon experts.

    This keeps the final model on the TSFM/Transformer path while importing the
    earlier MoE idea: a shared PatchTST encoder learns common K-line structure,
    then a light gate routes each sample to multiple return experts.
    """

    def __init__(
        self,
        input_dim: int,
        context_length: int,
        horizon_count: int,
        patch_length: int = 12,
        patch_stride: int = 6,
        d_model: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        head_hidden: int = 128,
        expert_count: int = 4,
        gate_temperature: float = 1.0,
        pooling: str = "mean",
        condition_cardinalities: list[int] | None = None,
        condition_embedding_dim: int = 8,
        condition_adapter_hidden: int = 0,
        condition_adapter_scale: float = 0.0,
        return_bins: int = 0,
        quantile_count: int = 0,
        horizon_specific_gate: bool = False,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if horizon_count <= 0:
            raise ValueError("horizon_count must be positive")
        if patch_length <= 0 or patch_stride <= 0:
            raise ValueError("patch_length and patch_stride must be positive")
        if patch_length > context_length:
            raise ValueError("patch_length cannot exceed context_length")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if expert_count <= 1:
            raise ValueError("expert_count must be greater than 1")
        if pooling not in {"mean", "attention"}:
            raise ValueError("pooling must be 'mean' or 'attention'")

        dim_feedforward = dim_feedforward or d_model * 4
        condition_cardinalities = condition_cardinalities or []
        if any(cardinality <= 0 for cardinality in condition_cardinalities):
            raise ValueError("condition_cardinalities must be positive")
        if condition_adapter_hidden < 0:
            raise ValueError("condition_adapter_hidden must be non-negative")
        if condition_adapter_scale < 0:
            raise ValueError("condition_adapter_scale must be non-negative")

        self.input_dim = int(input_dim)
        self.context_length = int(context_length)
        self.horizon_count = int(horizon_count)
        self.patch_length = int(patch_length)
        self.patch_stride = int(patch_stride)
        self.return_bins = int(return_bins)
        self.quantile_count = int(quantile_count)
        self.expert_count = int(expert_count)
        self.gate_temperature = float(max(gate_temperature, 1e-6))
        self.horizon_specific_gate = bool(horizon_specific_gate)
        self.pooling = pooling
        self.num_patches = 1 + (context_length - patch_length) // patch_stride

        self.input_norm = nn.LayerNorm(input_dim)
        self.patch_projection = nn.Linear(patch_length, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, 1, self.num_patches, d_model))
        self.channel_embedding = nn.Parameter(torch.zeros(1, input_dim, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(d_model)
        self.patch_pool = PatchAttentionPool(d_model) if pooling == "attention" else None
        pooled_dim = input_dim * d_model
        self.shared_head = nn.Sequential(
            nn.Linear(pooled_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.condition_embeddings = nn.ModuleList(
            nn.Embedding(cardinality, condition_embedding_dim) for cardinality in condition_cardinalities
        )
        condition_dim = len(condition_cardinalities) * int(condition_embedding_dim)
        self.condition_adapter_scale = float(condition_adapter_scale)
        if condition_dim > 0 and condition_adapter_hidden > 0 and self.condition_adapter_scale > 0:
            self.condition_adapter = nn.Sequential(
                nn.Linear(condition_dim, int(condition_adapter_hidden)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(int(condition_adapter_hidden), head_hidden),
            )
        else:
            self.condition_adapter = None
        gate_hidden = max(16, head_hidden // 2)
        self.gate = nn.Sequential(
            nn.Linear(head_hidden + condition_dim, gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, expert_count * horizon_count if self.horizon_specific_gate else expert_count),
        )
        self.return_experts = nn.ModuleList(nn.Linear(head_hidden, horizon_count) for _ in range(expert_count))
        self.direction_experts = nn.ModuleList(nn.Linear(head_hidden, horizon_count) for _ in range(expert_count))
        self.volatility_experts = nn.ModuleList(nn.Linear(head_hidden, horizon_count) for _ in range(expert_count))
        self.bin_head = nn.Linear(head_hidden, horizon_count * return_bins) if return_bins > 1 else None
        self.quantile_head = nn.Linear(head_hidden, horizon_count * quantile_count) if quantile_count > 0 else None

        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.channel_embedding, std=0.02)

    def condition_embedding_context(
        self,
        hidden: torch.Tensor,
        condition_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not self.condition_embeddings:
            return None
        if condition_ids is None:
            return hidden.new_zeros(
                hidden.shape[0],
                len(self.condition_embeddings) * self.condition_embeddings[0].embedding_dim,
            )
        if condition_ids.ndim != 2 or condition_ids.shape[1] != len(self.condition_embeddings):
            raise ValueError("condition_ids must have shape [batch, condition_count]")
        return torch.cat(
            [embedding(condition_ids[:, idx]) for idx, embedding in enumerate(self.condition_embeddings)],
            dim=-1,
        )

    def condition_context(self, hidden: torch.Tensor, condition_ids: torch.Tensor | None) -> torch.Tensor:
        condition_context = self.condition_embedding_context(hidden, condition_ids)
        if condition_context is None:
            return hidden
        return torch.cat([hidden, condition_context], dim=-1)

    def forward(self, x: torch.Tensor, condition_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, time, features]")
        batch_size = x.shape[0]
        x = self.input_norm(x).transpose(1, 2)
        patches = x.unfold(dimension=2, size=self.patch_length, step=self.patch_stride)
        tokens = self.patch_projection(patches)
        tokens = tokens + self.position_embedding[:, :, : tokens.shape[2], :] + self.channel_embedding
        tokens = tokens.reshape(batch_size * self.input_dim, self.num_patches, -1)
        encoded = self.output_norm(self.encoder(tokens))
        if self.patch_pool is not None:
            channel_summary = self.patch_pool(encoded).reshape(batch_size, self.input_dim, -1)
        else:
            channel_summary = encoded.mean(dim=1).reshape(batch_size, self.input_dim, -1)
        hidden = self.shared_head(channel_summary.flatten(start_dim=1))

        condition_context = self.condition_embedding_context(hidden, condition_ids)
        if self.condition_adapter is not None and condition_context is not None:
            hidden = hidden + self.condition_adapter_scale * self.condition_adapter(condition_context)
        gate_context = hidden if condition_context is None else torch.cat([hidden, condition_context], dim=-1)
        gate_logits = self.gate(gate_context)
        if self.horizon_specific_gate:
            gate_logits_path = gate_logits.view(batch_size, self.horizon_count, self.expert_count)
            gate_weights_path = torch.softmax(gate_logits_path / self.gate_temperature, dim=-1)
            gate_weights = gate_weights_path.mean(dim=1)
        else:
            gate_weights = torch.softmax(gate_logits / self.gate_temperature, dim=-1)
            gate_weights_path = None

        return_stack = torch.stack([head(hidden) for head in self.return_experts], dim=1)
        direction_stack = torch.stack([head(hidden) for head in self.direction_experts], dim=1)
        volatility_stack = torch.stack([torch.nn.functional.softplus(head(hidden)) for head in self.volatility_experts], dim=1)
        if gate_weights_path is not None:
            return_path = torch.einsum("bhe,beh->bh", gate_weights_path, return_stack)
            direction_logit_path = torch.einsum("bhe,beh->bh", gate_weights_path, direction_stack)
            volatility_path = torch.einsum("bhe,beh->bh", gate_weights_path, volatility_stack)
        else:
            return_path = torch.einsum("be,beh->bh", gate_weights, return_stack)
            direction_logit_path = torch.einsum("be,beh->bh", gate_weights, direction_stack)
            volatility_path = torch.einsum("be,beh->bh", gate_weights, volatility_stack)

        output = {
            "return_path": return_path,
            "direction_logit_path": direction_logit_path,
            "volatility_path": volatility_path,
            "gate_logits": gate_logits,
            "gate_weights": gate_weights,
            "expert_return_path": return_stack,
        }
        if gate_weights_path is not None:
            output["gate_weights_path"] = gate_weights_path
        if self.bin_head is not None:
            output["bin_logits_path"] = self.bin_head(hidden).view(
                hidden.shape[0],
                self.horizon_count,
                self.return_bins,
            )
        if self.quantile_head is not None:
            output["quantile_path"] = self.quantile_head(hidden).view(
                hidden.shape[0],
                self.horizon_count,
                self.quantile_count,
            )
        return output


class FinancialMultiScalePatchTSTMoE(nn.Module):
    """Multi-scale PatchTST-MoE with optional static/regime-conditioned gates."""

    def __init__(
        self,
        input_dim: int,
        context_length: int,
        horizon_count: int,
        patch_lengths: list[int],
        patch_strides: list[int],
        d_model: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        head_hidden: int = 128,
        expert_count: int = 4,
        gate_temperature: float = 1.0,
        pooling: str = "attention",
        condition_cardinalities: list[int] | None = None,
        condition_embedding_dim: int = 8,
        condition_adapter_hidden: int = 0,
        condition_adapter_scale: float = 0.0,
        return_bins: int = 0,
        quantile_count: int = 0,
        horizon_specific_gate: bool = False,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if horizon_count <= 0:
            raise ValueError("horizon_count must be positive")
        if not patch_lengths or len(patch_lengths) != len(patch_strides):
            raise ValueError("patch_lengths and patch_strides must be non-empty and have the same length")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if expert_count <= 1:
            raise ValueError("expert_count must be greater than 1")
        if pooling not in {"mean", "attention"}:
            raise ValueError("pooling must be 'mean' or 'attention'")
        for patch_length, patch_stride in zip(patch_lengths, patch_strides):
            if patch_length <= 0 or patch_stride <= 0:
                raise ValueError("patch lengths and strides must be positive")
            if patch_length > context_length:
                raise ValueError("patch length cannot exceed context_length")

        dim_feedforward = dim_feedforward or d_model * 4
        condition_cardinalities = condition_cardinalities or []
        if any(cardinality <= 0 for cardinality in condition_cardinalities):
            raise ValueError("condition_cardinalities must be positive")
        if condition_adapter_hidden < 0:
            raise ValueError("condition_adapter_hidden must be non-negative")
        if condition_adapter_scale < 0:
            raise ValueError("condition_adapter_scale must be non-negative")

        self.input_dim = int(input_dim)
        self.context_length = int(context_length)
        self.horizon_count = int(horizon_count)
        self.return_bins = int(return_bins)
        self.quantile_count = int(quantile_count)
        self.expert_count = int(expert_count)
        self.gate_temperature = float(max(gate_temperature, 1e-6))
        self.horizon_specific_gate = bool(horizon_specific_gate)
        self.patch_lengths = [int(value) for value in patch_lengths]
        self.patch_strides = [int(value) for value in patch_strides]
        self.num_patches = [1 + (context_length - length) // stride for length, stride in zip(patch_lengths, patch_strides)]

        self.input_norm = nn.LayerNorm(input_dim)
        self.patch_projections = nn.ModuleList(nn.Linear(length, d_model) for length in self.patch_lengths)
        self.position_embeddings = nn.ParameterList(
            nn.Parameter(torch.zeros(1, 1, count, d_model)) for count in self.num_patches
        )
        self.channel_embeddings = nn.ParameterList(
            nn.Parameter(torch.zeros(1, input_dim, 1, d_model)) for _ in self.patch_lengths
        )
        self.encoders = nn.ModuleList()
        self.output_norms = nn.ModuleList()
        self.patch_pools = nn.ModuleList()
        for _ in self.patch_lengths:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoders.append(nn.TransformerEncoder(encoder_layer, num_layers=num_layers))
            self.output_norms.append(nn.LayerNorm(d_model))
            self.patch_pools.append(PatchAttentionPool(d_model) if pooling == "attention" else nn.Identity())

        pooled_dim = input_dim * d_model * len(self.patch_lengths)
        self.shared_head = nn.Sequential(
            nn.Linear(pooled_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.condition_embeddings = nn.ModuleList(
            nn.Embedding(cardinality, condition_embedding_dim) for cardinality in condition_cardinalities
        )
        condition_dim = len(condition_cardinalities) * int(condition_embedding_dim)
        self.condition_adapter_scale = float(condition_adapter_scale)
        if condition_dim > 0 and condition_adapter_hidden > 0 and self.condition_adapter_scale > 0:
            self.condition_adapter = nn.Sequential(
                nn.Linear(condition_dim, int(condition_adapter_hidden)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(int(condition_adapter_hidden), head_hidden),
            )
        else:
            self.condition_adapter = None
        gate_hidden = max(16, head_hidden // 2)
        self.gate = nn.Sequential(
            nn.Linear(head_hidden + condition_dim, gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, expert_count * horizon_count if self.horizon_specific_gate else expert_count),
        )
        self.return_experts = nn.ModuleList(nn.Linear(head_hidden, horizon_count) for _ in range(expert_count))
        self.direction_experts = nn.ModuleList(nn.Linear(head_hidden, horizon_count) for _ in range(expert_count))
        self.volatility_experts = nn.ModuleList(nn.Linear(head_hidden, horizon_count) for _ in range(expert_count))
        self.bin_head = nn.Linear(head_hidden, horizon_count * return_bins) if return_bins > 1 else None
        self.quantile_head = nn.Linear(head_hidden, horizon_count * quantile_count) if quantile_count > 0 else None

        for parameter in list(self.position_embeddings) + list(self.channel_embeddings):
            nn.init.trunc_normal_(parameter, std=0.02)

    def condition_embedding_context(
        self,
        hidden: torch.Tensor,
        condition_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not self.condition_embeddings:
            return None
        if condition_ids is None:
            return hidden.new_zeros(
                hidden.shape[0],
                len(self.condition_embeddings) * self.condition_embeddings[0].embedding_dim,
            )
        if condition_ids.ndim != 2 or condition_ids.shape[1] != len(self.condition_embeddings):
            raise ValueError("condition_ids must have shape [batch, condition_count]")
        return torch.cat(
            [embedding(condition_ids[:, idx]) for idx, embedding in enumerate(self.condition_embeddings)],
            dim=-1,
        )

    def condition_context(self, hidden: torch.Tensor, condition_ids: torch.Tensor | None) -> torch.Tensor:
        condition_context = self.condition_embedding_context(hidden, condition_ids)
        if condition_context is None:
            return hidden
        return torch.cat([hidden, condition_context], dim=-1)

    def forward(self, x: torch.Tensor, condition_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, time, features]")
        batch_size = x.shape[0]
        x = self.input_norm(x).transpose(1, 2)
        summaries: list[torch.Tensor] = []
        for idx, (patch_length, patch_stride) in enumerate(zip(self.patch_lengths, self.patch_strides)):
            patches = x.unfold(dimension=2, size=patch_length, step=patch_stride)
            tokens = self.patch_projections[idx](patches)
            tokens = tokens + self.position_embeddings[idx][:, :, : tokens.shape[2], :] + self.channel_embeddings[idx]
            tokens = tokens.reshape(batch_size * self.input_dim, self.num_patches[idx], -1)
            encoded = self.output_norms[idx](self.encoders[idx](tokens))
            pooler = self.patch_pools[idx]
            if isinstance(pooler, PatchAttentionPool):
                scale_summary = pooler(encoded)
            else:
                scale_summary = encoded.mean(dim=1)
            summaries.append(scale_summary.reshape(batch_size, self.input_dim, -1).flatten(start_dim=1))
        hidden = self.shared_head(torch.cat(summaries, dim=-1))

        condition_context = self.condition_embedding_context(hidden, condition_ids)
        if self.condition_adapter is not None and condition_context is not None:
            hidden = hidden + self.condition_adapter_scale * self.condition_adapter(condition_context)
        gate_context = hidden if condition_context is None else torch.cat([hidden, condition_context], dim=-1)
        gate_logits = self.gate(gate_context)
        if self.horizon_specific_gate:
            gate_logits_path = gate_logits.view(batch_size, self.horizon_count, self.expert_count)
            gate_weights_path = torch.softmax(gate_logits_path / self.gate_temperature, dim=-1)
            gate_weights = gate_weights_path.mean(dim=1)
        else:
            gate_weights = torch.softmax(gate_logits / self.gate_temperature, dim=-1)
            gate_weights_path = None

        return_stack = torch.stack([head(hidden) for head in self.return_experts], dim=1)
        direction_stack = torch.stack([head(hidden) for head in self.direction_experts], dim=1)
        volatility_stack = torch.stack([torch.nn.functional.softplus(head(hidden)) for head in self.volatility_experts], dim=1)
        if gate_weights_path is not None:
            return_path = torch.einsum("bhe,beh->bh", gate_weights_path, return_stack)
            direction_logit_path = torch.einsum("bhe,beh->bh", gate_weights_path, direction_stack)
            volatility_path = torch.einsum("bhe,beh->bh", gate_weights_path, volatility_stack)
        else:
            return_path = torch.einsum("be,beh->bh", gate_weights, return_stack)
            direction_logit_path = torch.einsum("be,beh->bh", gate_weights, direction_stack)
            volatility_path = torch.einsum("be,beh->bh", gate_weights, volatility_stack)

        output = {
            "return_path": return_path,
            "direction_logit_path": direction_logit_path,
            "volatility_path": volatility_path,
            "gate_logits": gate_logits,
            "gate_weights": gate_weights,
            "expert_return_path": return_stack,
        }
        if gate_weights_path is not None:
            output["gate_weights_path"] = gate_weights_path
        if self.bin_head is not None:
            output["bin_logits_path"] = self.bin_head(hidden).view(
                hidden.shape[0],
                self.horizon_count,
                self.return_bins,
            )
        if self.quantile_head is not None:
            output["quantile_path"] = self.quantile_head(hidden).view(
                hidden.shape[0],
                self.horizon_count,
                self.quantile_count,
            )
        return output

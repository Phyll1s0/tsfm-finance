from __future__ import annotations

import numpy as np


def load_chronos_pipeline(
    model_name: str,
    device: str = "cpu",
    local_files_only: bool = False,
    seed: int = 7,
):
    try:
        import torch
        from chronos import ChronosPipeline
    except ImportError as exc:
        raise SystemExit(
            "Chronos dependencies are not installed. Run: pip install -r requirements.txt"
        ) from exc

    torch.manual_seed(seed)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    pipeline = ChronosPipeline.from_pretrained(
        model_name,
        device_map=device,
        dtype=dtype,
        local_files_only=local_files_only,
    )
    return pipeline, torch


def predict_chronos_quantiles(
    pipeline,
    torch,
    context,
    prediction_length: int,
    num_samples: int,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> tuple[np.ndarray, ...]:
    tensor_context = torch.tensor(np.asarray(context, dtype=float), dtype=torch.float32)
    forecast = pipeline.predict(
        tensor_context,
        prediction_length=prediction_length,
        num_samples=num_samples,
    )
    samples = forecast[0].detach().cpu().numpy()
    return tuple(np.quantile(samples, quantiles, axis=0))

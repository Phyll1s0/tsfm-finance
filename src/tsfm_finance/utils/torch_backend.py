from __future__ import annotations

import sys
from typing import Any

import torch


def _cuda_backend_flag(name: str) -> Any:
    cuda_backend = getattr(torch.backends, "cuda", None)
    if cuda_backend is None:
        return "NA"
    value = getattr(cuda_backend, name, None)
    if value is None:
        return "NA"
    try:
        return value()
    except TypeError:
        return value


def _cuda_device_index(device: torch.device | str | None) -> int:
    if device is None:
        return 0
    resolved = torch.device(device)
    return 0 if resolved.index is None else int(resolved.index)


def torch_backend_summary(device: torch.device | str | None = None) -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    summary: dict[str, Any] = {
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "sdpa_available": hasattr(torch.nn.functional, "scaled_dot_product_attention"),
        "flash_sdp_enabled": _cuda_backend_flag("flash_sdp_enabled"),
        "mem_efficient_sdp_enabled": _cuda_backend_flag("mem_efficient_sdp_enabled"),
        "math_sdp_enabled": _cuda_backend_flag("math_sdp_enabled"),
        "flash_attention_available": _cuda_backend_flag("is_flash_attention_available"),
    }
    if cuda_available:
        index = _cuda_device_index(device)
        summary["cuda_device"] = torch.cuda.get_device_name(index)
        summary["cuda_capability"] = ".".join(str(part) for part in torch.cuda.get_device_capability(index))
    else:
        summary["cuda_device"] = ""
        summary["cuda_capability"] = ""
    return summary


def format_torch_backend_summary(device: torch.device | str | None = None) -> str:
    summary = torch_backend_summary(device)
    fields = [
        "python",
        "torch",
        "cuda_available",
        "torch_cuda",
        "cuda_device",
        "cuda_capability",
        "sdpa_available",
        "flash_sdp_enabled",
        "mem_efficient_sdp_enabled",
        "math_sdp_enabled",
        "flash_attention_available",
    ]
    return "torch_backend " + " ".join(f"{field}={summary[field]!r}" for field in fields)


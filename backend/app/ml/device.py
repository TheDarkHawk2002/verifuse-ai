from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AcceleratorInfo:
    device: torch.device | object
    backend: str
    name: str


def get_best_device(prefer_gpu: bool = True) -> AcceleratorInfo:
    """Pick CUDA -> AMD/Intel DirectML -> CPU with safe automatic fallback."""
    if prefer_gpu and torch.cuda.is_available():
        return AcceleratorInfo(
            device=torch.device("cuda"),
            backend="cuda",
            name=torch.cuda.get_device_name(0),
        )
    if prefer_gpu:
        try:
            import torch_directml

            dml_dev = torch_directml.device()
            # Smoke-test a tiny op to verify DirectML runtime is healthy
            probe = torch.ones((4, 4), device=dml_dev)
            _ = (probe @ probe).to("cpu")
            return AcceleratorInfo(
                device=dml_dev,
                backend="directml",
                name=str(torch_directml.device_name(0)).replace("\x00", "").strip(),
            )
        except Exception:
            pass
    return AcceleratorInfo(device=torch.device("cpu"), backend="cpu", name="CPU")

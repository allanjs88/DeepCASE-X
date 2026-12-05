"""Explicit device selection and portable checkpoints."""

import torch


def resolve_device(value="auto"):
    if value not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable. Install CUDA-enabled PyTorch and check the NVIDIA driver."
        )
    device = torch.device(value)
    description = torch.cuda.get_device_name(device) if value == "cuda" else "CPU"
    print(f"Device: {device} ({description})", flush=True)
    return device


def cpu_state_dict(model):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }

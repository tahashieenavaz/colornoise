import torch


def white_noise(x: torch.Tensor) -> torch.Tensor:
    return torch.randn_like(x)

import torch
from .colored_noise import colored_noise


def violet_noise(x: torch.Tensor) -> torch.Tensor:
    return colored_noise(x, beta=-2.0)

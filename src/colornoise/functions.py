import torch


def black_noise(x):
    return colored_noise(x, beta=3.0)

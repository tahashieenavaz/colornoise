import torch


def white_noise(x):
    return torch.randn_like(x)


def pink_noise(x):
    return colored_noise(x, beta=1.0)


def brown_noise(x):
    return colored_noise(x, beta=2.0)


def blue_noise(x):
    return colored_noise(x, beta=-1.0)


def violet_noise(x):
    return colored_noise(x, beta=-2.0)


def black_noise(x):
    return colored_noise(x, beta=3.0)

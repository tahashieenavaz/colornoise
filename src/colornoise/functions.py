import torch


def violet_noise(x):
    return colored_noise(x, beta=-2.0)


def black_noise(x):
    return colored_noise(x, beta=3.0)

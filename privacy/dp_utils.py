import numpy as np


def add_gaussian_noise(
    weights,
    noise_std=0.01
):

    noisy_weights = []

    for w in weights:

        noise = np.random.normal(
            loc=0,
            scale=noise_std,
            size=w.shape
        )

        noisy_weights.append(
            w + noise
        )

    return noisy_weights
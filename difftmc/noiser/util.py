import numpy as np


def clip_noise_schedule(
    alphas2: np.ndarray, 
    clip_value: float = 0.001
) -> np.ndarray:
    """For a noise schedule given by alpha^2, this clips alpha_t / alpha_t-1. 
    This may help improve stability during sampling.
    """
    alphas2 = np.concatenate([np.ones(1), alphas2], axis=0)

    alphas_step = (alphas2[1:] / alphas2[:-1])

    alphas_step = np.clip(alphas_step, a_min=clip_value, a_max=1.)
    alphas2 = np.cumprod(alphas_step, axis=0)

    return alphas2
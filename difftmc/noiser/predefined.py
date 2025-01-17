from typing import Literal

import numpy as np
import torch

from difftmc.noiser.base import Noiser, NoiserOutput
from difftmc.noiser.util import clip_noise_schedule
from difftmc.config import register_init_params


def cosine_beta_schedule(
    timesteps: int, 
    s: float = 0.008, 
    raise_to_power: float = 1
) -> np.ndarray:
    """Cosine schedule as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 2
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = np.clip(betas, a_min=0, a_max=0.999)
    alphas = 1. - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)

    if raise_to_power != 1:
        alphas_cumprod = np.power(alphas_cumprod, raise_to_power)

    return alphas_cumprod


def polynomial_schedule(
    timesteps: int, 
    s: float = 1e-4, 
    power: float = 3.
) -> np.ndarray:
    """A noise schedule based on a simple polynomial equation: 1 - x^power."""
    # See https://arxiv.org/abs/2203.17003 Appendix B
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas2 = (1 - np.power(x / steps, power))**2
    alphas2 = clip_noise_schedule(alphas2, clip_value=0.001)
    precision = 1 - 2 * s
    alphas2 = precision * alphas2 + s

    return alphas2


@register_init_params
class PredefinedNoiser(Noiser):
    def __init__(
        self, 
        noise_schedule: Literal['cosine', 'polynomial'], 
        timesteps: int, 
        precision: float,
        poly_power: float = 2.0
    ):
        super(PredefinedNoiser, self).__init__()
        self.timesteps = timesteps

        if noise_schedule == 'cosine':
            alphas2 = cosine_beta_schedule(timesteps)
        elif noise_schedule == 'polynomial':
            alphas2 = polynomial_schedule(timesteps, precision, poly_power)
        else:
            raise ValueError(noise_schedule)

        sigmas2 = 1 - alphas2

        log_alphas2 = np.log(alphas2)
        log_sigmas2 = np.log(sigmas2)

        log_alphas2_to_sigmas2 = log_alphas2 - log_sigmas2

        self.gamma = torch.nn.Parameter(
            torch.from_numpy(-log_alphas2_to_sigmas2).float(),
            requires_grad=False)

    def forward(self, t: torch.Tensor) -> NoiserOutput:
        t_int = torch.round(t * self.timesteps).long()
        gamma = self.gamma[t_int]
        
        # See https://arxiv.org/abs/2107.00630 Eq(4) and Eq(3)
        alpha = torch.sqrt(torch.sigmoid(-gamma))
        sigma = torch.sqrt(torch.sigmoid(gamma))
        
        return NoiserOutput(alpha=alpha, sigma=sigma, gamma=gamma)
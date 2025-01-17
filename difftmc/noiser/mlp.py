import torch

from difftmc.noiser.submodules import PositiveLinear
from difftmc.noiser.base import Noiser, NoiserOutput
from difftmc.config import register_init_params


@register_init_params
class MLPNoiser(Noiser):
    def __init__(
        self,
        hidden_dim: int = 1024,
        gamma_0: float = -5.,
        gamma_1: float = 10.
    ):
        super().__init__()

        self.l1 = PositiveLinear(1, 1)
        self.l2 = PositiveLinear(1, hidden_dim)
        self.l3 = PositiveLinear(hidden_dim, 1)

        self.gamma_0 = torch.nn.Parameter(torch.tensor([gamma_0]))
        self.gamma_1 = torch.nn.Parameter(torch.tensor([gamma_1]))

    def _calc_gamma_tilde(self, t: torch.Tensor) -> torch.Tensor:
        l1_t = self.l1(t)
        return l1_t + self.l3(torch.sigmoid(self.l2(l1_t)))
    
    def calc_gamma(self, t: torch.Tensor) -> torch.Tensor:
        # Normalize to [0, 1]
        zeros, ones = torch.zeros_like(t), torch.ones_like(t)
        gamma_0_tilde = self._calc_gamma_tilde(zeros)
        gamma_1_tilde = self._calc_gamma_tilde(ones)
        gamma_t_tilde = self._calc_gamma_tilde(t)
        normalized_gamma = (gamma_t_tilde - gamma_0_tilde) / \
                           (gamma_1_tilde - gamma_0_tilde)
        
        # Rescale to [gamma_0, gamma_1]
        gamma = self.gamma_0 + (self.gamma_1 - self.gamma_0) * normalized_gamma
        
        return gamma

    def forward(self, t: torch.Tensor) -> NoiserOutput:
        """Compute the gamma schedule.
        Args:
            t (torch.Tensor): The time step. Shape: (num_steps, 1).
        """
        gamma = self.calc_gamma(t)
        
        # See https://arxiv.org/abs/2107.00630 Eq(4) and Eq(3)
        alpha = torch.sqrt(torch.sigmoid(-gamma))
        sigma = torch.sqrt(torch.sigmoid(gamma))
        
        return NoiserOutput(alpha=alpha, sigma=sigma, gamma=gamma)

import torch

from difftmc.guidance.base import Guidance, GuidanceOutput
from difftmc.guidance.util import register


@register(name='connectivity')
class ConnectivityGuidance(Guidance):
    def __init__(self, sigma: float = 0.5, strength: float = 1.0):
        super().__init__()
        self.sigma = sigma
        self.strength = strength
    
    def forward_no_batch(
        self,
        p: torch.Tensor,
        x: torch.Tensor,
        ligand_mask: torch.Tensor,
        t: torch.Tensor,
    ) -> GuidanceOutput:
        distance_matrix = torch.cdist(p, p)
        A = torch.exp(- distance_matrix ** 2 / (2 * self.sigma ** 2))
        D = torch.diag(A.sum(dim=1))
        L = D - A
        eigvals = torch.linalg.eigvalsh(L)
        connectivity = eigvals[1]
        energy = -connectivity * self.strength
        return GuidanceOutput(
            p=p,
            x=x,
            ligand_mask=ligand_mask,
            energy=energy
        )

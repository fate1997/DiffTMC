from typing import Tuple

import torch
from torch_geometric.utils import unbatch

from difftmc.guidance.base import Guidance
from difftmc.guidance.util import register


@register(name='connectivity')
class ConnectivityGuidance(Guidance):
    def __init__(self, sigma: float = 0.5):
        super().__init__()
        self.sigma = sigma
    
    def forward(
        self, 
        p: torch.Tensor, 
        x: torch.Tensor, 
        batch: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if batch is None:
            batch = torch.zeros(p.shape[0], dtype=torch.long)
        
        pos_list = unbatch(p, batch)
        connectivity = torch.tensor(0.0, device=p.device)
        for pos in pos_list:
            distance_matrix = torch.cdist(pos, pos)
            A = torch.exp(- distance_matrix ** 2 / (2 * self.sigma ** 2))
            D = torch.diag(A.sum(dim=1))
            L = D - A
            eigvals = torch.linalg.eigvalsh(L)
            connectivity += eigvals[1]
        connectivity /= len(pos_list)
        
        return -connectivity, None
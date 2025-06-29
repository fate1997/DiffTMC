from typing import Tuple

import torch
from torch_geometric.nn import knn
from torch_geometric.utils import unbatch

from difftmc.guidance.base import Guidance
from difftmc.guidance.util import register
from difftmc.guidance.symmetry_util import get_point_group


@register(name='symmetry')
class SymmetryGuidance(Guidance):
    def __init__(
        self,
        G: str,
        scale: float = 10,
    ):
        super().__init__()
        self.G = get_point_group(G)
        self.scale = scale

    def forward(
        self, 
        p: torch.Tensor, 
        x: torch.Tensor, 
        batch: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.G = self.G.to(p.device)
        pos_list = unbatch(p, batch)
        symmetry_energy = torch.tensor(0.0, device=p.device)
        for pos in pos_list:
            group_batch = torch.repeat_interleave(torch.arange(self.G.shape[0], device=p.device), pos.shape[0], dim=0)
            pos_aug = torch.einsum('gij,nj->gni', self.G, pos).reshape(-1, 3)
            pos_repeat = pos.repeat(self.G.shape[0], 1)
            src, dst = knn(pos_aug, pos_repeat, k=1, batch_x=group_batch, batch_y=group_batch)
            dist = (pos_aug[dst] - pos_repeat[src]).norm(dim=-1)
            dist = dist / (pos_repeat[src].norm(dim=-1) + 1e-8)
            symmetry_energy += dist.mean() * self.scale
        
        return symmetry_energy, None
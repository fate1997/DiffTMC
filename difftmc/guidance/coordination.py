from typing import Tuple

import torch
from torch.nn import functional as F
from torch_scatter import scatter_add

from difftmc.guidance.base import Guidance, GuidanceOutput
from difftmc.guidance.util import register

COORDINATION_DISTANCE = 2.6


@register(name='coordination')
class CoordinationGuidance(Guidance):
    def __init__(
        self,
        strength: float=1.0,
        coordination_num: int=4,
    ):
        super().__init__()
        self.strength = strength
        self.coordination_num = coordination_num

    def forward_no_batch(
        self, 
        p: torch.Tensor, 
        x: torch.Tensor, 
        ligand_mask: torch.Tensor,
    ) -> GuidanceOutput:
        # Ensure the number of atoms within coordination distance is correct
        radius = p[1:, :].norm(dim=-1)
        topk_distances, _ = torch.topk(radius, self.coordination_num, largest=False)
        energy = F.relu(COORDINATION_DISTANCE - topk_distances).mean() * self.strength
        return GuidanceOutput(
            p=p,
            x=x,
            ligand_mask=ligand_mask,
            energy=energy
        )
        
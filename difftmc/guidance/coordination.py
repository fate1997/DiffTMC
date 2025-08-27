from typing import List

import torch
from torch.nn import functional as F
from torch_scatter import scatter_add

from difftmc.guidance.base import Guidance, GuidanceOutput
from difftmc.guidance.util import register
from difftmc.constants import DEFAULT_UNIQUE_ATOM_NUMS
from molSimplify.Classes.atom3D import atom3D
from difftmc.data.util import NUM2ELEMENT

RADIUS_COEFF = 1.2


@register(name='coordination')
class CoordinationGuidance(Guidance):
    def __init__(
        self,
        strength: float=1.0,
        coordination_num: int=4,
        unique_atom_nums: List[int]=DEFAULT_UNIQUE_ATOM_NUMS,
        metal: int=26,
        t_threshold: float=0.5,
    ):
        super().__init__()
        self.strength = strength
        self.coordination_num = coordination_num
        # replace 0 in unique_atom_nums with 6
        unique_atom_nums = [6 if i == 0 else i for i in unique_atom_nums]
        cutoff = torch.tensor([
            RADIUS_COEFF * (atom3D(Sym=NUM2ELEMENT[metal]).rad + atom3D(Sym=NUM2ELEMENT[i]).rad)
            for i in unique_atom_nums
        ])
        self.cutoff = cutoff
        self.t_threshold = t_threshold

    def forward_no_batch(
        self, 
        p: torch.Tensor, 
        x: torch.Tensor, 
        ligand_mask: torch.Tensor,
        t: torch.Tensor,
    ) -> GuidanceOutput:
        if t[0].item() >= self.t_threshold:
            return GuidanceOutput(
                p=p,
                x=x,
                ligand_mask=ligand_mask,
                energy=torch.tensor(0.0, device=p.device)
            )
        # Ensure the number of atoms within coordination distance is correct
        radius = p[1:, :].norm(dim=-1)
        self.cutoff = self.cutoff.to(p.device)
        cutoff = self.cutoff[x[1:, :].argmax(dim=-1)]
        
        topk_distances, top_indices = torch.topk(radius, self.coordination_num, largest=False)
        energy_inside = F.relu(topk_distances - cutoff[top_indices]).mean() * self.strength
        
        mask = torch.ones_like(radius, dtype=torch.bool)
        mask[top_indices] = False
        other_distances = radius[mask]
        energy_outside = F.relu(cutoff[mask] - other_distances).mean() * self.strength
        # print(f'energy_inside: {energy_inside.item():.4f}, energy_outside: {energy_outside.item():.4f}, num_inside: {(radius < cutoff).sum()}')
        energy = energy_inside + energy_outside
        return GuidanceOutput(
            p=p,
            x=x,
            ligand_mask=ligand_mask,
            energy=energy
        )
        
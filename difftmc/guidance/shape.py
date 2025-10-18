from typing import List, Literal

import torch
from molSimplify.Classes.atom3D import atom3D
from torch.nn import functional as F
from torch_scatter import scatter_add

from difftmc.constants import DEFAULT_UNIQUE_ATOM_NUMS
from difftmc.data.util import NUM2ELEMENT
from difftmc.guidance.base import Guidance, GuidanceOutput
from difftmc.guidance.coordination import CoordinationGuidance
from difftmc.guidance.shape_util import gram_loss, procrustes_loss
from difftmc.guidance.util import register

RADIUS_COEFF = 1.2
AVAIL_SHAPES = {
    'trigonal planar': 3,
    'trigonal pyramidal': 3,
    'T shape': 3,
    'tetrahedral': 4,
    'square planar': 4,
    'trigonal bipyramidal': 5,
    'square pyramidal': 5,
    'octahedral': 6,
    'pentagonal bipyramidal': 7,
    'pentagonal pyramidal': 7,
}


@register(name='shape')
class ShapeGuidance(Guidance):
    def __init__(
        self,
        shape: str='linear',
        shape_strength: float=1.0,
        coord_strength: float=1.0,
        unique_atom_nums: List[int]=DEFAULT_UNIQUE_ATOM_NUMS,
        metal: int=26,
        t_threshold: float=0.5,
    ):
        super().__init__()
        self.shape_strength = shape_strength
        self.coordination_num = AVAIL_SHAPES[shape]
        self.t_threshold = t_threshold
        self.coord_guidance = CoordinationGuidance(
            strength=coord_strength,
            coordination_num=self.coordination_num,
            unique_atom_nums=unique_atom_nums,
            metal=metal,
            t_threshold=t_threshold,
        )
        self.shape = shape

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
        
        coord_output = self.coord_guidance.forward_no_batch(p, x, ligand_mask, t)
        coord_energy = coord_output.energy
        radius = p[1:, :].norm(dim=-1)
        _, top_indices = torch.topk(radius, self.coordination_num, largest=False)
        
        top_indices += 1 # skip the metal atom
        coords = p[top_indices, :] - p[0, :]
        shape_energy = procrustes_loss(coords, self.shape)
        energy = coord_energy + shape_energy * self.shape_strength
        
        return GuidanceOutput(
            p=p,
            x=x,
            ligand_mask=ligand_mask,
            energy=energy
        )
        
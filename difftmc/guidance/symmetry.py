from typing import Tuple

import torch

from difftmc.guidance.base import Guidance, GuidanceOutput
from difftmc.guidance.util import register
from difftmc.guidance.symmetry_util import get_point_group, subsample


@register(name='symmetry')
class SymmetryGuidance(Guidance):
    def __init__(
        self,
        G: str,
    ):
        super().__init__()
        self.G = get_point_group(G)

    def forward_no_batch(
        self, 
        p: torch.Tensor, 
        x: torch.Tensor, 
        ligand_mask: torch.Tensor,
        t: torch.Tensor,
    ) -> GuidanceOutput:
        self.G = self.G.to(p.device)
        p, x, ligand_mask = self.expand_asymm_unit(p, x, ligand_mask)
        return GuidanceOutput(
            p=p,
            x=x,
            ligand_mask=ligand_mask,
            energy=0.0
        )
    
    def expand_asymm_unit(
        self, 
        p: torch.Tensor,
        x: torch.Tensor,
        ligand_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = self.G.shape[0]
        x = torch.cat([x] * k, dim=0)
        final_mask = torch.cat([torch.ones_like(ligand_mask)] + [ligand_mask]*(k-1), dim=0)
        ligand_mask = torch.cat([ligand_mask] * k, dim=0)
        
        p_tesslated = p.clone()
        p_tesslated = torch.einsum('gij,nj->gni', self.G, p_tesslated).reshape(-1, 3)
        p = p_tesslated * ligand_mask + torch.cat([p] * k, dim=0) * (1 - ligand_mask)
        # subsampled_mask = subsample(p, self.G, self.num_repeats)
        # final_mask = subsampled_mask & final_mask.squeeze().bool()
        final_mask = final_mask.nonzero(as_tuple=True)[0]
        
        p = p[final_mask]
        x = x[final_mask]
        ligand_mask = ligand_mask[final_mask]
        return p, x, ligand_mask
    
    def _post_process(
        self,
        p: torch.Tensor,
        x: torch.Tensor,
        ligand_mask: torch.Tensor,
        batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        guidance_output = self(p=p, x=x, ligand_mask=ligand_mask, batch=batch, t=None)
        return (
            guidance_output.p, 
            guidance_output.x, 
            guidance_output.ligand_mask, 
            guidance_output.batch,
        )

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch import nn


@dataclass
class GuidanceOutput:
    p: torch.Tensor
    x: torch.Tensor
    ligand_mask: torch.Tensor
    batch: torch.Tensor = None
    energy: torch.Tensor = None
    
    def __post_init__(self):
        if self.energy is None:
            self.energy = torch.tensor(0.0, device=self.p.device)


class Guidance(nn.Module, ABC):
    def __init__(self, *args, **kwargs):
        super().__init__()
    
    @abstractmethod
    def forward_no_batch(
        self,
        p: torch.Tensor,
        x: torch.Tensor,
        ligand_mask: torch.Tensor,
        t: torch.Tensor = None,
    ) -> GuidanceOutput:
        pass

    def forward(
        self, 
        p: torch.Tensor, 
        x: torch.Tensor, 
        ligand_mask: torch.Tensor,
        batch: torch.Tensor,
        t: torch.Tensor
    ) -> GuidanceOutput:
        batch_ids = batch.unique()
        p_batch = []
        x_batch = []
        ligand_mask_batch = []
        new_batch = []
        energy = torch.tensor(0.0, device=p.device)
        for batch_id in batch_ids:
            batch_mask = batch == batch_id
            output = self.forward_no_batch(
                p=p[batch_mask],
                x=x[batch_mask],
                ligand_mask=ligand_mask[batch_mask],
                t=t
            )
            # Detect when the guidance changes the number of atoms (symmetry)
            if output.p.shape[0] != p[batch_mask].shape[0]:
                p_batch.append(output.p)
                x_batch.append(output.x)
                ligand_mask_batch.append(output.ligand_mask)
                new_batch.append(
                    torch.full((output.p.shape[0],), batch_id, device=p.device)
                )
            energy += output.energy
        
        if len(p_batch) == 0:
            return GuidanceOutput(p, x, ligand_mask, batch, energy)
        p = torch.cat(p_batch, dim=0)
        x = torch.cat(x_batch, dim=0)
        ligand_mask = torch.cat(ligand_mask_batch, dim=0)
        new_batch = torch.cat(new_batch, dim=0)
        energy = energy / (batch.max() + 1)
        return GuidanceOutput(p, x, ligand_mask, new_batch, energy)


class ComposedGuidance(Guidance):
    def __init__(self, guidances: List[Guidance]):
        super().__init__()
        self.guidances = nn.ModuleList(guidances)

    def forward_no_batch(
        self,
        p: torch.Tensor,
        x: torch.Tensor,
        ligand_mask: torch.Tensor,
        t: torch.Tensor,
    ) -> GuidanceOutput:
        energy = torch.tensor(0.0, device=p.device)
        for guidance in self.guidances:
            output = guidance.forward_no_batch(p, x, ligand_mask, t)
            p = output.p
            x = output.x
            ligand_mask = output.ligand_mask
            energy += output.energy
        return GuidanceOutput(p, x, ligand_mask, energy=energy)
    
    def _post_process(
        self,
        p: torch.Tensor,
        x: torch.Tensor,
        ligand_mask: torch.Tensor,
        batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        for guidance in self.guidances:
            if hasattr(guidance, '_post_process'):
                p, x, ligand_mask, batch = guidance._post_process(p, x, ligand_mask, batch)
        return p, x, ligand_mask, batch


class IdentityGuidance(Guidance):
    def __init__(self):
        super().__init__()
    
    def forward_no_batch(
        self,
        p: torch.Tensor,
        x: torch.Tensor,
        ligand_mask: torch.Tensor,
        t: torch.Tensor,
    ) -> GuidanceOutput:
        pass
    
    def forward(
        self,
        p: torch.Tensor,
        x: torch.Tensor,
        ligand_mask: torch.Tensor,
        batch: torch.Tensor,
        t: torch.Tensor,
    ) -> GuidanceOutput:
        return GuidanceOutput(
            p=p,
            x=x,
            ligand_mask=ligand_mask,
            batch=batch,
            energy=torch.tensor(0.0, device=p.device)
        )
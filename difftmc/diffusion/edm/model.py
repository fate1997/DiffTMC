import os
from importlib import import_module
from typing import Any, Dict, List, Literal, NamedTuple

import torch
from torch import nn
from torch_geometric.data import Batch
from torch_scatter import scatter_mean

from difftmc.context.base import ContextModel
from difftmc.context.none import NoneContextModel
from difftmc.denoiser.base import Denoiser
from difftmc.diffusion.edm.loss import EDMLoss
from difftmc.diffusion.edm.sampler import EDMSampler
from difftmc.guidance.base import ComposedGuidance
from difftmc.guidance.util import get_guidance
from difftmc.noiser.base import Noiser

NormValues = NamedTuple(
    "NormValues", [("p", float), ("x", float), ("n", float)],
)


class EDM(nn.Module):
    def __init__(
        self,
        noiser: Noiser,
        denoiser: Denoiser,
        context_model: ContextModel,
        timesteps: int,
        norm_values: NormValues = NormValues(p=1.0, x=1.0, n=1.0),
        unique_atom_types: List[int] = [1, 6, 7, 8, 9],
    ):
        super().__init__()
        self.noiser = noiser
        self.denoiser = denoiser
        self.context_model = context_model
        self.timesteps = timesteps
        if isinstance(norm_values, tuple):
            norm_values = NormValues(*norm_values)
        self.norm_values = norm_values
        self.num_atom_types = len(unique_atom_types)
        if not isinstance(unique_atom_types, torch.Tensor):
            unique_atom_types = torch.tensor(unique_atom_types)
        self.unique_atom_types = unique_atom_types
    
    @torch.no_grad()
    def sample(
        self, 
        data,
        guidance_dict: Dict[str, Dict[str, Any]] = None,
        xyz_folder: str = None,
        sdf_folder: str = None,
        save_traj: bool = False,
    ):
        """Sample molecules from the EDM model.
        """
        sampler = EDMSampler(self)
        context = self.context_model.forward(data)
        
        guidances = None
        if guidance_dict is not None:   
            guidances = []
            for name, params in guidance_dict.items():
                guidances.append(get_guidance(name, **params))
            guidances = ComposedGuidance(guidances)
        
        out = sampler.sample(data, guidances, context, save_traj=save_traj)
        mols = out.mols
        if xyz_folder is not None:
            os.makedirs(xyz_folder, exist_ok=True)
            for i, mol in enumerate(mols):
                path = os.path.join(xyz_folder, f'{i}.xyz')
                mol.write(path, unique_atom_nums=self.unique_atom_types.cpu())
        if sdf_folder is not None:
            os.makedirs(sdf_folder, exist_ok=True)
            for i, mol in enumerate(mols):
                path = os.path.join(sdf_folder, f'{i}.sdf')
                mol.write(path, unique_atom_nums=self.unique_atom_types.cpu())
        return out
    
    def forward(
        self,
        batch: Batch,
        context: torch.Tensor = None,
        return_parts: bool = False,
        mode: Literal['l2', 'nll'] = 'l2',
    ) -> float:
        loss_fn = EDMLoss(self)
        context = self.context_model.forward(batch)
        return loss_fn(
            x=batch.x,
            p=batch.pos,
            edge_index=batch.edge_index,
            batch=batch.batch,
            context=context,
            mode=mode,
            return_parts=return_parts,
            atom_mask=batch.ligand_mask
        )
    
    @staticmethod
    def sample_pos_noise(
        size: torch.Size,
        device: torch.device,
        batch: torch.Tensor = None,
    ) -> torch.Tensor:
        noise = torch.randn(size, device=device)
        mean = scatter_mean(noise, batch, dim=0)
        noise -= mean[batch]
        return noise
    
    def write(self, path: str):
        output = {
            'model': self.state_dict(),
            'unique_atom_types': self.unique_atom_types,
            'norm_values': self.norm_values,
            'noiser_cls': self.noiser.__class__.__name__,
            'denoiser_cls': self.denoiser.__class__.__name__,
            'context_model': self.context_model,
            'noiser_init_params': self.noiser.init_params,
            'denoiser_init_params': self.denoiser.init_params,
            'timesteps': self.timesteps,
        }
        torch.save(output, path)
    
    @classmethod
    def from_file(cls, path: str) -> 'EDM':
        output = torch.load(path)
        unique_atom_types = output['unique_atom_types']
        norm_values = output['norm_values']
        noiser_cls = getattr(import_module('difftmc.noiser'), output['noiser_cls'])
        denoiser_cls = getattr(import_module('difftmc.denoiser'), output['denoiser_cls'])
        noiser = noiser_cls(**output['noiser_init_params'])
        denoiser = denoiser_cls(**output['denoiser_init_params'])
        context_model = output.get('context_model', NoneContextModel())
        model = cls(
            noiser=noiser, 
            denoiser=denoiser, 
            context_model=context_model,
            timesteps=output['timesteps'], 
            norm_values=norm_values, 
            unique_atom_types=unique_atom_types,
        )
        model.load_state_dict(output['model'])
        return model

from typing import List

import torch
from torch_geometric.data import Batch

from difftmc.context.base import ContextModel
from difftmc.context.util import register
from difftmc.data.util import DataLoader, Normalizer


@register(name='property')
class PropertyContextModel(ContextModel):
    def __init__(
        self, 
        loader: DataLoader, 
        prop_ids: List[int]=[0],
        device: torch.device='cpu',
    ):
        y = torch.cat([batch.y[:, prop_ids] for batch in loader], dim=0)
        y_mean = y.mean(dim=0).to(device)
        y_std = y.std(dim=0).to(device)
        self.normalizer = Normalizer(y_mean, y_std)
        self.min_y = y.min(dim=0).values.to(device)
        self.max_y = y.max(dim=0).values.to(device)
        self.prop_ids = prop_ids

    def forward(self, batch: Batch) -> torch.Tensor:
        y = batch.y[:, self.prop_ids]
        y = self.normalizer.normalize(y)
        return y

    def sample(self, batch: Batch) -> torch.Tensor:
        return torch.randn(self.context_node_nf)

    @property
    def context_node_nf(self):
        return len(self.prop_ids)
    
    def to_device(self, device: torch.device):
        self.normalizer.to_device(device)
        self.min_y = self.min_y.to(device)
        self.max_y = self.max_y.to(device)
    
    def sweep(self, num_nodes: int, steps: int = 100) -> torch.Tensor:
        #! Re-visit if this is necessary
        min_y_norm = self.normalizer.normalize(self.min_y)
        max_y_norm = self.normalizer.normalize(self.max_y)
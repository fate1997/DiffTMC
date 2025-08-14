from typing import List

import torch
from torch_geometric.data import Batch
import torch.nn.functional as F

from difftmc.context.base import ContextModel
from difftmc.context.util import register
from difftmc.constants import CHARGE_CHOICES


@register(name='charge')
class ChargeContextModel(ContextModel):
    def __init__(
        self,
        charge_choices: List[int]=CHARGE_CHOICES,
        **kwargs
    ):
        self.charge_choices = charge_choices # To start from 0

    def forward(self, batch: Batch) -> torch.Tensor:
        charge = batch.y[:, -1]
        charge = charge.long()
        charge = charge - min(self.charge_choices) # To start from 0
        one_hot = F.one_hot(charge, num_classes=len(self.charge_choices))
        return one_hot

    @property
    def context_node_nf(self):
        return len(self.charge_choices)
    
    def reverse(self, one_hot: torch.Tensor) -> torch.Tensor:
        charge = one_hot.argmax(dim=1)
        charge = charge + min(self.charge_choices)
        return charge
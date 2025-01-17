from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch import nn


class ContextModel(ABC):
    
    @abstractmethod
    def forward(self, *args, **kwargs) -> Optional[torch.Tensor]:
        pass
    
    @property
    @abstractmethod
    def context_node_nf(self) -> int:
        pass

    @property
    def init_params(self):
        return getattr(self, '_init_params')
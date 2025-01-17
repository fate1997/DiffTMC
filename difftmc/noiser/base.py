from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class NoiserOutput:
    alpha: torch.Tensor
    sigma: torch.Tensor
    
    gamma: torch.Tensor = None


class Noiser(nn.Module, ABC):
    @abstractmethod
    def forward(self, t: torch.Tensor) -> NoiserOutput:
        pass
    
    def forward_batch(
        self, 
        t: torch.Tensor, 
        batch: torch.Tensor
    ) -> NoiserOutput:
        output = self.forward(t)
        for attr, value in output.__dict__.items():
            if value is not None:
                setattr(output, attr, value[batch])
        return output
    
    @property
    def init_params(self):
        return getattr(self, '_init_params')
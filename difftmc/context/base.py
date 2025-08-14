from abc import ABC, abstractmethod
from typing import Optional, List, Union

import torch
from torch import nn
from torch_geometric.data import Batch

from difftmc.context.util import get_context_models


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


class ComposedContextModel(ContextModel):
    def __init__(self, names: List[str], context_models: List[ContextModel]):
        self.names = names
        self.context_models = context_models
    
    def forward(self, batch: Batch) -> torch.Tensor:
        return torch.cat([model.forward(batch) for model in self.context_models], dim=1)
    
    @property
    def context_node_nf(self):
        return sum([model.context_node_nf for model in self.context_models])


def get_context_model(*names, **kwargs) -> Union[ContextModel, ComposedContextModel]:
    context_models = get_context_models(*names, **kwargs)
    if len(context_models) == 1:
        return context_models[0]
    else:
        return ComposedContextModel(names, context_models)
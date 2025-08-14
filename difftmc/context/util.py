import typing
from typing import List

import torch
from torch_geometric.data import Batch

if typing.TYPE_CHECKING:
    from difftmc.context.base import ContextModel


AVAIL_CONTEXT = {}


def register(cls=None, *, name=None):
    """A decorator for registering model classes."""

    def _register(cls):
        if name is None:
            local_name = cls.__name__
        else:
            local_name = name
        if local_name in AVAIL_CONTEXT:
            raise ValueError(f'Already registered model with name: {local_name}')
        cls.name = local_name
        AVAIL_CONTEXT[local_name] = cls
        return cls

    if cls is None:
        return _register
    else:
        return _register(cls)


def get_context_models(*names, **kwargs) -> List['ContextModel']:
    try:
        context_models = [AVAIL_CONTEXT[name](**kwargs) for name in names]
    except KeyError:
        raise KeyError(f'Allowed context models: {list(AVAIL_CONTEXT.keys())}')
    return context_models
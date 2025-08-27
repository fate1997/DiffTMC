from collections import Counter
from typing import Dict, Union
from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np
import torch
from torch.distributions import Categorical

from .dataset import TMCDataset
from .util import NUM2ELEMENT


class Distr(ABC):
    @abstractmethod
    def sample(self, *args, **kwargs) -> torch.Tensor:
        pass


class NodeDistr(Distr):
    def __init__(self, histogram: Dict[int, int]):

        n_nodes = []
        prob = []
        nodes2idx = {}
        for i, nodes in enumerate(histogram):
            n_nodes.append(nodes)
            nodes2idx[nodes] = i
            prob.append(histogram[nodes])
        prob = np.array(prob)
        prob = prob/np.sum(prob)

        self.prob = torch.from_numpy(prob).float()
        self.n_nodes = torch.tensor(n_nodes)
        self.categorical = Categorical(self.prob)
        self.nodes2idx = nodes2idx
    
    @classmethod
    def from_dataset(cls, dataset: TMCDataset) -> 'NodeDistr':
        num_nodes = [data.num_nodes for data in dataset]
        histogram = Counter(num_nodes)
        return cls(dict(histogram))

    def sample(self, n_samples: int = 1) -> torch.Tensor:
        idx = self.categorical.sample((n_samples,))
        return self.n_nodes[idx]

    def log_prob(self, batch_n_nodes: torch.Tensor) -> torch.Tensor:
        assert len(batch_n_nodes.size()) == 1

        ids = [self.nodes2idx[i.item()] for i in batch_n_nodes]
        ids = torch.tensor(ids).to(batch_n_nodes.device)

        log_p = torch.log(self.prob + 1e-30).to(batch_n_nodes.device)
        log_probs = log_p[ids]

        return log_probs


class MetalWiseNodeDistr(Distr):
    """Create Node Distribution for Each Metal Atom"""
    def __init__(self, num_nodes: Dict[str, Dict[int, int]]):

        self.distrs = {}
        for metal in num_nodes:
            self.distrs[metal] = NodeDistr(num_nodes[metal])
    
    @classmethod
    def from_dataset(cls, dataset: TMCDataset) -> 'MetalWiseNodeDistr':
        num_nodes = defaultdict(Counter)
        for data in dataset:
            metal = data.z[0].item()
            metal = NUM2ELEMENT[metal]
            num_nodes[metal].update({data.num_nodes})
        return cls(dict(num_nodes))
    
    def sample(
        self, 
        n_samples: int = 1, 
        metal_type: Union[str, int] = 'Fe'
    ) -> torch.Tensor:
        if isinstance(metal_type, int):
            metal_type = NUM2ELEMENT[metal_type]
        return self.distrs[metal_type].sample(n_samples)


class MetalWiseChargeDistr(Distr):
    def __init__(self, charges: Dict[str, Dict[int, int]]):
        self.distrs = {}
        self.values = {}
        for metal in charges:
            print(set(charges[metal]))
            count = Counter(charges[metal])
            values, counts = zip(*count.items())
            prob = np.array(counts)
            prob = prob / prob.sum()
            self.distrs[metal] = Categorical(torch.from_numpy(prob).float())
            self.values[metal] = torch.tensor(values)
    
    @classmethod
    def from_dataset(cls, dataset: TMCDataset) -> 'MetalWiseChargeDistr':
        charges = defaultdict(list)
        for data in dataset:
            metal = data.z[0].item()
            metal = NUM2ELEMENT[metal]
            charges[metal].append(data.y[:, -1].item())
        return cls(dict(charges))

    def sample(
        self, 
        n_samples: int = 1, 
        metal_type: Union[str, int] = 'Fe'
    ) -> torch.Tensor:
        if isinstance(metal_type, int):
            metal_type = NUM2ELEMENT[metal_type]
        idx = self.distrs[metal_type].sample((n_samples,))
        return self.values[metal_type][idx]

class MetalDistr(NodeDistr):
    def __init__(self, histogram):
        super().__init__(histogram)
    
    @classmethod
    def from_dataset(cls, dataset):
        metal = Counter([data.z[0].item() for data in dataset])
        return cls(dict(metal))
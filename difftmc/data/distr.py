from collections import Counter
from typing import Dict

import numpy as np
import torch
from torch.distributions import Categorical

from .dataset import TMCDataset


class NodeDistr:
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
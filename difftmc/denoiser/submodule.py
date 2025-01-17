import torch
import torch.nn as nn
import math


class SinEmbedding(nn.Module):
    def __init__(
        self, 
        max_res: float = 15., 
        min_res: float = 15. / 2000., 
        div_factor: int = 4
    ):
        super().__init__()
        self.n_frequencies = int(math.log(max_res / min_res, div_factor)) + 1
        exp_part = torch.arange(self.n_frequencies) / max_res
        self.frequencies = 2 * math.pi * div_factor ** exp_part
        self.dim = len(self.frequencies) * 2

    def forward(self, x):
        x = torch.sqrt(x + 1e-8)
        emb = x * self.frequencies[None, :].to(x.device)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb.detach()
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from torch.nn import functional as F
from torch.nn.functional import logsigmoid, softplus
from torch_scatter import scatter_mean, scatter_sum

if TYPE_CHECKING:
    from .model import EDM

from difftmc.data.mol import Mol


@dataclass
class EDMSamplerOutput:
    x: torch.Tensor
    pos: torch.Tensor
    n: torch.Tensor
    batch: torch.Tensor
    traj: dict = None
    
    def get_mols(self) -> List[Mol]:
        num_nodes = scatter_sum(
            torch.ones_like(self.batch), self.batch, dim=0
        )
        x_lst = torch.split(self.x, num_nodes.tolist())
        pos_lst = torch.split(self.pos, num_nodes.tolist())
        n_lst = torch.split(self.n, num_nodes.tolist())
        return [
            Mol(x=x, pos=pos, z=n) for x, pos, n in zip(x_lst, pos_lst, n_lst)
        ]
    
    def get_traj_mols(self) -> List[List[Mol]]:
        num_nodes = scatter_sum(
            torch.ones_like(self.batch), self.batch, dim=0
        )
        traj_mols = []
        for p, x, n in zip(self.traj['p'], self.traj['x'], self.traj['n']):
            x_lst = torch.split(x, num_nodes.tolist())
            pos_lst = torch.split(p, num_nodes.tolist())
            n_lst = torch.split(n, num_nodes.tolist())
            traj_mols.append([
                Mol(x=x, pos=pos, z=n) for x, pos, n in zip(x_lst, pos_lst, n_lst)
            ])
        return list(map(list, zip(*traj_mols)))


class EDMSampler:
    def __init__(self, model: 'EDM'):
        self.model = model
    
    @torch.no_grad()
    def sample(
        self, 
        num_samples: int,
        context: torch.Tensor = None,
    ):
        model = self.model
        device = next(model.parameters()).device

        # 1. Sample the number of nodes for each molecule
        num_nodes = model.node_distr.sample(num_samples).to(device)
        total_nodes = num_nodes.sum().item()
        batch = torch.repeat_interleave(
            torch.arange(num_samples, device=device), num_nodes
        )
        edge_index = self._build_fully_connected_edges(num_nodes)
        
        # 2. Sample noise at t = T
        p_eps = torch.randn((total_nodes, 3), device=device)
        p_center = scatter_mean(p_eps, batch, dim=0)
        p = p_eps - p_center[batch]
        n_eps = torch.randn((total_nodes, 1), device=device)
        x_eps = torch.randn((total_nodes, model.num_atom_types), device=device)
        xn = torch.cat([x_eps, n_eps], dim=1)

        # 3. Sample p(z_s|z_t) iteratively from t = T to t = 0
        traj = {
            'p': [p_eps * model.norm_values.p], 
            'x': [F.one_hot((x_eps * model.norm_values.x).argmax(dim=1))], 
            'n': [n_eps * model.norm_values.n],
        }
        for s in reversed(range(model.timesteps)):
            s = torch.full((num_samples, 1), fill_value=s, device=device)
            t = s + 1
            s = s / model.timesteps
            t = t / model.timesteps
            p, xn, traj_s = self._sample_zs(s, t, p, xn, edge_index, batch, context)
            x, n = traj_s['xn'].split([model.num_atom_types, 1], dim=1)
            x = F.one_hot(torch.argmax(x, dim=1), model.num_atom_types)
            traj['p'].append(traj_s['p'] * model.norm_values.p)
            traj['x'].append(x * model.norm_values.x)
            traj['n'].append(n * model.norm_values.n)
        
        # 4. Sample x from p(x|z_0)
        p, x, n = self._sample_x(p, xn, edge_index, batch, context)
        traj['p'].append(p)
        traj['x'].append(x)
        traj['n'].append(n)
        
        return EDMSamplerOutput(x=x, pos=p, n=n, batch=batch, traj=traj)

    def _sample_zs(
        self,
        s: torch.Tensor,
        t: torch.Tensor,
        p: torch.Tensor,
        xn: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        context: torch.Tensor = None,
    ):
        model = self.model
        device = p.device
        
        noise_s = model.noiser.forward_batch(s, batch)
        noise_t = model.noiser.forward_batch(t, batch)
        sigma_s, gamma_s = noise_s.sigma, noise_s.gamma
        sigma_t, gamma_t = noise_t.sigma, noise_t.gamma
        
        # 1. sigma_{t|s}^2 See https://arxiv.org/abs/2107.00630 Eq. 63
        sigma_ts2 = -torch.expm1(softplus(gamma_s) - softplus(gamma_t))
        sigma_ts = sigma_ts2.sqrt()
        
        # 2. alpha_{t|s} = alpha_t / alpha_s
        log_alpha_ts2 = logsigmoid(-gamma_t) - logsigmoid(-gamma_s)
        alpha_ts = torch.exp(0.5 * log_alpha_ts2)

        # 3. Calculate mu and sigma for p(z_s|z_t)
        # See Eq. (29) in https://arxiv.org/abs/2107.00630
        p_eps, xn_eps = model.denoiser(t, p, xn, edge_index, context, batch)
        z_eps = torch.cat([p_eps, xn_eps], dim=1)
        z = torch.cat([p, xn], dim=1)
        mu = z / alpha_ts - (sigma_ts2 / alpha_ts / sigma_t) * z_eps
        sigma = sigma_ts * sigma_s / sigma_t
        
        p_noise = torch.randn(p.size(), device=device)
        p_center = scatter_mean(p_noise, batch, dim=0)
        p_noise -= p_center[batch]
        xn_noise = torch.randn(xn.size(), device=device)
        noise = torch.cat([p_noise, xn_noise], dim=1)
        z_s = mu + sigma * noise
        
        p_zs, xn_zs = z_s.split([p.size(1), xn.size(1)], dim=1)
        p_zs_center = scatter_mean(p_zs, batch, dim=0)
        p_zs -= p_zs_center[batch]
        return p_zs, xn_zs, {'p': p_eps, 'xn': xn_eps}
    
    def _sample_x(
        self,
        p: torch.Tensor,
        xn: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        context: torch.Tensor = None,
    ):
        model = self.model
        device = p.device
        batch_size = batch.max().item() + 1
        zeros = torch.zeros(batch_size, 1, device=device)
        zero_output = model.noiser.forward_batch(zeros, batch)
        p_eps, xn_eps = model.denoiser(zeros, p, xn, edge_index, context, batch)
        
        mu_x = 1 / zero_output.alpha * (p - zero_output.sigma * p_eps)
        sigma_x = torch.exp(zero_output.gamma * 0.5) # EDM Eq. (19)
        p_noise = model.sample_pos_noise(p.size(), device, batch=batch)
        p_rec = mu_x + sigma_x * p_noise
        
        # Un-normalize p, x, n
        p = p_rec * model.norm_values.p
        x, n = xn.split([model.num_atom_types, 1], dim=1)
        x *= model.norm_values.x
        n *= model.norm_values.n
        
        x = F.one_hot(torch.argmax(x, dim=1), model.num_atom_types)
        
        return p, x, n
    
    def _build_fully_connected_edges(self, num_nodes: torch.Tensor):
        edge_index = []
        offset = 0
        for num in num_nodes:
            edge = torch.combinations(
                torch.arange(offset, offset + num, device=num_nodes.device), r=2
            )
            edge_index.extend(edge)
            offset += num
        
        forward_edges = torch.stack(edge_index).T
        reversed_edges = torch.stack([forward_edges[1], forward_edges[0]])
        return torch.cat([forward_edges, reversed_edges], dim=1)

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

import torch
from torch.nn import functional as F
from torch.nn.functional import logsigmoid, softplus
from torch_scatter import scatter_add, scatter_mean, scatter_sum

if TYPE_CHECKING:
    from .model import EDM

from difftmc.data.mol import TMC
from difftmc.visualizer import visualize_traj
from difftmc.guidance.base import Guidance, IdentityGuidance, GuidanceOutput


@dataclass
class EDMSamplerOutput:
    x: torch.Tensor
    pos: torch.Tensor
    batch: torch.Tensor
    traj: dict = None
    metadata: dict = None
    unique_atom_nums: torch.Tensor = None
    
    def __post_init__(self):
        # Move all tensors to cpu
        self.x = self.x.cpu()
        self.pos = self.pos.cpu()
        self.batch = self.batch.cpu()
        if self.traj is not None:
            for k, v in self.traj.items():
                for i, traj in enumerate(v):
                    v[i] = traj.cpu()
                self.traj[k] = v
        if self.metadata is not None:
            for k, v in self.metadata.items():
                self.metadata[k] = v.cpu()
        if self.unique_atom_nums is not None:
            self.unique_atom_nums = self.unique_atom_nums.cpu()
    
    @property
    def mols(self) -> List[TMC]:
        num_nodes = scatter_sum(
            torch.ones_like(self.batch), self.batch, dim=0
        )
        x_lst = torch.split(self.x, num_nodes.tolist())
        pos_lst = torch.split(self.pos, num_nodes.tolist())
        if self.metadata is not None:
            z = self.metadata['z']
            ligand_mask = self.metadata['ligand_mask']
            z_lst = torch.split(z, num_nodes.tolist())
            ligand_mask_lst = torch.split(ligand_mask, num_nodes.tolist())
            tmcs = [
                    TMC(x=x, pos=pos, z=z, ligand_mask=ligand_mask) 
                    for x, pos, z, ligand_mask in \
                    zip(x_lst, pos_lst, z_lst, ligand_mask_lst)
                ]
            self._update_atom_num(tmcs, from_attr='x')
        else:
            tmcs = [TMC(x=x, pos=pos) for x, pos in zip(x_lst, pos_lst)]
            self._update_atom_num(tmcs, from_attr='x')
        return tmcs
    
    @property
    def mol_trajs(self) -> List[List[TMC]]:
        num_nodes = scatter_sum(
            torch.ones_like(self.batch), self.batch, dim=0
        )
        traj_mols = []
        for p, x in zip(self.traj['p'], self.traj['x']):
            x_lst = torch.split(x, num_nodes.tolist())
            pos_lst = torch.split(p, num_nodes.tolist())
            tmcs = [TMC(x=x, pos=pos) for x, pos in zip(x_lst, pos_lst)]
            self._update_atom_num(tmcs, from_attr='x')
            traj_mols.append(tmcs)
        return list(map(list, zip(*traj_mols)))
    
    def view_mol(self, idx: int=0):
        mol = self.mols[idx]
        mol.show()
    
    def view_traj(self, idx: int=0, interval: int=100):
        atom_num = [mol.atom_num for mol in self.mol_trajs[idx]]
        pos = [mol.pos for mol in self.mol_trajs[idx]]
        return visualize_traj(atom_num, pos, interval)
    
    def _update_atom_num(self, tmcs: List[TMC], from_attr:str = 'xz'):
        for tmc in tmcs:
            tmc.update_atom_num(from_attr, self.unique_atom_nums)


class EDMSampler:
    def __init__(self, model: 'EDM'):
        self.model = model
    
    @torch.no_grad()
    def sample(
        self, 
        data: TMC,
        guidance: Optional[Guidance] = None,
        context: torch.Tensor = None,
        save_traj: bool = False,
    ):
        if guidance is None:
            guidance = IdentityGuidance()
        
        model = self.model
        device = next(model.parameters()).device
        batch = data.batch
        ligand_mask = data.ligand_mask
        batch_size = data.batch.max().item() + 1
        
        # 1. Normalize p, x, n
        p = data.pos / model.norm_values.p
        x = data.x / model.norm_values.x
        px = torch.cat([p, x], dim=1)
        assert scatter_add(p*(1-ligand_mask), batch, dim=0).mean() < 1e-5
        
        # 2. Sample p(z_T)
        p_mean = scatter_add(p * (1 - ligand_mask), batch, dim=0) / \
                 scatter_add((1 - ligand_mask), batch, dim=0)
        x_mean = torch.zeros((batch_size, x.size(-1)),device=x.device)
        mu_px = torch.cat([p_mean, x_mean], dim=1)[batch]
        sigma = torch.ones((batch_size, 1), device=x.device)
        z = self.sample_normal(mu_px, ligand_mask, sigma, batch)
        z = px * (1 - ligand_mask) + z * ligand_mask
        p, x = z.split([3, model.num_atom_types], dim=1) # at t=T

        # 3. Sample p(z_s|z_t) iteratively from t = T to t = 0
        metadata = {}
        if save_traj:
            p_traj = p.clone()
            x_traj = x.clone()
            if hasattr(guidance, '_post_process'):
                metadata = {
                    'initial_p': p.clone(),
                    'initial_x': x.clone(),
                }
                p_traj, x_traj, _, _ = guidance._post_process(
                    p_traj, x_traj, ligand_mask, batch
                )
            p_traj = p_traj * model.norm_values.p
            x_traj = F.one_hot(
                torch.argmax(x_traj * model.norm_values.x, dim=1), 
                model.num_atom_types
            )
            traj = {
                'p': [p_traj], 
                'x': [x_traj], 
            }
        else:
            traj = None
        for s in reversed(range(0, model.timesteps)):
            s = torch.full((batch_size, 1), fill_value=s, device=device)
            t = s + 1
            s = s / model.timesteps
            t = t / model.timesteps
            p, x = self._sample_zs(
                s, t, p, x, batch, ligand_mask, context, guidance
            )
            assert scatter_add(p*(1-ligand_mask), batch, dim=0).mean() < 1e-5
            
            if save_traj:
                x_traj = x.clone()
                p_traj = p.clone()
                if hasattr(guidance, '_post_process'):
                    p_traj, x_traj, _, _ = guidance._post_process(
                        p_traj, x, ligand_mask, batch
                    )
                x_traj = F.one_hot(torch.argmax(x_traj, dim=1), model.num_atom_types)
                traj['p'].append(p_traj * model.norm_values.p)
                traj['x'].append(x_traj * model.norm_values.x)
        
        # 4. Sample x from p(x|z_0)
        p, x = self._sample_x(p, x, batch, ligand_mask, context)
        if hasattr(guidance, '_post_process'):
            p, x, ligand_mask, batch = guidance._post_process(
                p, x, ligand_mask, batch
            )
            z = torch.zeros_like(ligand_mask.squeeze(-1)).long()
            z[0] = data.z[0]
            data.z = z
        
        if save_traj:
            traj['p'].append(p)
            traj['x'].append(x)
        
        metadata.update({
            'ligand_mask': ligand_mask,
            'z': data.z,
        })
        return EDMSamplerOutput(
            x=x, 
            pos=p, 
            batch=batch, 
            traj=traj, 
            metadata=None,
            unique_atom_nums=model.unique_atom_types
        )

    def _sample_zs(
        self,
        s: torch.Tensor,
        t: torch.Tensor,
        p: torch.Tensor,
        x: torch.Tensor,
        batch: torch.Tensor,
        ligand_mask: torch.Tensor,
        context: torch.Tensor = None,
        guidance: Optional[Guidance] = None,
    ):
        model = self.model
        z = torch.cat([p, x], dim=1)
        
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
        
        # 3. Apply guidance
        score_p_guidance = 0.0
        with torch.enable_grad():
            p = p.detach().clone()
            p.requires_grad = True
            x_t = x
            ligand_mask_t = ligand_mask
            batch_t = batch
            
            guidance_output: GuidanceOutput = guidance(
                p=p,
                x=x_t,
                ligand_mask=ligand_mask_t,
                batch=batch_t,
                t=t
            )
            p_t = guidance_output.p
            x_t = guidance_output.x
            ligand_mask_t = guidance_output.ligand_mask
            batch_t = guidance_output.batch
            energy_p = guidance_output.energy
            #!TODO: Directly use the recovered p_0 and x_0 to the coordination guidance
            if torch.isclose(energy_p, torch.tensor(0.0, device=p.device)) or t[0].item() >= 0.5: #
                grad_p = torch.zeros_like(p)
            else:
                grad_p = -torch.autograd.grad(energy_p, p)[0]
            score_p_guidance = grad_p * ligand_mask
            
            # Detect when the guidance changes the number of atoms (symmetry)
            if p_t.shape[0] != p.shape[0]:
                p_eps_hat, x_eps_hat = model.denoiser(
                    t, p_t, x_t, 
                    atom_mask=ligand_mask_t, 
                    context=context, 
                    batch=batch_t
                )
                p_eps_hat = p_eps_hat[:p.shape[0]]
                x_eps_hat = x_eps_hat[:p.shape[0]]
                score_p_guidance = score_p_guidance[:p.shape[0]]
            else:
                with torch.no_grad():
                    p_eps_hat, x_eps_hat = model.denoiser(
                        t, p_t, x_t, 
                        atom_mask=ligand_mask_t, 
                        context=context, 
                        batch=batch_t
                    )
        
        # 4. Compute score
        p_eps_hat = p_eps_hat * ligand_mask
        x_eps_hat = x_eps_hat * ligand_mask

        score_p = - p_eps_hat / sigma_t
        score_x = - x_eps_hat / sigma_t
        score_p = score_p + score_p_guidance
        # print(f't: {t[0].item():.4f}, energy_p: {energy_p.item():.4f}, score_p: {score_p.mean().item():.4f}, score_p_guidance: {score_p_guidance.mean().item():.4f}')
        score = torch.cat([score_p, score_x], dim=1)
        
        # 5. Update positions and atom types
        mu = z / alpha_ts + (sigma_ts2 / alpha_ts) * score
        sigma = sigma_ts * sigma_s / sigma_t
        
        z_s = self.sample_normal(mu, ligand_mask, sigma, batch)
        z_s = z * (1 - ligand_mask) + z_s * ligand_mask
        p_zs, x_zs = z_s.split([p.size(1), x.size(1)], dim=1)
        p_zs = p_zs.detach()

        return p_zs, x_zs
    
    def _sample_x(
        self,
        p: torch.Tensor,
        x: torch.Tensor,
        batch: torch.Tensor,
        ligand_mask: torch.Tensor,
        context: torch.Tensor = None,
    ):
        model = self.model
        device = p.device
        batch_size = batch.max().item() + 1
        px = torch.cat([p, x], dim=1)
        
        zeros = torch.zeros(batch_size, 1, device=device)
        zero_output = model.noiser.forward_batch(zeros, batch)
        p_eps_hat, x_eps_hat = model.denoiser(
            zeros, p, x, atom_mask=ligand_mask, context=context, batch=batch
        )
        px_eps_hat = torch.cat([p_eps_hat, x_eps_hat], dim=1)
        px_eps_hat *= ligand_mask
        
        mu_x = 1 / zero_output.alpha * (px - zero_output.sigma * px_eps_hat)
        sigma_x = torch.exp(zero_output.gamma * 0.5) # EDM Eq. (19)
        px_eps = self.sample_normal(mu_x, ligand_mask, sigma_x, batch)
        px = px_eps * ligand_mask + px * (1 - ligand_mask)
        
        p, x = px.split([p.size(1), x.size(1)], dim=1)
        
        # Un-normalize p, x, n
        p = p * model.norm_values.p
        x = x * model.norm_values.x
        
        x = F.one_hot(torch.argmax(x, dim=1), model.num_atom_types)
        
        return p, x
    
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
    
    def sample_normal(self, mu_pxn, ligand_diff, sigma, batch_seg):
        pxn_noise = torch.randn_like(mu_pxn) * ligand_diff
        out_pxn = mu_pxn + sigma[batch_seg] * pxn_noise
        return out_pxn

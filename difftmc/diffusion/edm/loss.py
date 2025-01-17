from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch.distributions import Normal, kl_divergence
from torch_scatter import scatter_add, scatter_mean

from difftmc.noiser import NoiserOutput

if TYPE_CHECKING:
    from .model import EDM


@dataclass(frozen=True)
class EDMPredictionOutput:
    x_eps_true: torch.Tensor
    n_eps_true: torch.Tensor
    p_eps_true: torch.Tensor
    
    x_eps_pred: torch.Tensor
    n_eps_pred: torch.Tensor
    p_eps_pred: torch.Tensor
    
    x: torch.Tensor
    n: torch.Tensor
    p: torch.Tensor
    
    x_zt: torch.Tensor
    n_zt: torch.Tensor
    p_zt: torch.Tensor
    
    noiser_output: NoiserOutput
    p_freedom: torch.Tensor
    num_nodes: torch.Tensor


class EDMLoss:
    def __init__(self, model: 'EDM'):
        self.model = model
    
    def __call__(
        self,
        x: torch.Tensor,
        n: torch.Tensor,
        p: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        return_parts: bool = False,
        context: torch.Tensor = None,
        mode: Literal['l2', 'nll'] = 'l2',
    ) -> float:
        """Calculate the loss for the EDM model.
        
        Args:
            x (torch.Tensor): The input atom features. In EDM, this is the 
                one-hot encoded atom type. Shape: [n_nodes, n_atom_types]
            n (torch.Tensor): The integer index of the atom type.
                Shape: [n_nodes, 1]
            p (torch.Tensor): The positions of the atoms. Shape: [n_nodes, 3]
            edge_index (torch.Tensor): The edge indices of the graph.
                Shape: [2, n_edges]
            batch (torch.Tensor): The batch indices of the atoms.
                Shape: [n_nodes]
            context (torch.Tensor, optional): The context tensor.
                Shape: [batch_size, context_node_nf]
            mode (str): The mode of the loss function. Must be either 'l2' or 
                'nll'. Typically, 'l2' is used for training and 'nll' is used 
                for evaluation.
        Returns:
            loss (float): The loss for the EDM model.
        """
        assert mode in ['l2', 'nll'], "Mode must be either 'l2' or 'nll'."
        model = self.model
        
        # 1. Normalize the input data
        p = p / model.norm_values.p
        x = x / model.norm_values.x
        n = n / model.norm_values.n
        
        # 2. Sample a random timestep t and get its previous timestep s
        lowest_t = 0 if mode == 'l2' else 1
        batch_size = batch.max().item() + 1
        t = torch.randint(
            lowest_t, model.timesteps + 1, size=(batch_size, 1), device=x.device
        ).float()
        s = t - 1
        t = t / model.timesteps
        s = s / model.timesteps
        t_is_zero = (t == 0).float().squeeze(1)
        
        # 3. Get the prediction output at timestep t
        output = self.step(t, x, n, p, edge_index, batch, context)

        # 4. Calculate the loss for t > 1. Calculate the weight first, which 
        # is shown in Eq. (17) in the paper. Then calculate the loss.
        gamma_s = model.noiser.forward(s).gamma
        gamma_t = scatter_mean(output.noiser_output.gamma, batch, dim=0)
        snr_weight = (gamma_t - gamma_s).exp() - 1 if mode == 'nll' else 1
        loss_t = self._loss_t(output, batch, mode)
        loss_t = loss_t * snr_weight * 0.5
        
        # 5. Calculate the rest loss terms for 'l2' and 'nll' modes
        kl_loss = self._kl_loss(output, batch)
        if mode == 'l2':
            loss_t0 = self._loss_t0(output, batch, mode)
            loss_t = loss_t * (1 - t_is_zero)
            loss_t0 = loss_t0 * t_is_zero
            loss = loss_t + loss_t0 + kl_loss
        else:
            t0 = torch.zeros_like(t)
            zero_output = self.step(t0, x, n, p, edge_index, batch, context)
            loss_t0 = self._loss_t0(zero_output, batch, mode)
            gamma0 = scatter_mean(zero_output.noiser_output.gamma, batch, dim=0)
            freedom = zero_output.p_freedom
            const = -0.5 * freedom * (gamma0 - torch.log(torch.pi * 2))
            delta_logp = freedom * torch.log(model.norm_values.p)
            loss = loss_t + loss_t0 + const + delta_logp + kl_loss
        loss -= model.node_distr.log_prob(output.num_nodes)
        if return_parts:
            return loss.mean(), {
                'loss_t': loss_t.mean(),
                'loss_t0': loss_t0.mean(),
                'kl_loss': kl_loss.mean(),
            }
        return loss.mean()
    
    def step(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
        n: torch.Tensor,
        p: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        context: torch.Tensor = None,
    ) -> EDMPredictionOutput:
        device = p.device
        n = n.unsqueeze(1)
        model = self.model
        
        # 1. Sample noise
        p_eps = torch.randn(p.size(), device=device)
        p_center = scatter_mean(p_eps, batch, dim=0)
        p_eps -= p_center[batch]
        n_eps = torch.randn(n.size(), device=device)
        x_eps = torch.randn(x.size(), device=device)
        
        # 2. Obtain the noisy data z_t ~ N(alpha_t * x, sigma_t)
        noiser_output = model.noiser.forward_batch(t, batch)
        p_zt = noiser_output.alpha * p + noiser_output.sigma * p_eps
        x_zt = noiser_output.alpha * x + noiser_output.sigma * x_eps
        n_zt = noiser_output.alpha * n + noiser_output.sigma * n_eps
        h = torch.cat([x_zt, n_zt], dim=1)
        
        # 3. Predict noise by the denoiser
        p_pred, h_pred = model.denoiser(t, p_zt, h, edge_index, context, batch)
        x_pred, n_pred = h_pred.split([x.size(1), n.size(1)], dim=1)
        
        # 4. Compute position freedom
        num_nodes = scatter_add(batch.new_ones(batch.size()), batch, dim=0)
        p_freedom = (num_nodes - 1) * p.size(1)
        
        return EDMPredictionOutput(
            x_eps_true=x_eps, n_eps_true=n_eps, p_eps_true=p_eps,
            x_eps_pred=x_pred, n_eps_pred=n_pred, p_eps_pred=p_pred,
            x=x, n=n, p=p,
            x_zt=x_zt, n_zt=n_zt, p_zt=p_zt,
            noiser_output=noiser_output,
            p_freedom=p_freedom,
            num_nodes=num_nodes,
        )
    
    def _loss_t(
        self, 
        output: 'EDMPredictionOutput', 
        batch: torch.Tensor,
        mode: Literal['l2', 'nll'] = 'l2',
    ) -> torch.Tensor:
        """Calculate the loss at timestep t (t > 0). See Eq (17) in the paper.
        """
        pxn_true = torch.cat(
            [output.p_eps_true, output.x_eps_true, output.n_eps_true], dim=1
        )
        pxn_pred = torch.cat(
            [output.p_eps_pred, output.x_eps_pred, output.n_eps_pred], dim=1
        )
        num_nodes = output.num_nodes
        loss = self._calc_batch_mse(pxn_pred, pxn_true, batch, num_nodes, mode)
        loss *= (self.model.timesteps + 1) if mode == 'nll' else 1
        return loss
    
    def _loss_t0(
        self,
        output: 'EDMPredictionOutput', 
        batch: torch.Tensor,
        mode: Literal['l2', 'nll'] = 'l2',
    ) -> torch.Tensor:
        """Calculate the loss at timestep t = 0.
        """
        model = self.model
        # 1. Rescale sigma for the atom types and one-hot encoded atom types
        sigma_n = output.noiser_output.sigma * model.norm_values.n
        sigma_x = output.noiser_output.sigma * model.norm_values.x

        # 2. Calculate the loss_t0 for the positions. See Eq. (19) in the paper.
        loss_t0_p = self._calc_batch_mse(
            output.p_eps_pred, output.p_eps_true, batch, output.num_nodes, mode
        ) * 0.5

        # 3. Calculate the loss_t0 for the atom type integers. See Eq. (18).
        n_true = torch.round(output.n * model.norm_values.n).long()
        n_pred = output.n_zt * model.norm_values.n
        n_diff = n_true - n_pred
        lower, upper = n_diff - 0.5, n_diff + 0.5
        normal = Normal(0, sigma_n)
        loss_t0_n = torch.log(normal.cdf(upper) - normal.cdf(lower) + 1e-10)
        loss_t0_n = scatter_add(loss_t0_n.sum(-1), batch, dim=0) * -1
        
        # 4. Calculate the loss_t0 for the one-hot encoded atom types. Similar
        # to the atom type loss, but should be normalized over categories.
        x_true = output.x * model.norm_values.x
        x_pred = output.x_zt * model.norm_values.x
        x_diff = x_pred - 1 # Due to one-hot encoded
        normal = Normal(0, sigma_x)
        lower, upper = x_diff - 0.5, x_diff + 0.5
        log_x = torch.log(normal.cdf(upper) - normal.cdf(lower) + 1e-10)
        
        log_norm = torch.logsumexp(log_x, dim=1, keepdim=True)
        log_x = log_x - log_norm
        loss_t0_x = scatter_add((log_x * x_true).sum(-1), batch, dim=0) * -1
        
        return loss_t0_p + loss_t0_n + loss_t0_x
    
    def _kl_loss(
        self,
        output: 'EDMPredictionOutput',
        batch: torch.Tensor,
    ) -> torch.Tensor:
        p = output.p
        xn = torch.cat([output.x, output.n], dim=1)
        model = self.model
        
        # 1. Compute mu and sigma for z_T ~ N(mu, sigma)
        batch_size = batch.max().item() + 1
        ones = torch.ones(batch_size, 1, device=p.device)
        noiser_output = model.noiser.forward_batch(ones, batch)
        p_mu, p_sigma = p * noiser_output.alpha, noiser_output.sigma
        xn_mu, xn_sigma = xn * noiser_output.alpha, noiser_output.sigma
        
        # 2. Compute the KL divergence for atom types
        standard_normal = Normal(0, 1)
        kl_xn = kl_divergence(Normal(xn_mu, xn_sigma), standard_normal)
        kl_xn = scatter_add(kl_xn.sum(-1), batch, dim=0)

        # 3. Compute the KL divergence for positions. See Apendix A in the paper.
        #!To be considered the difference below
        # kl_p = kl_divergence(Normal(p_mu, p_sigma), standard_normal)
        # kl_p = scatter_add(kl_p.sum(-1), batch, dim=0) * output.p_freedom
        mu_norm2 = scatter_add((p_mu ** 2).sum(-1), batch, dim=0)
        p_sigma = p_sigma[0]
        term1 = output.p_freedom * torch.log(1 / p_sigma)
        term2 = 0.5 * (output.p_freedom * p_sigma ** 2 + mu_norm2)
        kl_p = term1 + term2 - 0.5 * output.p_freedom
        return kl_xn + kl_p

    #!Might be removed if `F.mse_loss` is OK.
    def _calc_batch_mse(
        self,
        pred: torch.Tensor,
        true: torch.Tensor,
        batch: torch.Tensor,
        num_nodes: torch.Tensor = None,
        mode: Literal['l2', 'nll'] = 'l2',
    ) -> torch.Tensor:
        loss = scatter_add(((pred - true) ** 2).sum(-1), batch, dim=0)
        if mode == 'l2':
            #!Need to be revisted to see whether `max()` is necessary
            #!Need to be revisted to see why not use pred.size(1)
            denom = num_nodes.max() * (3 + self.model.num_atom_types + 1)
            loss /= denom
        return loss

        
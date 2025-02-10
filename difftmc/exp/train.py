import logging
import os
import sys
from copy import deepcopy

import torch
from torch import nn
from torch_geometric.loader import DataLoader

from difftmc.exp.util import EMA, Queue, gradient_clipping


class Trainer:
    def __init__(
        self,
        name: str,
        out_dir: str,
        model: nn.Module,
        lr: float,
        num_epochs: int,
        restore_from: str = None,
        save_every: int = 10,
        clip_grad: bool = True,
        logger: logging.Logger = None,
        report_every: int = 1,
        ema_decay: float = 0.0,
        device: torch.device = 'cpu',
    ):
        self.name = name
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.ckpt_dir = os.path.join(out_dir, 'ckpt')
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.save_every = save_every
        self.report_every = report_every
        self.lr = lr
        self.num_epochs = num_epochs
        self.device = device
        self.logger = logger if logger is not None else self.default_logger
        self.model = model
        if restore_from is not None:
            self.model.load_state_dict(torch.load(restore_from))
        
        self.ema = EMA(ema_decay) if ema_decay > 0 else None
        self.model_ema = deepcopy(self.model) if self.ema is not None else None
        
        self.clip_grad = clip_grad
        self.gradnorm_queue = Queue()
        self.gradnorm_queue.add(3000)
    
    @property
    def default_logger(self) -> logging.Logger:
        path = os.path.join(self.out_dir, f'{self.name}.log')
        logging.basicConfig(level=logging.INFO,
                            format='%(asctime)s: %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S',
                            handlers=[logging.FileHandler(path),
                                      logging.StreamHandler(sys.stdout)])
        return logging.getLogger(self.name)        
        
    @property
    def default_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.lr,
            amsgrad=True,
            weight_decay=1e-12
        )
    
    def step(
        self,
        ith_epoch: int,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer = None,
    ) -> float:
        self.model.train()
        self.model.to(self.device)
        self.model_ema.to(self.device)

        if optimizer is None:
            optimizer = self.default_optimizer
        
        n_steps = len(loader)
        loss_sum = 0
        loss_t_sum = 0
        loss_t0_sum = 0
        kl_loss_sum = 0
        for i, batch in enumerate(loader):
            batch = batch.to(self.device)
            optimizer.zero_grad()
            loss, loss_parts = self.model(batch, mode='l2', return_parts=True)
            loss.backward()
            if self.clip_grad:
                grad_norm = gradient_clipping(self.model, self.gradnorm_queue)
            else:
                grad_norm = 0.
            optimizer.step()
            if self.ema is not None:
                self.ema.update_model_average(self.model_ema, self.model)
            loss_sum += loss.item()
            loss_t_sum += loss_parts['loss_t'].item()
            loss_t0_sum += loss_parts['loss_t0'].item()
            kl_loss_sum += loss_parts['kl_loss'].item()
            if (i + 1) % self.report_every == 0:
                self.logger.info(
                    f'[{ith_epoch}/{self.num_epochs}]'
                    f'[{i + 1}/{n_steps}] '
                    f'[loss: {loss.item():.2f}]'
                    f'[grad_norm: {grad_norm:.1f}]'
                )
        return loss_sum / n_steps, {
            'loss_t': loss_t_sum / n_steps,
            'loss_t0': loss_t0_sum / n_steps,
            'kl_loss': kl_loss_sum / n_steps,
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
    ):
        self.logger.info('Start training')
        for ith_epoch in range(self.num_epochs):
            loss, loss_parts = self.step(ith_epoch, train_loader)
            self.logger.info(
                f'[{ith_epoch}/{self.num_epochs}][Loss: {loss:.3f}]'
                f'[T: {loss_parts["loss_t"]:.3f}]'
                f'[T0: {loss_parts["loss_t0"]:.3f}]'
                f'[KL: {loss_parts["kl_loss"]:.3f}]'
            )
            if (ith_epoch) % self.save_every == 0:
                save_path = os.path.join(
                    self.ckpt_dir, f'{self.name}_{ith_epoch}.pt'
                )
                self.model_ema.write(save_path)
                self.logger.info(f'Saved model to {save_path}')
        save_path = os.path.join(self.ckpt_dir, f'{self.name}.pt')
        self.model_ema.write(save_path)
        self.logger.info(f'Saved model to {save_path}')

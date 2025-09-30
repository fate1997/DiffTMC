import logging
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, r2_score
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MLP, radius_graph
from torch_scatter import scatter_add

from difftmc.context import PropertyContextModel
from difftmc.denoiser.gvp import GVPNetwork
from difftmc.denoiser.submodule import DenseLayer


class PropPredGVP(nn.Module):
    def __init__(
        self, 
        in_node_nf: int, 
        hidden_nf: int = 64, 
        n_layers: int = 4, 
        attention: bool = False,
        drop_rate: float = 0.0,
        normalization_factor: float = 100
    ):
        super().__init__()
        self.h_embedding = DenseLayer(in_node_nf, hidden_nf, activation='silu')
        self.gvp = GVPNetwork(
            in_dims=(hidden_nf, 0),
            out_dims=(hidden_nf, 1),
            hidden_dims=(hidden_nf, hidden_nf//2),
            drop_rate=drop_rate,
            vector_gate=True,
            num_layers=n_layers,
            attention=attention,
            normalization_factor=normalization_factor,
        )
        self.pred_head = DenseLayer(hidden_nf, 1)
        
    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
    ):
        edge_index = radius_graph(pos, r=1e+50, batch=batch, max_num_neighbors=100)
        h = self.h_embedding(h)
        h_final, _ = self.gvp(h, pos, edge_index)
        h_graph = scatter_add(h_final, batch, dim=0)
        y_pred = self.pred_head(h_graph)
        return y_pred


def train_val(
    model: PropPredGVP,
    context_model: PropertyContextModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    training: bool = True,
) -> float:
    loss_sum = 0.0
    total_num = 0
    for i, data in enumerate(loader):
        if training:
            model.train()
            optimizer.zero_grad()
        else:
            model.eval()
        data = data.to(device)
        pred_label = model(data.x.float(), data.pos, data.batch)
        y = data.y[:, context_model.prop_ids]
        true_label = context_model.normalizer.normalize(y)

        loss = nn.MSELoss()(pred_label, true_label)
        if training:
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * y.shape[0]
        total_num += y.shape[0]
    loss_sum /= total_num
    return loss_sum
    

def train_prop(
    model: PropPredGVP,
    context_model: PropertyContextModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int = 1000,
    out_dir: str = './results',
    lr: float = 1e-3,
    task_name: str = 'HL_Gap',
    device: str = 'cuda',
):
    out_dir = os.path.join(out_dir, task_name)
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Set up the logger
    path = os.path.join(out_dir, f'trainer.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.FileHandler(path), logging.StreamHandler(sys.stdout)]
    )
    logger = logging.getLogger(task_name)
    
    # 2. Set up the optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=1e-16
    )
    
    # 3. Start training
    logger.info(f'Starting training {task_name}')
    model = model.to(device)
    model.train()
    best_val_loss = float('inf')
    for epoch in range(num_epochs):
        train_loss = train_val(model, context_model, train_loader, optimizer, device, training=True)
        with torch.no_grad():
            val_loss = train_val(model, context_model, val_loader, optimizer, device, training=False)
        logger.info(f'Epoch {epoch+1}/{num_epochs}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(out_dir, f'{task_name}.pt'))
            logger.info(f'Saved model at epoch {epoch+1} with val loss {val_loss:.4f}')
    
    # 4. Test the model
    model.load_state_dict(torch.load(os.path.join(out_dir, f'{task_name}.pt')))
    names = []
    y_true_list = []
    y_pred_list = []
    for data in test_loader:
        data = data.to(device)
        pred_label = model(data.x.float(), data.pos, data.batch)
        y = data.y[:, context_model.prop_ids]
        
        pred_label = context_model.normalizer.denormalize(pred_label)
        y = context_model.normalizer.denormalize(y)
        
        y_true_list.append(y.detach().cpu().numpy())
        y_pred_list.append(pred_label.detach().cpu().numpy())
        names.append(data.name)
    
    y_true = np.concatenate(y_true_list, axis=0).flatten()
    y_pred = np.concatenate(y_pred_list, axis=0).flatten()
    
    # 5. Save the results
    df = pd.DataFrame({
        'name': names,
        'y_true': y_true,
        'y_pred': y_pred,
    })
    df.to_csv(os.path.join(out_dir, f'{task_name}_results.csv'), index=False)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    logger.info(f'Test MAE: {mae:.4f}, R2: {r2:.4f}')
    logger.info('Training finished.')
    return model
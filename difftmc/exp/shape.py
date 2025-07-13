import logging
import os
import sys

import numpy as np
import pandas as pd
import torch
from torchmetrics.classification import MulticlassAccuracy, MulticlassAUROC
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MLP, radius_graph
from torch_scatter import scatter_add

from difftmc.denoiser.gvp import GVPNetwork
from difftmc.denoiser.submodule import DenseLayer
from difftmc.constants import SHAPE_LIST


class ShapePredGVP(nn.Module):
    def __init__(
        self, 
        in_node_nf: int, 
        hidden_nf: int = 64, 
        n_layers: int = 4,
        n_classes: int = len(SHAPE_LIST),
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
        self.pred_head = DenseLayer(hidden_nf, n_classes)
        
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
    model: ShapePredGVP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    training: bool = True,
) -> float:
    loss_sum = 0.0
    total_num = 0
    acc = MulticlassAccuracy(num_classes=len(SHAPE_LIST)).to(device)
    for i, data in enumerate(loader):
        if training:
            model.train()
            optimizer.zero_grad()
        else:
            model.eval()
        data = data.to(device)
        pred_label = model(data.x.float(), data.pos, data.batch)
        y = data.geometry_shape
        loss = nn.CrossEntropyLoss()(pred_label, y.long())
        acc.update(pred_label, y.long())
        if training:
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * y.shape[0]
        total_num += y.shape[0]
    loss_sum /= total_num
    return loss_sum, acc.compute()
    

def train_shape(
    model: ShapePredGVP,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int = 1000,
    out_dir: str = './results',
    lr: float = 1e-3,
    device: str = 'cuda',
):
    out_dir = os.path.join(out_dir, 'shape_pred')
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Set up the logger
    path = os.path.join(out_dir, f'trainer.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.FileHandler(path), logging.StreamHandler(sys.stdout)]
    )
    logger = logging.getLogger('shape_pred')
    
    # 2. Set up the optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=1e-16
    )
    
    # 3. Start training
    logger.info(f'Starting training shape prediction')
    model = model.to(device)
    model.train()
    best_val_loss = float('inf')
    for epoch in range(num_epochs):
        train_loss, train_acc = train_val(model, train_loader, optimizer, device, training=True)
        with torch.no_grad():
            val_loss, val_acc = train_val(model, val_loader, optimizer, device, training=False)
        logger.info(
            f'Epoch {epoch+1}/{num_epochs}: '
            f'Train Loss: {train_loss:.4f}, '
            f'Train Acc: {train_acc:.4f}, '
            f'Val Loss: {val_loss:.4f}, '
            f'Val Acc: {val_acc:.4f}'
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(out_dir, f'best.pt'))
            logger.info(f'Saved model at epoch {epoch+1} with val loss {val_loss:.4f}')
    
    # 4. Test the model
    with torch.no_grad():
        model.load_state_dict(torch.load(os.path.join(out_dir, f'best.pt')))
        auroc = MulticlassAUROC(num_classes=len(SHAPE_LIST)).to(device)
        acc = MulticlassAccuracy(num_classes=len(SHAPE_LIST)).to(device)
        for data in test_loader:
            data = data.to(device)
            pred_label = model(data.x.float(), data.pos, data.batch)
            y = data.geometry_shape
            auroc.update(pred_label, y.long())
            acc.update(pred_label, y.long())
        auc = auroc.compute()
        acc = acc.compute()
        logger.info(f'Test Acc: {acc:.4f}, Test AUROC: {auc:.4f}')
        logger.info('Training finished.')
        return model
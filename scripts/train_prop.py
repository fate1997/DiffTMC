import argparse
import os

import torch
import yaml
from moima.model.gnn.dimenet import DimeNet
from torch_geometric.loader import DataLoader

from difftmc.context import PropertyContextModel
from difftmc.data import TMCDataset
from difftmc.exp.prop import PropPredGVP, train_prop


def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--name', type=str, default='Gap')
    parser.add_argument('--num-layers', type=int, default=3)
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--num-epochs', type=int, default=1000)
    parser.add_argument('--data-dir', type=str, default='datasets/tmqm/specified-noH')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--prop-id', type=int, default=4)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 1. Load Dataset
    train_dataset = TMCDataset.from_processed(os.path.join(args.data_dir, 'train.pt'))
    val_dataset = TMCDataset.from_processed(os.path.join(args.data_dir, 'val.pt'))
    test_dataset = TMCDataset.from_processed(os.path.join(args.data_dir, 'test.pt'))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 2. Define model
    prop_model = PropPredGVP(
        in_node_nf=train_dataset.num_node_features,
        hidden_nf=192,
        n_layers=args.num_layers,
        attention=True,
    )
    
    # 3. Load context model
    context_model = PropertyContextModel(
        loader=train_loader,
        prop_ids=[args.prop_id],
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    )
    
    # 4. Train model
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'config.yaml'), 'w') as f:
        yaml.dump(args, f)
    
    train_prop(
        model=prop_model,
        context_model=context_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_epochs=args.num_epochs,
        task_name=args.name,
    )
    

if __name__ == '__main__':
    main()
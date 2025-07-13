import argparse
import os
from tqdm import tqdm

import torch
from torch_geometric.loader import DataLoader

from difftmc.data import TMCDataset
from difftmc.exp.shape import ShapePredGVP, train_shape
from difftmc.constants import SHAPE_LIST


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-layers', type=int, default=3)
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--num-epochs', type=int, default=1000)
    parser.add_argument('--data-dir', type=str, default='datasets/tmqm/specified-H')
    parser.add_argument('--batch-size', type=int, default=16)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 1. Load Dataset
    train_dataset = TMCDataset.from_processed(os.path.join(args.data_dir, 'train.pt'))
    val_dataset = TMCDataset.from_processed(os.path.join(args.data_dir, 'val.pt'))
    test_dataset = TMCDataset.from_processed(os.path.join(args.data_dir, 'test.pt'))
    
    # 2. Set the shape to dataset
    def add_shape_attr(dataset):
        data_list = []
        for data in tqdm(dataset, desc='Adding shape attribute'):
            data.update_atom_num(from_attr='z')
            mol3d = data.to_mol3d()
            shape = mol3d.get_geometry_type()['geometry']
            shape_label = torch.tensor(SHAPE_LIST.index(shape)).long().unsqueeze(0)
            data.geometry_shape = shape_label
            data_list.append(data)
        dataset.data_list = data_list
        return dataset
    train_dataset = add_shape_attr(train_dataset)
    val_dataset = add_shape_attr(val_dataset)
    test_dataset = add_shape_attr(test_dataset)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 2. Define model
    shape_model = ShapePredGVP(
        in_node_nf=train_dataset.num_node_features,
        hidden_nf=192,
        n_layers=args.num_layers,
        attention=True,
    )
    
    # 3. Train model
    os.makedirs(args.out_dir, exist_ok=True)
    train_shape(
        model=shape_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_epochs=args.num_epochs,
        out_dir=args.out_dir,
    )
    

if __name__ == '__main__':
    main()
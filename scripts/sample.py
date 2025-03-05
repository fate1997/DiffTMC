import argparse
import json
import os
import pathlib
from typing import List

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from difftmc.data import TMC, TMCDataset
from difftmc.diffusion import EDM
from difftmc.data.distr import NodeDistr, MetalDistr, MetalWiseNodeDistr

REPO_DIR = str(pathlib.Path(__file__).parent.parent)


def sample(
    model_path: str,
    dataset_path: str,
    num_samples_per_data: int, 
    save_path: str,
    batch_size: int = 16, 
    device: str='cuda',
    from_node_distr: bool=False
):
    dataset = TMCDataset.from_processed(dataset_path)
    reformed_data_list = []
    if from_node_distr:
        metal_distr = MetalDistr.from_dataset(dataset)
        node_distr = MetalWiseNodeDistr.from_dataset(dataset)
        metals = metal_distr.sample(100)
        for metal in metals.tolist():
            num_nodes = node_distr.sample(100, metal)
            for n in num_nodes.tolist():
                reformed_data = TMC.from_metal(metal, n, dataset.unique_atom_nums)
                reformed_data_list.append(reformed_data)
    else:
        for i, data in enumerate(dataset):
            num_nodes = np.random.choice(range(6, 21), num_samples_per_data)
            for n in num_nodes:
                reformed_data = data.reform(n, add_batch=True)
                reformed_data.prev_id = i
                reformed_data_list.append(reformed_data)
    # reformed_data_list = reformed_data_list[:15]
    loader = DataLoader(reformed_data_list, batch_size=batch_size, shuffle=False)
    
    edm = EDM.from_file(model_path)
    edm = edm.eval().to(device)
    samples = []
    for reformed_data in tqdm(loader, desc='Sampling'):
        reformed_data = reformed_data.to(device)
        out = edm.sample(reformed_data)
        for i, mol in enumerate(out.mols):
            if getattr(reformed_data, 'prev_id', None) is not None:
                mol.prev_id = reformed_data.prev_id[i]
            mol = mol.to('cpu')
            samples.append(mol)
    torch.save(samples, save_path)
    return samples, dataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', '-mp', type=str)
    parser.add_argument('--dataset-path', '-dp', type=str)
    parser.add_argument('--sample-path', '-sp', type=str)
    parser.add_argument('--output', '-o', type=str)
    parser.add_argument('--num-samples-per-data', '-npd', type=int, default=10)
    parser.add_argument('--batch-size', '-bs', type=int, default=16)
    parser.add_argument('--device', '-d', type=str, default='cuda')
    parser.add_argument('--from-node-distr', '-fnd', action='store_true')
    parser.add_argument('--overwrite', '-ow', action='store_true')
    args = parser.parse_args()
    
    if args.overwrite or not os.path.exists(args.sample_path):
        samples, dataset = sample(
            args.model_path, 
            args.dataset_path,
            args.num_samples_per_data, 
            args.sample_path,
            args.batch_size, 
            args.device,
            args.from_node_distr
        )
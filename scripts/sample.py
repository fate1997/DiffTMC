import argparse
import os
import pathlib
from typing import Dict, Tuple

import numpy as np
import torch
from torch.distributions import Uniform
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from difftmc.context.base import ComposedContextModel
from difftmc.context.property import PropertyContextModel
from difftmc.data import TMC, TMCDataset
from difftmc.data.distr import MetalDistr, MetalWiseChargeDistr, MetalWiseNodeDistr
from difftmc.diffusion import EDM

REPO_DIR = str(pathlib.Path(__file__).parent.parent)


def sample(
    model_path: str,
    dataset_path: str,
    num_samples_per_data: int, 
    save_path: str,
    charge: int = None,
    prop_minmax: Tuple[float, float] = (None, None),
    batch_size: int = 16, 
    device: str='cuda',
    from_node_distr: bool=False,
    guidance_dict: Dict[str, Dict[str, float]] = None,
    n_metals: int = 100,
    n_samples_per_metal: int = 100,
):
    # 1. Load model and context
    print(f'Loading model from {model_path}')
    edm = EDM.from_file(model_path)
    edm = edm.eval().cuda() if device == 'cuda' else edm.eval()
    if edm.context_model.context_node_nf != 0:
        if isinstance(edm.context_model, ComposedContextModel):
            for context_model in edm.context_model.context_models:
                if isinstance(context_model, PropertyContextModel):
                    min_y, max_y = context_model.min_y, context_model.max_y
                    prop_ids = context_model.prop_ids
                    break
        elif isinstance(edm.context_model, PropertyContextModel):
            min_y, max_y = edm.context_model.min_y, edm.context_model.max_y
            prop_ids = edm.context_model.prop_ids
        if prop_minmax[0] is not None:
            min_y = torch.tensor(prop_minmax[0], device=device)
        if prop_minmax[1] is not None:
            max_y = torch.tensor(prop_minmax[1], device=device)
        y_distr = Uniform(min_y, max_y)
    
    # 2. Load dataset
    print(f'Loading dataset from {dataset_path}')
    dataset = TMCDataset.from_processed(dataset_path)
    if charge is None:
        charge_distr = MetalWiseChargeDistr.from_dataset(dataset)
    
    # 3. Reform data
    print('Reforming data')
    reformed_data_list = []
    if from_node_distr:
        metal_distr = MetalDistr.from_dataset(dataset)
        node_distr = MetalWiseNodeDistr.from_dataset(dataset)
        if n_metals > 0:
            metals = metal_distr.sample(n_metals)
        else:
            metals = np.array([abs(n_metals)])
        for metal in metals.tolist():
            num_nodes = node_distr.sample(n_samples_per_metal, metal)
            if 'symmetry' in guidance_dict:
                group = guidance_dict['symmetry']['G']
                n = group.split("_")[1]
                if n == 's' or n == 'i':
                    num_nodes = num_nodes // 2
                else:
                    num_nodes = num_nodes // int(n)
            if 'coordination' in guidance_dict:
                guidance_dict['coordination']['unique_atom_nums'] = dataset.unique_atom_nums.detach().cpu().tolist()
                guidance_dict['coordination']['metal'] = metal
            if 'shape' in guidance_dict:
                guidance_dict['shape']['unique_atom_nums'] = dataset.unique_atom_nums.detach().cpu().tolist()
                guidance_dict['shape']['metal'] = metal
            
            for n in num_nodes.tolist():
                y = torch.zeros((1, len(dataset.label_cols)), dtype=torch.float)
                if edm.context_model.context_node_nf != 0:
                    sampled_y = y_distr.sample((1, len(prop_ids)))
                    y[:, prop_ids] = sampled_y
                if getattr(edm.context_model, 'names', None) is not None:
                    if charge is None:
                        charge_value = charge_distr.sample(1, metal)
                    if 'charge' in edm.context_model.names:
                        y[:, -1] = charge_value
                reformed_data = TMC.from_metal(metal, n, dataset.unique_atom_nums, y=y)
                reformed_data_list.append(reformed_data)
    
    else:
        for i, data in enumerate(dataset[:1000]):
            num_nodes = np.random.choice(range(6, 21), num_samples_per_data)
            for n in num_nodes:
                y = torch.zeros((1, len(dataset.label_cols)), dtype=torch.float)
                if edm.context_model.context_node_nf != 0:
                    sampled_y = y_distr.sample((1, len(edm.context_model.prop_ids)))
                    y[:, edm.context_model.prop_ids] = sampled_y
                reformed_data = data.reform(n, add_batch=True)
                reformed_data.y = y
                reformed_data.prev_id = i
                reformed_data_list.append(reformed_data)
    
    # reformed_data_list = reformed_data_list[:15]
    loader = DataLoader(reformed_data_list, batch_size=batch_size, shuffle=False)

    samples = []
    for reformed_data in tqdm(loader, desc='Sampling'):
        reformed_data = reformed_data.to(device)
        
        out = edm.sample(reformed_data, guidance_dict=guidance_dict)
        
        for i, mol in enumerate(out.mols):
            if getattr(reformed_data, 'prev_id', None) is not None:
                mol.prev_id = reformed_data.prev_id[i]
            mol = mol.to('cpu')
            mol.y = reformed_data.y[i]
            samples.append(mol)
    torch.save(samples, save_path)
    return samples, dataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', '-mp', type=str)
    parser.add_argument('--dataset-path', '-dp', type=str)
    parser.add_argument('--sample-path', '-sp', type=str)
    parser.add_argument('--prop-min', '-pmin', type=float, default=None)
    parser.add_argument('--prop-max', '-pmax', type=float, default=None)
    parser.add_argument('--num-samples-per-data', '-npd', type=int, default=10)
    parser.add_argument('--charge', '-c', type=int, default=None)
    parser.add_argument('--batch-size', '-bs', type=int, default=16)
    parser.add_argument('--device', '-d', type=str, default='cuda')
    parser.add_argument('--from-node-distr', '-fnd', action='store_true')
    parser.add_argument('--overwrite', '-ow', action='store_true')
    parser.add_argument('--symmetry-group', '-sg', type=str, default=None)
    parser.add_argument('--coordination-num', '-cn', type=int, default=None)
    parser.add_argument('--coordination-strength', '-coos', type=float, default=None)
    parser.add_argument('--connectivity-strength', '-cons', type=float, default=None)
    parser.add_argument('--shape', '-sh', type=str, default=None)
    parser.add_argument('--shape-strength', '-shs', type=float, default=None)
    parser.add_argument('--n-metals', '-nm', type=int, default=100)
    parser.add_argument('--n-samples-per-metal', '-nsm', type=int, default=100)
    args = parser.parse_args()
    
    guidance_dict = {}
    if args.symmetry_group is not None:
        guidance_dict['symmetry'] = {'G': args.symmetry_group}
    if args.coordination_num is not None:
        guidance_dict['coordination'] = {'coordination_num': args.coordination_num}
        if args.coordination_strength is not None:
            guidance_dict['coordination']['strength'] = args.coordination_strength
    if args.connectivity_strength is not None:
        guidance_dict['connectivity'] = {'strength': args.connectivity_strength}
    if args.shape is not None:
        guidance_dict['shape'] = {'shape': args.shape}
        guidance_dict['shape']['shape_strength'] = args.shape_strength
        guidance_dict['shape']['coord_strength'] = args.coordination_strength
    
    if args.overwrite or not os.path.exists(args.sample_path):
        samples, dataset = sample(
            model_path=args.model_path, 
            dataset_path=args.dataset_path,
            num_samples_per_data=args.num_samples_per_data, 
            save_path=args.sample_path,
            charge=args.charge,
            prop_minmax=(args.prop_min, args.prop_max),
            batch_size=args.batch_size, 
            device=args.device,
            from_node_distr=args.from_node_distr,
            guidance_dict=guidance_dict,
            n_metals=args.n_metals,
            n_samples_per_metal=args.n_samples_per_metal,
        )
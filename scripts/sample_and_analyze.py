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

REPO_DIR = str(pathlib.Path(__file__).parent.parent)


def sample(
    model_path: str,
    dataset_path: str,
    num_samples_per_data: int, 
    save_path: str,
    batch_size: int = 16, 
    device: str='cuda'
):
    dataset = TMCDataset.from_processed(dataset_path)

    reformed_data_list = []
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
            mol.prev_id = reformed_data.prev_id[i]
            mol = mol.to('cpu')
            samples.append(mol)
    torch.save(samples, save_path)
    return samples, dataset


def analyze(
    samples: List[TMC],
    dataset: TMCDataset,
):
    unique_atom_nums = torch.Tensor(dataset.unique_atom_nums)
    ligands = [s.extract_ligand(unique_atom_nums.cpu()) for s in samples]
    valid_ligands = [l for l in ligands if l is not None]
    validity = len(valid_ligands) / len(samples)

    coord_atom_count_failed = []
    vec_sim = []
    for j, s in enumerate(samples):
        data = dataset[s.prev_id]
        data.atom_num = data.z
        mol3d_prev = data.to_molsimplify(unique_atom_nums)
        metal_idx = mol3d_prev.findMetal(True)[0]
        s.metal_idx = metal_idx
        atom_num = s._get_atom_num('x', unique_atom_nums)
        atom_num[atom_num == 0] = data.z[metal_idx]
        s.atom_num = atom_num
        mol3d = s.to_molsimplify(unique_atom_nums)
        meta_idx_now = mol3d.findMetal(True)[0]
        
        ligand_atoms_prev = torch.where(dataset[s.prev_id].ligand_mask)[0].tolist()
        ligand_atoms_now = torch.where(s.ligand_mask)[0].tolist()
        coord_atoms_prev = mol3d_prev.getBondedAtomsByThreshold(metal_idx, 1.35)
        coord_atoms_now = mol3d.getBondedAtomsByThreshold(meta_idx_now, 1.35)
        coord_atom_prev = list(set(coord_atoms_prev) & set(ligand_atoms_prev))
        coord_atom_now = list(set(coord_atoms_now) & set(ligand_atoms_now))
        if len(coord_atom_prev) != len(coord_atom_now):
            coord_atom_count_failed.append(j)
            continue
        if len(coord_atom_prev) == 0:
            print('No coord atoms')
            continue
        all_sim = []
        for atom_prev in coord_atom_prev:
            similarity = 0
            for atom_now in coord_atom_now:
                metal_coords_prev = np.array(mol3d_prev.getAtomCoords(metal_idx))
                metal_coords_now = np.array(mol3d.getAtomCoords(meta_idx_now))
                atom_prev_pos = np.array(mol3d_prev.getAtomCoords(atom_prev))
                atom_now_pos = np.array(mol3d.getAtomCoords(atom_now))
                vec0 = atom_prev_pos - metal_coords_prev
                vec1 = atom_now_pos - metal_coords_now
                vec0 /= (np.linalg.norm(vec0) + 1e-6)
                vec1 /= (np.linalg.norm(vec1) + 1e-6)
                sim = np.dot(vec0, vec1)
                if sim > similarity:
                    similarity = sim
            all_sim.append(similarity)
        vec_sim.append(np.mean(all_sim)) 
    with open('coord_atom_count_failed.json', 'w') as f:
        json.dump(coord_atom_count_failed, f)
    coord_atom_frac = 1 - len(coord_atom_count_failed) / len(samples)
    vec_sim = np.mean(vec_sim)
    metrics = {'validity': validity, 'coord_atom_frac': coord_atom_frac, 'vec_sim': vec_sim}
    print(metrics)
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', '-mp', type=str)
    parser.add_argument('--dataset-path', '-dp', type=str)
    parser.add_argument('--sample-path', '-sp', type=str)
    parser.add_argument('--output', '-o', type=str)
    parser.add_argument('--num-samples-per-data', '-npd', type=int, default=10)
    parser.add_argument('--batch-size', '-bs', type=int, default=16)
    parser.add_argument('--device', '-d', type=str, default='cuda')
    args = parser.parse_args()
    
    if os.path.exists(args.sample_path):
        samples = torch.load(args.sample_path)
        dataset = TMCDataset.from_processed(args.dataset_path)
    else:
        samples, dataset = sample(
            args.model_path, 
            args.dataset_path,
            args.num_samples_per_data, 
            args.sample_path,
            args.batch_size, 
            args.device
        )

    metrics = analyze(samples, dataset)
    
    with open(args.output, 'w') as f:
        json.dump(metrics, f)
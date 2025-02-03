import os
import pathlib
from typing import List

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from difftmc.data import TMC, TMCDataset
from difftmc.data.util import remove_partial_mean_with_mask
from difftmc.diffusion import EDM

REPO_DIR = str(pathlib.Path(__file__).parent.parent)


def sample(
    num_samples_per_data: int, 
    batch_size: int = 16, 
    xyz_dir: str=os.path.join(REPO_DIR, 'results/liganddiff_samples'),
    model_path: str=os.path.join(REPO_DIR, 'results/liganddiff/debug_580.pt'),
    device: str='cuda'
):
    os.makedirs(xyz_dir, exist_ok=True)
    dataset = TMCDataset('datasets',
                        ['x', 'pos', 'z'], 
                        processed_path=os.path.join(REPO_DIR, 'datasets/tmqm/liganddiff_test.pt'), 
                        force_reload=False,
                        remove_hydrogens=True,
                        bonded_oct=True,
                        n_samples=-1,
                        metal_type=None)
    unique_atom_nums = torch.Tensor(dataset.unique_atom_nums).to(device)
    
    reformed_data_list = []
    for i, data in enumerate(dataset):
        num_nodes = np.random.choice(range(6, 21), num_samples_per_data)
        for n in num_nodes:
            reformed_data = data.reform(n)
            ligand_mask = reformed_data.ligand_mask
            reformed_data.batch = torch.zeros(reformed_data.pos.shape[0], dtype=torch.long)
            reformed_data.pos = remove_partial_mean_with_mask(
                reformed_data.pos, 1 - ligand_mask, reformed_data.batch
            )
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
        mols = out.get_mols()
        for i, mol in enumerate(mols):
            mol.atom_num = mol._get_atom_num('xz', unique_atom_nums)
            mol.prev_id = reformed_data.prev_id[i]
            mol = mol.to('cpu')
            samples.append(mol)  
    torch.save(
        {'samples': samples, 'dataset': dataset},
        'samples.pt'
    )
    return samples, dataset


def analyze(
    samples: List[TMC],
    dataset: TMCDataset,
):
    unique_atom_nums = torch.Tensor(dataset.unique_atom_nums)
    ligands = [s.extract_ligand(unique_atom_nums.cpu()) for s in samples]
    valid_ligands = [l for l in ligands if l is not None]
    validity = len(valid_ligands) / len(samples)

    coord_atom_count_failed = 0
    vec_sim = []
    for s in samples:
        mol3d_prev = dataset[s.prev_id].to_molsimplify(unique_atom_nums.cpu())
        mol3d = s.to_molsimplify(unique_atom_nums.cpu())
        ligand_atoms_prev = torch.where(dataset[s.prev_id].ligand_mask)[0].tolist()
        ligand_atoms_now = torch.where(s.ligand_mask)[0].tolist()
        coord_atoms_prev = mol3d_prev.getBondedAtomsOct(0)
        coord_atoms_now = mol3d.getBondedAtomsOct(0)
        coord_atom_prev = list(set(coord_atoms_prev) & set(ligand_atoms_prev))
        coord_atom_now = list(set(coord_atoms_now) & set(ligand_atoms_now))
        if len(coord_atom_prev) != len(coord_atom_now):
            coord_atom_count_failed += 1
            continue
        all_sim = []
        for atom_prev in coord_atom_prev:
            similarity = 0
            for atom_now in coord_atom_now:
                metal_coords_prev = np.array(mol3d_prev.getAtomCoords(0))
                metal_coords_now = np.array(mol3d.getAtomCoords(0))
                # assert np.allclose(metal_coords_prev, metal_coords_now)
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
    
    coord_atom_frac = 1 - coord_atom_count_failed / len(samples)
    vec_sim = np.mean(vec_sim)
    metrics = {'validity': validity, 'coord_atom_frac': coord_atom_frac, 'vec_sim': vec_sim}
    print(metrics)
    return metrics

if __name__ == '__main__':
    samples, dataset = sample(10)
    metrics = analyze(samples, dataset)
    import json
    with open('results/liganddiff_metrics.json', 'w') as f:
        json.dump(metrics, f)
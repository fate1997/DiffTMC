import itertools
from collections import defaultdict
from typing import List

import numpy as np
import torch
from molSimplify.Classes.ligand import ligand_breakdown
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm

from difftmc.data import TMC

INTEREST_DIST = frozenset((
    (24, 6), # Cr-C#
    (24, 7), # Cr-N#
    (25, 6), # Mn-C#
    (25, 7), # Mn-N#
    (26, 6), # Fe-C#
    (26, 7), # Fe-N#
    (27, 6), # Co-C#
    (27, 7), # Co-N#
    (28, 6), # Ni-C#
    (28, 7), # Ni-N#
    (29, 6), # Cu-C#
    (29, 7), # Cu-N#
))

INTEREST_ANGLE = frozenset((
    (6, 24, 6), # C-Cr-C
    (7, 24, 7), # C-Cr-N
    (6, 25, 6), # C-Mn-C
    (7, 25, 7), # C-Mn-N
    (6, 26, 6), # C-Fe-C
    (7, 26, 7), # C-Fe-N
    (6, 27, 6), # C-Co-C
    (7, 27, 7), # C-Co-N
    (6, 28, 6), # C-Ni-C
    (7, 28, 7), # C-Ni-N
    (6, 29, 6), # C-Cu-C
    (7, 29, 7), # C-Cu-N
))

DIST_BINS = np.arange(1.5, 2.5, 0.05)
ANGLE_BINS = np.arange(0, 120, 0.5)


def cal_distance(m: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    vector = m - n
    distance = torch.norm(vector, p=2, dim=1)
    torch.clamp_(distance, min=0.1)
    return distance


def cal_angle(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """
    Calculate the angle at point B formed by points A, B, and C.

    Args:
        A (torch.Tensor): Coordinate tensor of point A (shape: (D,)).
        B (torch.Tensor): Coordinate tensor of point B (shape: (D,)).
        C (torch.Tensor): Coordinate tensor of point C (shape: (D,)).

    Returns:
        torch.Tensor: The angle in radians.

    Note:
        - D is the dimension (2 or 3).
        - B must not coincide with A or C to avoid division by zero.
    """
    # Compute vectors from B to A and B to C
    u = A - B
    v = C - B

    # Calculate dot product
    dot_product = torch.dot(u, v)

    # Calculate magnitudes of the vectors
    norm_u = torch.norm(u)
    norm_v = torch.norm(v)

    # Avoid division by zero (if norms are zero, angle is undefined)
    denominator = norm_u * norm_v
    if denominator == 0:
        raise ValueError("Points B and A or B and C coincide, resulting in a zero vector.")

    # Compute cosine of the angle and clamp to avoid numerical issues
    cosine = dot_product / denominator
    cosine = torch.clamp(cosine, -1.0, 1.0)

    # Calculate the angle in radians
    angle = torch.arccos(cosine)
    angle = torch.rad2deg(angle)
    return angle


def fetch_geometry(dataset: List[TMC]) -> np.ndarray:
    dist_registry = defaultdict(list)
    angle_registry = defaultdict(list)
    for data in tqdm(dataset, desc='Fetching distance of metal-ligand'):
        data.atom_num = data.atom_num.long()
        mol3d = data.to_mol3d()
        if mol3d is None:
            continue
        liglist, ligdents, ligcons = ligand_breakdown(mol3d)
        coord_atoms = set(itertools.chain.from_iterable(ligcons))
        if len(coord_atoms) == 0:
            continue
        metal_idx = 0
        metal_type = data.atom_num[metal_idx].item()
        pos = data.pos
        dist_array = cal_distance(pos[0:1], pos[torch.tensor(list(coord_atoms))])
        for i, coord_atom in enumerate(coord_atoms):
            atom_type = data.atom_num[coord_atom].item()
            if (metal_type, atom_type) not in INTEREST_DIST:
                continue
            dist_registry[(metal_type, atom_type)].append(dist_array[i].item())
        
        for i, coord_atom1 in enumerate(coord_atoms):
            for j, coord_atom2 in enumerate(coord_atoms):
                if i > j or coord_atom1 == coord_atom2:
                    continue
                atom_type1 = data.atom_num[coord_atom1].item()
                atom_type2 = data.atom_num[coord_atom2].item()
                if atom_type1 > atom_type2:
                    atom_type1, atom_type2 = atom_type2, atom_type1
                angle = cal_angle(pos[metal_idx], pos[coord_atom1], pos[coord_atom2])
                if (atom_type1, metal_type, atom_type2) not in INTEREST_ANGLE:
                    continue
                angle_registry[(atom_type1, metal_type, atom_type2)].append(angle.item())
    # sort the registry by length of value
    dist_registry = dict(sorted(dist_registry.items(), key=lambda x: len(x[1]), reverse=True))
    angle_registry = dict(sorted(angle_registry.items(), key=lambda x: len(x[1]), reverse=True))
    print(dist_registry.keys())
    return dist_registry, angle_registry


def get_metal_JS(
    sample: List[TMC],
    train: List[TMC],
) -> dict:
    sample_dist, sample_angle = fetch_geometry(sample)
    train_dist, train_angle = fetch_geometry(train)
    dist_JS = {}
    angle_JS = {}
    for key in INTEREST_DIST:
        sample_key = sample_dist.get(key, [])
        train_key = train_dist.get(key, [])
        sample_key = np.histogram(sample_key, bins=DIST_BINS, density=True)[0]
        train_key = np.histogram(train_key, bins=DIST_BINS, density=True)[0]
        dist_JS[str(key)] = jensenshannon(sample_key, train_key)
    for key in INTEREST_ANGLE:
        sample_key = sample_angle.get(key, [])
        train_key = train_angle.get(key, [])
        sample_key = np.histogram(sample_key, bins=ANGLE_BINS, density=True)[0]
        train_key = np.histogram(train_key, bins=ANGLE_BINS, density=True)[0]
        angle_JS[str(key)] = jensenshannon(sample_key, train_key)
    return {
        'dist_JS': dist_JS,
        'angle_JS': angle_JS
    }



if __name__ == '__main__':
    import torch
    import json

    from difftmc.data import TMCDataset
    from difftmc.exp.analysis.mol3d import TMCEvaluator

    evaluator = TMCEvaluator()
    dataset = TMCDataset.from_processed(f'datasets/tmqm/all-ligand-metal/train.pt')
    samples = torch.load('results/samples_from_distr.pt')
    
    train_set = []
    for data in dataset:
        data.update_atom_num('z')
        train_set.append(data)
    out = get_metal_JS(samples, train_set)
    print(out)
    with open('results/metal_JS.json', 'w') as f:
        json.dump(out, f)
# Adapted from:
# https://github.com/generatebio/chroma/blob/main/chroma/layers/structure/symmetry.py

from typing import Literal, Optional

import numpy as np
import torch


ROT_DICT = {
    "O": [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]],
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        [[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]],
    ],
    "T": [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]],
        [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
    ],
}


def get_point_group(group: str) -> torch.Tensor:
    """get representation of group elements at torch.Tensor

    Args:
        group (str): group names, selecting from {"C_{n}" , "D_{n}", "T", "O", "I" }

    Returns:
        torch.Tensor: rotation matrices for queried point groups
    """
    if group.startswith("C"):
        n = group.split("_")[1]
        if n == "s":
            G = get_mirror_group()
        elif n == "i":
            G = get_inversion_group()
        else:
            G = get_Cn_groups(int(n))
    elif group.startswith("D"):
        n = group.split("_")[1]
        G = get_Dn_groups(int(n))
    elif group == "O" or group == "T":
        G = torch.Tensor(np.array(ROT_DICT[group]))
    else:
        raise ValueError("{ } not available".format(group))

    return G


def get_Cn_groups(n: int) -> torch.Tensor:
    """get rotation matrices for Cyclic groups

    Args:
        n (int): symmetry order

    Returns:
        torch.Tensor: n x 3 x 3
    """
    G = []
    for ri in range(n):
        cos_phi = np.round(np.cos(ri * np.pi * 2 / n), 4)
        sin_phi = np.round(np.sin(ri * np.pi * 2 / n), 4)

        g = np.array(
            [[cos_phi, -sin_phi, 0.0], [sin_phi, cos_phi, 0.0], [0.0, 0.0, 1.0]]
        )
        G.append(np.round(g, 4))

    return torch.Tensor(np.array(G))


def get_Dn_groups(n: int) -> torch.Tensor:
    """get rotation matrices for Dihedral groups

    Args:
        n (int): symmetry order

    Returns:
        torch.Tensor: 2n x 3 x 3
    """
    cos_phi = np.round(
        np.cos(np.pi * 2 / n), 8
    )  # unify the choice of # of decimals to keep
    sin_phi = np.round(np.sin(np.pi * 2 / n), 8)

    rot_generator = np.array(
        [[cos_phi, -sin_phi, 0.0], [sin_phi, cos_phi, 0.0], [0.0, 0.0, 1.0]]
    )

    b = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])

    G = []
    c = rot_generator
    for itr in range(n):
        c_new = c @ rot_generator
        G.append(c_new)
        c = c_new
        G.append(b @ c)
    # move identity to the first position
    identity_idx = [i for i, g in enumerate(G) if np.allclose(g, np.eye(3))]
    G = [G[identity_idx[0]]] + [G[i] for i in range(len(G)) if i != identity_idx[0]]
    return torch.Tensor(np.array(G))


def get_mirror_group(
    plane: Literal["yz", "xz", "xy"]="yz",
    return_E: bool=True,
) -> torch.Tensor:
    """Get mirror group for yz-plane"""
    E = torch.eye(3)
    if plane == "yz":
        mirror = E.clone()
        mirror[0, 0] = -1
    elif plane == "xz":
        mirror = E.clone()
        mirror[1, 1] = -1
    elif plane == "xy":
        mirror = E.clone()
        mirror[2, 2] = -1
    if return_E:
        return torch.stack([E, mirror])
    else:
        return mirror.unsqueeze(0)


def get_inversion_group(return_E: bool=True) -> torch.Tensor:
    E = torch.eye(3)
    if return_E:
        return torch.stack([E, -E])
    else:
        return -E.unsqueeze(0)


def subsample(
    pos: torch.Tensor,
    G: torch.Tensor,
    knbr: int,
    seed: Optional[int]=None,
) -> torch.Tensor:
    """Subsample the positions of the atoms in the unit cell"""
    if knbr > G.shape[0] - 1:
        knbr = G.shape[0] - 1
    
    G_order = G.shape[0]
    num_atoms = pos.shape[0] // G_order
    pos_com = pos.reshape(1, G_order, -1, 3).mean(-2)
        
    if seed is None:
        seed = torch.randint(0, G_order, (1,)).item()
    dist = (
        (pos_com.unsqueeze(-2) - pos_com.unsqueeze(-3)).pow(2).sum(-1).sqrt()
    )
    
    subdomain_idx = dist[0, seed].topk(knbr-1, largest=False)[1]
    subdomain_idx = torch.cat([torch.tensor([0]).to(pos.device), subdomain_idx])
    subdomain_idx = torch.unique(subdomain_idx)
    print(f'subdomain_idx: {subdomain_idx}')
    full_idx = torch.arange(num_atoms).unsqueeze(0).to(pos.device) + subdomain_idx.view(-1, 1) * num_atoms
    flat_idx = full_idx.flatten()
    mask = torch.zeros(pos.shape[0], dtype=torch.bool).to(pos.device)
    mask[flat_idx] = True
    return mask
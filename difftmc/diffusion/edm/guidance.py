import torch
from torch_geometric.utils import unbatch


def algebraic_connectivity(
    pos: torch.Tensor, 
    batch: torch.Tensor = None,
    sigma: float = 0.5
) -> torch.Tensor:
    if batch is None:
        batch = torch.zeros(pos.shape[0], dtype=torch.long)
    
    pos_list = unbatch(pos, batch)
    connectivity = torch.tensor(0.0, device=pos.device)
    for pos in pos_list:
        distance_matrix = torch.cdist(pos, pos)
        A = torch.exp(- distance_matrix ** 2 / (2 * sigma ** 2))
        D = torch.diag(A.sum(dim=1))
        L = D - A
        eigvals = torch.linalg.eigvalsh(L)
        connectivity += eigvals[1]
    return connectivity / len(pos_list)
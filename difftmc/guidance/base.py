from abc import ABC, abstractmethod
from typing import Tuple

import torch
from torch import nn


class Guidance(nn.Module, ABC):
    def __init__(self, *args, **kwargs):
        super().__init__()
    
    @abstractmethod
    def forward(
        self, 
        p: torch.Tensor, 
        x: torch.Tensor, 
        batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply guidance to the score of the molecule.
        
        Args:
            p (torch.Tensor): The position of the molecule. Shape: (n_atoms, 3).
            x (torch.Tensor): The one-hot embedding of atom types. Shape: 
                (n_atoms, n_atom_types).
            batch (torch.Tensor): The batch of the molecule. Shape: (n_atoms,).
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The energy of the model for the 
            position and one-hot embedding. Note that the energy is one scalar 
            you want to minimize.
        """
        pass
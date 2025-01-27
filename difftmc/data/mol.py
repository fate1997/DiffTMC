import os
from typing import Optional

import torch
from torch_geometric.data import Data

from difftmc.data.bond import BondBuilder
from difftmc.data.util import get_sdf_str, get_xyz_str


class TMC(Data):
    def __init__(
        self,
        x: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        desc: Optional[torch.Tensor] = None,
        name: Optional[str] = None,
        z: Optional[torch.Tensor] = None,
        ligand_group: Optional[torch.Tensor] = None,
        metal_idx: int = 0,
        ligand_mask: Optional[torch.Tensor] = None,
        **kwargs
    ):
        super(TMC, self).__init__(x, edge_index, edge_attr, y, pos, **kwargs)
        
        if desc is not None:
            self.desc = desc 
        if name is not None:
            self.name = name
        if z is not None:
            self.z = z
        if y is not None and y.dim() == 1:
            self.y = y.unsqueeze(0)
        self.ligand_group = ligand_group
        self.metal_idx = metal_idx
        self.ligand_mask = ligand_mask
    
    def write(self, path: str, **atom_num_kwargs) -> str:
        atom_num = self._get_atom_num(**atom_num_kwargs)
        if path.endswith('.sdf'):
            if self.edge_index is None:
                edge_index, orders = BondBuilder()(atom_num, self.pos)
                self.edge_index = edge_index
                self.edge_attr = orders
            content = get_sdf_str(atom_num, self.pos, self.edge_index, self.edge_attr)
        elif path.endswith('.xyz'):
            content = get_xyz_str(atom_num, self.pos)
        else:
            format = os.path.splitext(path)[1]
            raise ValueError(f'Unsupported file extension: {format}')
        
        with open(path, 'w') as f:
            f.write(content)
        return content
    
    def remove_hydrogen(self):
        pass
    
    def _get_atom_num(
        self, 
        from_attr: str = 'x',
        unique_atom_nums: Optional[torch.Tensor] = None
    ):
        assert from_attr in ['x', 'z']
        if from_attr == 'x':
            assert unique_atom_nums is not None
            return unique_atom_nums[torch.argmax(self.x, dim=1)]
        else:
            return self.z

    @property
    def alive_attrs(self):
        alive_attr = []
        all_attr = ['x', 'edge_index', 'edge_attr', 'y', 'pos', 
                     'desc', 'name', 'z', 'lig_group', 'metal_idx', 'ligand_mask']
        for attr in all_attr:
            if getattr(self, attr, None) is not None:
                alive_attr.append(attr)
        return alive_attr

    @property
    def num_atoms(self):
        return self.num_nodes
    
    @property
    def num_bonds(self):
        return self.num_edges
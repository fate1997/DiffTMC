import os
from typing import Optional

import torch
from molSimplify.Classes.mol3D import mol3D
from rdkit import Chem
from rdkit.Geometry import Point3D
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

from difftmc.constants import BOND_ORDER_MAP
from difftmc.data.bond import BondBuilder, OBBondBuilder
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
        
        self.desc = desc 
        self.name = name 
        if y is not None and y.dim() == 1:
            self.y = y.unsqueeze(0)
        self.z = z
        self.ligand_group = ligand_group
        self.metal_idx = metal_idx
        self.ligand_mask = ligand_mask
    
    def write(self, path: str, **atom_num_kwargs) -> str:
        atom_num = self._get_atom_num(**atom_num_kwargs)
        if path.endswith('.sdf'):
            if self.edge_index is None:
                edge_index, orders = OBBondBuilder()(atom_num, self.pos)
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
        notH_mask = self.z != 1
        notH_ids = torch.where(notH_mask)[0]
        if self.edge_index is not None:
            edge_index, edge_attr = subgraph(
                notH_ids, self.edge_index, self.edge_attr, relabel_nodes=True
            )
        else:
            edge_index, edge_attr = None, None
        pos = self.pos[notH_mask]
        z = self.z[notH_mask]
        x = self.x[notH_mask]
        if getattr(self, 'ligand_mask', None) is not None:
            ligand_mask = self.ligand_mask[notH_mask]
        else:
            ligand_mask = None
        if self.ligand_group is not None:
            ligand_group = self.ligand_group[notH_mask]
        else:
            ligand_group = None
        desc = getattr(self, 'desc', None)
        name = getattr(self, 'name', None)
        return TMC(
            x=x, edge_index=edge_index, edge_attr=edge_attr, pos=pos, z=z, 
            desc=desc, name=name, y=self.y, ligand_group=ligand_group, 
            metal_idx=self.metal_idx, ligand_mask=ligand_mask
        )
    
    def to_molsimplify(self, unique_atom_nums) -> mol3D:
        atom_num = self._get_atom_num('xz', unique_atom_nums)
        xyz_str = get_xyz_str(atom_num, self.pos)
        mol = mol3D()
        mol.readfromstring(xyz_str)
        return mol
    
    def extract_ligand(self, unique_atom_nums) -> Chem.Mol:
        atom_num = self._get_atom_num('xz', unique_atom_nums)
        atom_num = atom_num[self.ligand_mask.squeeze(-1) == 1]
        pos = self.pos[self.ligand_mask.squeeze(-1) == 1]
        bond_index, bond_order = OBBondBuilder()(atom_num, pos)

        mol = Chem.RWMol()
        for num in atom_num:
            a = Chem.Atom(int(num.item()))
            mol.AddAtom(a)

        # add bonds to rdkit molecule
        src, dst = bond_index
        for bond_type, src_idx, dst_idx in zip(bond_order, src, dst):
            if src_idx >= dst_idx:
                continue
            src_idx = int(src_idx.item())
            dst_idx = int(dst_idx.item())
            mol.AddBond(src_idx, dst_idx, BOND_ORDER_MAP[int(bond_type.item())])

        try:
            mol = mol.GetMol()
            Chem.SanitizeMol(mol)
        except:
            return None

        # Set coordinates
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            x, y, z = self.pos[i]
            x, y, z = float(x), float(y), float(z)
            conf.SetAtomPosition(i, Point3D(x,y,z))
        mol.AddConformer(conf)
        return mol

    def reform(self, ligand_size: int) -> 'TMC':
        new_data = {}
        for attr in self.alive_attrs:
            value = getattr(self, attr)
            if not isinstance(value, torch.Tensor):
                continue
            context_info = value[(self.ligand_mask == 0.0).squeeze(-1)]
        
            if attr in ['ligand_mask', 'z']:
                ligand_info = torch.ones(
                    size=(ligand_size,), 
                    dtype=value.dtype, 
                    device=value.device
                )
                if attr == 'ligand_mask':
                    ligand_info = ligand_info.unsqueeze(-1)
            elif attr in ['x', 'pos', 'ligand_group']:
                ligand_info = torch.zeros(
                    size=(ligand_size, value.size(1)), 
                    dtype=value.dtype, 
                    device=value.device
                )
            new_data[attr] = torch.cat([context_info, ligand_info], dim=0)
        new_data['metal_idx'] = self.metal_idx
        return TMC(**new_data)
    
    def _get_atom_num(
        self, 
        from_attr: str = 'x',
        unique_atom_nums: Optional[torch.Tensor] = None
    ):
        if getattr(self, 'atom_num', None) is not None:
            return self.atom_num
        assert from_attr in ['x', 'z', 'xz']
        if from_attr == 'x':
            assert unique_atom_nums is not None
            atom_num = unique_atom_nums[torch.argmax(self.x, dim=1)]
            return atom_num
        elif from_attr == 'xz':
            assert unique_atom_nums is not None
            atom_num = unique_atom_nums[torch.argmax(self.x, dim=1)]
            atom_num[self.metal_idx] = self.z[self.metal_idx]
            return atom_num
        else:
            return self.z

    @property
    def alive_attrs(self):
        alive_attr = []
        all_attr = ['x', 'edge_index', 'edge_attr', 'y', 'pos', 
                     'desc', 'name', 'z', 'ligand_group', 'metal_idx', 'ligand_mask']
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
import os
import os.path as osp
import pickle
from copy import deepcopy
from typing import List, Literal, Tuple, Union

import numpy as np
import pandas as pd
import torch
from molSimplify.Classes.ligand import ligand_breakdown
from molSimplify.Classes.mol3D import mol3D
from rdkit import Chem, RDLogger
from torch.nn import functional as F
from torch_geometric.data import Dataset, download_url, extract_gz
from tqdm import tqdm

from difftmc.constants import CHARGE_CHOICES
from difftmc.data.featurizer import ComposeFeaturizer
from difftmc.data.mol import TMC
from difftmc.data.util import (ELEMENT2NUM, TMQM_URL, move_atom_to_top,
                               remove_partial_mean_with_mask)

RDLogger.DisableLog('rdApp.*')


class TMCDataset(Dataset):
    
    def __init__(
        self,
        root: str='datasets',
        source: Literal['tmqm', 'omol']='tmqm',
        feature_names: List[str]=None,
        processed_path: str='',
        force_reload: bool=False,
        remove_hydrogens: bool=True,
        add_smiles: bool=True,
        n_samples: int=-1,
        metal_type: List[str]=None,
        ligatom_type: List[str]=None,
        bonded_oct: bool=False,
        max_num_atoms: int=-1,
        consider_metal_type: bool=False
    ):
        super().__init__()
        self.root = root
        self.source = source
        self.feature_names = feature_names
        self.remove_hydrogens = remove_hydrogens
        self.add_smiles = add_smiles
        self.n_samples = n_samples
        self.metal_type = metal_type
        self.ligatom_type = ligatom_type
        self.bonded_oct = bonded_oct
        self.max_num_atoms = max_num_atoms
        self.consider_metal_type = consider_metal_type
        
        if osp.exists(processed_path) and not force_reload:
            data = torch.load(processed_path)
            self.data_list = data['data_list']
            self.unique_atom_nums = data['unique_atom_nums']
            self.label_cols = data['label_cols']
        else:
            if self.source == 'tmqm':
                xyz_list, y_list = self._prepare_tmqm_raw()
            elif self.source == 'omol':
                xyz_list, y_list = self._prepare_omol_raw()
            else:
                raise ValueError(f'Invalid source: {self.source}')
            data_list, unique_atom_nums = self._prepare_rdmol(xyz_list, y_list)
            self.data_list: List[TMC] = data_list
            self.unique_atom_nums = torch.Tensor(unique_atom_nums)
            if processed_path:
                os.makedirs(osp.dirname(processed_path), exist_ok=True)
                torch.save({
                    'data_list': self.data_list,
                    'unique_atom_nums': self.unique_atom_nums,
                    'label_cols': self.label_cols
                }, processed_path)
    
    @classmethod
    def from_processed(cls, processed_path: str):
        return cls(processed_path=processed_path, force_reload=False)

    def _prepare_tmqm_raw(self) -> Tuple[List[str], List[torch.Tensor]]:
        root_dir = osp.abspath(self.root)
        raw_dir = osp.join(root_dir, 'tmqm', 'raw')
        file_names = ['tmQM_X1.xyz', 'tmQM_X2.xyz', 'tmQM_X3.xyz', 'tmQM_y.csv']
        raw_paths = [osp.join(raw_dir, name) for name in file_names]
        
        if not self.files_exist(raw_paths):
            for url, raw_path in zip(TMQM_URL['data'], raw_paths[:3]):
                zip_path = download_url(url, raw_dir)
                extract_gz(zip_path, raw_dir)
                os.unlink(zip_path)
            download_url(TMQM_URL['label'], raw_dir)
        
        xyz_list = []
        csd_codes = []
        charges = []
        for raw_path in raw_paths:
            with open(raw_path) as f:
                xyzs = f.read().split('\n\n')[:-1]
                for xyz in xyzs:
                    csd_code = xyz.split('\n')[1][11:17]
                    charge = int(xyz.split('\n')[1].split('|')[1].strip().split('=')[1])
                    if charge not in CHARGE_CHOICES:
                        continue
                    csd_codes.append(csd_code)
                    charges.append(charge)
                    xyz_list.append(xyz)
        
        df = pd.read_csv(raw_paths[-1], sep=';')
        df = df.drop(columns=['CSD_years'])
        if 'SMILES' in df.columns:
            df.drop(columns=['SMILES'], inplace=True)
        self.label_cols = df.columns[1:].tolist() + ['charge']
        df.set_index('CSD_code', inplace=True)
        charges = np.array(charges).reshape(-1, 1)
        y_list = np.concatenate([df.loc[csd_codes].values, charges], axis=1)
        return xyz_list, y_list
    
    def _prepare_omol_raw(self) -> Tuple[List[str], List[torch.Tensor]]:
        root_dir = osp.abspath(self.root)
        raw_dir = osp.join(root_dir, 'omol', 'raw')
        file_name = 'TMC_from_omol.pkl'
        xyz_list = []
        y_list = []
        with open(osp.join(raw_dir, file_name), 'rb') as f:
            info = pickle.load(f)
        for value in info.values():
            xyz_list.append(value['xyz'])
            y_list.append([np.mean(value['homo_energy']), np.mean(value['homo_lumo_gap'])])
        self.label_cols = ['homo_energy', 'homo_lumo_gap']
        return xyz_list, y_list

    def _prepare_rdmol(
        self, 
        xyz_list: List[str], 
        y_list: List[torch.Tensor]
    ) -> Tuple[List[TMC], List[int]]:
        n_samples = len(xyz_list) if self.n_samples == -1 else self.n_samples
        sample_ids = list(range(len(xyz_list)))[:n_samples]
    
        unique_atom_nums = set()
        rdmols, ligand_groups, names, ys = [], [], [], []
        skip_registry = {
            'none_rdmol': 0,
            'metal_count': 0,
            'metal_type': 0,
            'ligatom_type': 0,
            'floating_components': 0
        }
        for i in tqdm(sample_ids, desc='Loading TMCs'):
            # Read xyz string to rdmol and mol3d
            xyz = xyz_list[i]
            mol = Chem.MolFromXYZBlock(xyz)
            if mol is None:
                skip_registry['none_rdmol'] += 1
                continue
            mol3d = mol3D()
            mol3d.readfromstring(xyz)
            metal = mol3d.findMetal(True)
            if len(metal) != 1:
                skip_registry['metal_count'] += 1
                continue
            if self.metal_type is not None:
                if mol.GetAtomWithIdx(metal[0]).GetSymbol() not in self.metal_type:
                    skip_registry['metal_type'] += 1
                    continue
            new_xyz = move_atom_to_top(xyz, metal[0])
            mol = Chem.MolFromXYZBlock(new_xyz)
            mol3d = mol3D()
            mol3d.readfromstring(new_xyz)
            
            # Extract ligand groups
            liglist, _, _ = ligand_breakdown(
                mol3d, transition_metals_only=True, BondedOct=self.bonded_oct
            )
            n = mol.GetNumAtoms()
            ligand_group = torch.zeros((n, len(liglist)), dtype=torch.long)
            uniqe_atom_symbol = set()
            lig_ids = []
            for j, lig in enumerate(liglist):
                ligand_group[lig, j] = 1
                symbols = [mol.GetAtomWithIdx(int(i)).GetSymbol() for i in lig]
                uniqe_atom_symbol.update(symbols)
                lig_ids.extend(lig)
            if set(range(1, n)).difference(set(lig_ids)):
                skip_registry['floating_components'] += 1
                continue
            unique_atom_num = list(map(ELEMENT2NUM.get, uniqe_atom_symbol))

            if self.consider_metal_type:
                unique_atom_num += [mol.GetAtomWithIdx(0).GetAtomicNum()]
            if self.ligatom_type is not None:
                if not uniqe_atom_symbol.issubset(self.ligatom_type):
                    skip_registry['ligatom_type'] += 1
                    continue
            
            rdmols.append(mol)
            ligand_groups.append(ligand_group)
            names.append(xyz.split('\n')[1])
            unique_atom_nums.update(unique_atom_num)
            ys.append(y_list[i])
        print(f'Skip registry: {skip_registry}')
        
        # Featurize TMCs
        unique_atom_nums = list(sorted(unique_atom_nums))
        config = {'x': {'unique_atom_nums': unique_atom_nums}}
        featurizer = ComposeFeaturizer(self.feature_names, config)
        data_list = []
        bar = tqdm(total=len(rdmols), desc='Featurizing TMCs')
        max_num_ligands = max([l.size(1) for l in ligand_groups])
        for mol, ligand_group, name, y in zip(rdmols, ligand_groups, names, ys):
            mol_dict = featurizer(mol)
            mol_dict['name'] = name
            mol_dict['y'] = torch.tensor(y, dtype=torch.float)
            pad_size = max_num_ligands - ligand_group.size(1)
            mol_dict['ligand_group'] = F.pad(ligand_group, (0, pad_size))
            tmc = TMC(**mol_dict)
            if self.remove_hydrogens:
                tmc = tmc.remove_hydrogen()
            if self.max_num_atoms == -1 or tmc.num_nodes <= self.max_num_atoms:
                data_list.append(tmc)
            bar.update(1)
        bar.close()
        return data_list, unique_atom_nums + [0]
    
    @staticmethod
    def files_exist(files: List[str]) -> bool:
        return len(files) != 0 and all([osp.exists(f) for f in files])
    
    def get(self, idx: int) -> TMC:
        return self.data_list[idx]
    
    def len(self) -> int:
        return len(self.data_list)
    
    def to_oneligand_task(self):
        data_list = []
        for data in self.data_list:
            for i in range(1, data.ligand_group.size(1)):
                ligand_mask = getattr(self, 'ligand_mask', None)
                if data.ligand_group[:, i].sum() == 0 or ligand_mask is not None:
                    continue
                train_data = deepcopy(data)
                train_data.ligand_mask = data.ligand_group[:, i].float().unsqueeze(-1)
                train_data.pos = remove_partial_mean_with_mask(
                    train_data.pos, 
                    1 - train_data.ligand_mask, 
                    torch.zeros((train_data.num_nodes, )).long()
                )
                data_list.append(train_data)
        print(f'Expand dataset from {len(self.data_list)} to {len(data_list)}')
        self.data_list = data_list
    
    def to_allligand_task(self):
        data_list = []
        for data in self.data_list:
            ligand_mask = torch.ones((data.num_nodes, 1))
            ligand_mask[0] = 0
            train_data = deepcopy(data)
            train_data.ligand_mask = ligand_mask
            train_data.pos = remove_partial_mean_with_mask(
                train_data.pos, 
                1 - train_data.ligand_mask, 
                torch.zeros((train_data.num_nodes, )).long()
            )
            data_list.append(train_data)
        self.data_list = data_list
        
    def split_and_save(
        self, 
        n_train: Union[int, float], 
        n_val: Union[int, float], 
        save_dir: str
    ):
        dataset = self.shuffle(self)
        if isinstance(n_train, float):
            assert n_train > 0 and n_train < 1
            n_train = int(n_train * len(dataset))
        if isinstance(n_val, float):
            assert n_val > 0 and n_val < 1
            n_val = int(n_val * len(dataset))
        assert n_train + n_val < len(dataset)
        train_data = dataset[:n_train]
        val_data = dataset[n_train:n_train+n_val]
        test_data = dataset[n_train+n_val:]
        os.makedirs(save_dir, exist_ok=True)
        basic_dict = {
            'unique_atom_nums': self.unique_atom_nums,
            'label_cols': self.label_cols
        }
        for data, name in zip([train_data, val_data, test_data], 
                              ['train', 'val', 'test']):
            torch.save({
                'data_list': data,
                **basic_dict
            }, osp.join(save_dir, f'{name}.pt'))
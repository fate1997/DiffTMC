import os
import os.path as osp
import random
from typing import List, Tuple

from copy import deepcopy
import torch
from molSimplify.Classes.ligand import ligand_breakdown
from molSimplify.Classes.mol3D import mol3D
from rdkit import Chem, RDLogger
from torch.nn import functional as F
from torch_geometric.data import Dataset, download_url, extract_gz
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from difftmc.data.featurizer import ComposeFeaturizer
from difftmc.data.mol import TMC
from difftmc.data.util import remove_partial_mean_with_mask

RDLogger.DisableLog('rdApp.*')
RAW_URL = (
        'https://github.com/uiocompcat/tmQM/blob/master/tmQM/tmQM_X1.xyz.gz?raw=true',
        'https://github.com/uiocompcat/tmQM/blob/master/tmQM/tmQM_X2.xyz.gz?raw=true',
        'https://github.com/uiocompcat/tmQM/blob/master/tmQM/tmQM_X3.xyz.gz?raw=true'
    )

class TMCDataset(Dataset):
    
    def __init__(
        self,
        root: str='datasets',
        feature_names: List[str]=None,
        processed_path: str='',
        force_reload: bool=False,
        remove_hydrogens: bool=True,
        add_smiles: bool=True,
        n_samples: int=-1,
        metal_type: List[str]=None,
        ligatom_type: List[str]=None,
        bonded_oct: bool=False
    ):
        super().__init__()
        self.feature_names = feature_names
        self.remove_hydrogens = remove_hydrogens
        self.add_smiles = add_smiles
        self.n_samples = n_samples
        self.metal_type = metal_type
        self.ligatom_type = ligatom_type
        self.bonded_oct = bonded_oct
        
        if osp.exists(processed_path) and not force_reload:
            data = torch.load(processed_path)
            self.data_list = data['data_list']
            self.unique_atom_nums = data['unique_atom_nums']
            self.label_cols = data['label_cols']
        else:
            data_list, unique_atom_nums = self.process_tmcs(root)
            self.data_list: List[TMC] = data_list
            self.unique_atom_nums = list(unique_atom_nums)
            self.label_cols = None
            if processed_path:
                os.makedirs(osp.dirname(processed_path), exist_ok=True)
                torch.save({
                    'data_list': self.data_list,
                    'unique_atom_nums': self.unique_atom_nums,
                    'label_cols': self.label_cols
                }, processed_path)
    
    
    def process_tmcs(self, root_dir: str):
        # 0. Define paths
        root_dir = osp.abspath(root_dir)
        raw_dir = osp.join(root_dir, 'tmqm', 'raw')
        file_names = ['tmQM_X1.xyz', 'tmQM_X2.xyz', 'tmQM_X3.xyz']
        raw_paths = [osp.join(raw_dir, name) for name in file_names]
        
        # 1. Download raw data
        if not self.files_exist(raw_paths):
            for url, raw_path in zip(RAW_URL, raw_paths):
                zip_path = download_url(url, raw_dir)
                extract_gz(zip_path, raw_dir)
                os.unlink(zip_path)
        
        # 2. Load XYZ files
        xyz_list = []
        for raw_path in raw_paths:
            with open(raw_path) as f:
                xyz_list += f.read().split('\n\n')[:-1]
        
        # 3. Construct Dataset
        n_samples = len(xyz_list) if self.n_samples == -1 else self.n_samples
        sample_ids = random.sample(range(len(xyz_list)), n_samples)
        skip_register = {
            'none_mol': 0,
            'metal_count': 0,
            'ligatom_type': 0,
            'metal_type': 0
        }
        unique_atom_nums = set()
        rdmols, ligand_groups, metal_idxs, names = [], [], [], []
        for i in tqdm(sample_ids, desc='Loading TMCs'):
            xyz = xyz_list[i]
            mol = Chem.MolFromXYZBlock(xyz)
            if mol is None:
                skip_register['none_mol'] += 1
                continue
            if self.remove_hydrogens:
                mol = Chem.RemoveHs(mol)
                
            mol3d = mol3D()
            mol3d.readfromstring(xyz)
            metal = mol3d.findMetal(False)
            if len(metal) != 1:
                skip_register['metal_count'] += 1
                continue
            if self.metal_type is not None:
                if mol.GetAtomWithIdx(metal[0]).GetSymbol() not in self.metal_type:
                    skip_register['metal_type'] += 1
                    continue
            
            liglist, _, _ = ligand_breakdown(
                mol3d, transition_metals_only=False, BondedOct=self.bonded_oct
            )
            
            ligand_group = torch.zeros((mol.GetNumAtoms(), len(liglist)), dtype=torch.long)
            uniqe_atom_symbol = set()
            for j, lig in enumerate(liglist):
                ligand_group[lig, j] = 1
                symbols = [mol.GetAtomWithIdx(int(i)).GetSymbol() for i in lig]
                uniqe_atom_symbol.update(symbols)
            unique_atom_num = list(map(Chem.GetPeriodicTable().GetAtomicNumber, uniqe_atom_symbol))
            unique_atom_num += [mol.GetAtomWithIdx(metal[0]).GetAtomicNum()]
            if self.ligatom_type is not None:
                if not uniqe_atom_symbol.issubset(self.ligatom_type):
                    skip_register['ligatom_type'] += 1
                    continue
            rdmols.append(mol)
            ligand_groups.append(ligand_group)
            metal_idxs.append(metal[0])
            names.append(xyz.split('\n')[1])
            unique_atom_nums.update(unique_atom_num)

        config = {'x': {'unique_atom_nums': list(unique_atom_nums)}}
        featurizer = ComposeFeaturizer(self.feature_names, config)
        data_list = []
        bar = tqdm(total=len(rdmols), desc='Featurizing TMCs')
        max_num_ligands = max([ligand_group.size(1) for ligand_group in ligand_groups])
        for mol, ligand_group, metal, name in zip(rdmols, ligand_groups, metal_idxs, names):
            mol_dict = featurizer(mol)
            mol_dict['name'] = name
            mol_dict['ligand_group'] = F.pad(ligand_group, (0, max_num_ligands - ligand_group.size(1)))
            mol_dict['metal_idx'] = metal
            
            data_list.append(TMC(**mol_dict))
            bar.update(1)
        bar.close()
        
        skip_str = ', '.join([f'{k}: {v}' for k, v in skip_register.items()])
        print(f'::::> Skipped due to: {skip_str}')
        
        return data_list, list(unique_atom_nums)
    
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
                if data.ligand_group[:, i].sum() == 0:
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

    def get_loaders(
        self,
        batch_size: int,
        n_train: int,
        n_val: int
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        dataset = self.shuffle(self)
        assert n_train + n_val < len(dataset)
        train_loader = DataLoader(dataset[:n_train], batch_size, shuffle=True)
        val_loader = DataLoader(dataset[n_train:n_train+n_val], batch_size)
        test_loader = DataLoader(dataset[n_train+n_val:], batch_size)
        return train_loader, val_loader, test_loader

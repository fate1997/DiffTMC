import os
import os.path as osp
from dataclasses import dataclass
from typing import List

import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import download_url, extract_zip, extract_gz
from tqdm import tqdm

from difftmc.constants import HAR2EV, KCALMOL2EV


@dataclass
class RDMols:
    rdmols: List[Chem.Mol]
    
    names: List[str] = None
    labels: torch.Tensor = None
    label_columns: List[str] = None
    
    def __post_init__(self):
        if self.labels is not None:
            assert len(self.rdmols) == len(self.labels)
            if self.label_columns is not None:
                assert self.labels.shape[1] == len(self.label_columns)
        if self.names is not None:
            assert len(self.rdmols) == len(self.names)
        
        if self.names is None:
            self.names = [None] * len(self.rdmols)
        if self.labels is None:
            self.labels = [None] * len(self.rdmols)
    
    def __repr__(self):
        return f'{self.__class__.__name__}({len(self.rdmols)})'
    
    @staticmethod
    def files_exist(files: List[str]) -> bool:
        return len(files) != 0 and all([osp.exists(f) for f in files])
    
    @property
    def unique_atom_nums(self) -> List[int]:
        return list(set([atom.GetAtomicNum() \
                        for mol in self.rdmols \
                        for atom in mol.GetAtoms()]))


class QM9RDMols(RDMols):
    RAW_URL = ('https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/'
               'molnet_publish/qm9.zip')
    SKIP_URL = 'https://ndownloader.figshare.com/files/3195404'
    
    @classmethod
    def load(cls, root_dir: str) -> 'QM9RDMols':
        # 0. Define paths
        root_dir = osp.abspath(root_dir)
        raw_dir = osp.join(root_dir, 'qm9', 'raw')
        raw_path = osp.join(raw_dir, 'gdb9.sdf')
        label_path = osp.join(raw_dir, 'gdb9.sdf.csv')
        skip_path = osp.join(raw_dir, 'uncharacterized.txt')
        
        # 1. Download raw data and skip file
        if not cls.files_exist([raw_path, label_path, skip_path]):
            zip_path = download_url(cls.RAW_URL, raw_dir)
            extract_zip(zip_path, raw_dir)
            os.unlink(zip_path)
            skip_prev_path = download_url(cls.SKIP_URL, raw_dir)
            os.rename(skip_prev_path, skip_path)
        
        # 2. Load skip indices
        with open(skip_path) as f:
            skip = [int(x.split()[0]) - 1 for x in f.read().split('\n')[9:-2]]
        
        # 3. load labels
        conversion = torch.tensor([
            1, 1, HAR2EV, HAR2EV, HAR2EV, 1, HAR2EV, HAR2EV, HAR2EV, HAR2EV, 
            HAR2EV, 1, KCALMOL2EV, KCALMOL2EV, KCALMOL2EV, KCALMOL2EV, 1, 1, 1
        ])
        with open(label_path) as f:
            label_df = pd.read_csv(f)
            columns = label_df.columns[1:]
            columns = columns[3:].tolist() + columns[:3].tolist()
            y = label_df[columns].values
            y = torch.FloatTensor(y) * conversion.view(1, -1)
        
        # 4. Extract rdmols and labels
        suppl = Chem.SDMolSupplier(raw_path, removeHs=False, sanitize=False)
        rdmols = []
        labels = []
        names = []
        for i, mol in enumerate(tqdm(suppl, desc='Loading QM9 rdmols')):
            if i in skip:
                continue
            rdmols.append(mol)
            labels.append(y[i].unsqueeze(0))
            names.append(mol.GetProp('_Name'))
        
        return cls(rdmols, names, torch.cat(labels), columns)


class tmQMRDMols(RDMols):
    RAW_URL = (
        'https://github.com/uiocompcat/tmQM/blob/master/tmQM/tmQM_X1.xyz.gz?raw=true',
        'https://github.com/uiocompcat/tmQM/blob/master/tmQM/tmQM_X2.xyz.gz?raw=true',
        'https://github.com/uiocompcat/tmQM/blob/master/tmQM/tmQM_X3.xyz.gz?raw=true'
    )
    
    @classmethod
    def load(cls, root_dir: str) -> 'tmQMRDMols':
        # 0. Define paths
        root_dir = osp.abspath(root_dir)
        raw_dir = osp.join(root_dir, 'tmqm', 'raw')
        file_names = ['tmQM_X1.xyz', 'tmQM_X2.xyz', 'tmQM_X3.xyz']
        raw_paths = [osp.join(raw_dir, name) for name in file_names]
        
        # 1. Download raw data
        if not cls.files_exist(raw_paths):
            for url, raw_path in zip(cls.RAW_URL, raw_paths):
                zip_path = download_url(url, raw_dir)
                extract_gz(zip_path, raw_dir)
                os.unlink(zip_path)
        
        # 2. Load rdmols
        rdmols = []
        names = []
        for raw_path in raw_paths:
            with open(raw_path) as f:
                xyz_list = f.read().split('\n\n')
            for xyz in tqdm(xyz_list[:-1], desc='Loading tmQM rdmols'):
                mol = Chem.MolFromXYZBlock(xyz)
                if mol is None:
                    continue
                rdmols.append(mol)
                names.append(xyz.split('\n')[1])
        
        return cls(rdmols, names)